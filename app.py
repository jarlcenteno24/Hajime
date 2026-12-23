"""Hajime — Japanese Reading Assistant.

This version keeps uploads and generated previews in memory. EasyOCR model
weights are cached outside the repository: under /tmp on Vercel and under
.cache/easyocr locally.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import json
import secrets
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
from functools import lru_cache
from pathlib import Path
from typing import Any

import pykakasi
from flask import Flask, flash, redirect, render_template, request, send_from_directory, session, url_for
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # Keep below Vercel's default 4.5 MB body limit.
MAX_IMAGE_PIXELS = 20_000_000
MAX_PREVIEW_BYTES = 2_500_000  # Leave room for the HTML around the base64 image.

app = Flask(__name__, static_folder=None)
app.secret_key = os.environ.get("SECRET_KEY", "hajime-local-development-only")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("hajime")

_reader = None
_kakasi = pykakasi.kakasi()
_sudachi_tokenizer = None
_sudachi_checked = False
JAPANESE_TEXT_RE = re.compile(r"[一-龯ぁ-んァ-ヶ]")
JLPT_VOCAB_API = "https://jlpt-vocab-api.vercel.app/api/words"
VOCABULARY_TOTALS = {"N5": 662, "N4": 632}
VOCABULARY_PAGE_SIZE = 12
VOCABULARY_DATA_CACHE: dict[int, list[dict[str, str]]] = {}


def get_jlpt_vocabulary(level: int, limit: int = 12, offset: int = 0) -> list[dict[str, str]]:
    """Fetch N4/N5 vocabulary from the JLPT Vocabulary API."""
    if level not in VOCABULARY_DATA_CACHE:
        try:
            with urlopen(
                f"{JLPT_VOCAB_API}/all?level={level}",
                timeout=15,
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError):
            logger.exception("JLPT vocabulary API request failed for level %s", level)
            return []

        if not isinstance(payload, list):
            logger.error("JLPT vocabulary API returned an invalid response for level %s", level)
            return []

        cards = [
            {
                "japanese": str(item.get("word") or ""),
                "reading": str(item.get("furigana") or ""),
                "romaji": str(item.get("romaji") or ""),
                "english": str(item.get("meaning") or ""),
            }
            for item in payload
            if isinstance(item, dict) and item.get("word")
        ]
        if not cards:
            logger.error("JLPT vocabulary API returned no vocabulary for level %s", level)
            return []
        VOCABULARY_DATA_CACHE[level] = cards

    return VOCABULARY_DATA_CACHE[level][offset : offset + limit]


def random_vocabulary_offset(level: str, exclude: int | None = None) -> int:
    page_offsets = list(range(0, VOCABULARY_TOTALS[level] - VOCABULARY_PAGE_SIZE + 1, VOCABULARY_PAGE_SIZE))
    available_offsets = [offset for offset in page_offsets if offset != exclude]
    return secrets.choice(available_offsets)


def is_vercel() -> bool:
    return os.environ.get("VERCEL", "").lower() in {"1", "true"} or bool(os.environ.get("VERCEL_URL"))


def model_cache_dir() -> Path:
    """Return a model cache that is not inside the Git repository."""
    if is_vercel():
        return Path("/tmp/easyocr")
    return Path.home() / ".EasyOCR" / "model"


def get_reader():
    """Load EasyOCR lazily so pages that do not process an image stay light."""
    global _reader

    if _reader is None:
        # Limit CPU thread fan-out on small serverless instances.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

        import easyocr

        cache_dir = model_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)

        _reader = easyocr.Reader(
            ["ja", "en"],
            gpu=False,
            verbose=False,
            model_storage_directory=str(cache_dir),
            download_enabled=True,
        )

    return _reader


def get_sudachi_tokenizer():
    """Return a Sudachi tokenizer, or None if the dictionary is unavailable."""
    global _sudachi_tokenizer, _sudachi_checked

    if not _sudachi_checked:
        _sudachi_checked = True
        try:
            from sudachipy import Dictionary

            _sudachi_tokenizer = Dictionary().create()
        except Exception:
            logger.exception("SudachiPy could not be initialized; pykakasi fallback will be used")
            _sudachi_tokenizer = None

    return _sudachi_tokenizer


def katakana_to_hiragana(value: str) -> str:
    """Convert standard katakana code points to hiragana, preserving other text."""
    converted = []
    for char in value:
        code = ord(char)
        if 0x30A1 <= code <= 0x30F6:
            converted.append(chr(code - 0x60))
        else:
            converted.append(char)
    return "".join(converted)


def fallback_reading(text: str) -> tuple[str, str]:
    parts = _kakasi.convert(text)
    kana = "".join(part.get("hira", part["orig"]) for part in parts)
    romaji = "".join(part.get("hepburn", part["orig"]) for part in parts)
    return kana, romaji


def convert_reading(text: str) -> tuple[str, str]:
    """Prefer contextual dictionary readings, with pykakasi as a fallback."""
    tokenizer = get_sudachi_tokenizer()
    if tokenizer is None:
        return fallback_reading(text)

    try:
        tokens = tokenizer.tokenize(text)
        kana_parts = []
        for token in tokens:
            surface = token.surface()
            reading = token.reading_form()
            if not reading or reading == "*":
                token_kana, _ = fallback_reading(surface)
                kana_parts.append(token_kana)
            else:
                kana_parts.append(katakana_to_hiragana(reading))

        kana = "".join(kana_parts)
        romaji_parts = _kakasi.convert(kana)
        romaji = "".join(part.get("hepburn", part["orig"]) for part in romaji_parts)
        return kana, romaji
    except Exception:
        logger.exception("Japanese reading conversion failed; using pykakasi fallback")
        return fallback_reading(text)


@lru_cache(maxsize=512)
def translate_to_english(text: str) -> str:
    """Translate Japanese text to English, caching repeated OCR results."""
    if not text or not JAPANESE_TEXT_RE.search(text):
        return text

    try:
        from deep_translator import GoogleTranslator

        translated = GoogleTranslator(source="ja", target="en").translate(text)
        return translated.strip() if translated else ""
    except Exception:
        logger.exception("English translation failed")
        return ""


def font_path() -> str | None:
    """Find a Japanese-capable font on Windows or common Linux images."""
    configured = os.environ.get("HAJIME_FONT_PATH")
    candidates = [
        configured,
        "C:/Windows/Fonts/meiryo.ttc",
        "C:/Windows/Fonts/msgothic.ttc",
        "C:/Windows/Fonts/YuGothR.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansJP-Regular.otf",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ]

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def load_uploaded_image(file_bytes: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(file_bytes)) as source:
            image = ImageOps.exif_transpose(source)
            image.load()
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    "This image is too large to process safely. Try an image with 20 megapixels or fewer."
                )
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid supported image.") from exc


def annotate_image(image: Image.Image, results: list[Any]) -> tuple[Image.Image, list[dict[str, Any]], bool]:
    draw = ImageDraw.Draw(image)
    selected_font = font_path()
    font_missing = selected_font is None
    extracted: list[dict[str, Any]] = []

    for item in results:
        try:
            bbox, recognized_text, confidence = item
            recognized_text = str(recognized_text).strip()
            if not recognized_text:
                continue

            kana, romaji = convert_reading(recognized_text)
            translation = translate_to_english(recognized_text)
            extracted.append(
                {
                    "text": recognized_text,
                    "reading": kana,
                    "romaji": romaji,
                    "english": translation,
                    "confidence": round(float(confidence), 4),
                }
            )

            xs = [int(point[0]) for point in bbox]
            ys = [int(point[1]) for point in bbox]
            left, top = min(xs), min(ys)
            box_height = max(ys) - min(ys)
            font_size = max(12, min(28, int(max(box_height, 20) * 0.48)))

            try:
                font = ImageFont.truetype(selected_font, font_size) if selected_font else ImageFont.load_default()
            except (OSError, ValueError):
                font = ImageFont.load_default()
                font_missing = True

            if not kana or kana == recognized_text:
                continue

            text_bounds = draw.textbbox((0, 0), kana, font=font)
            text_width = text_bounds[2] - text_bounds[0]
            text_height = text_bounds[3] - text_bounds[1]
            label_x = max(0, left)
            label_y = max(0, top - text_height - 4)

            draw.rectangle(
                (label_x - 2, label_y - 1, label_x + text_width + 2, label_y + text_height + 2),
                fill="white",
            )
            draw.text((label_x, label_y), kana, fill="#174ea6", font=font)
        except Exception:
            logger.exception("A detected text region could not be annotated")

    return image, extracted, font_missing


def make_preview_data_uri(image: Image.Image) -> str:
    """Create a compact JPEG preview so the response stays under Vercel's limit."""
    preview = image.copy()
    preview.thumbnail((1800, 1800), Image.Resampling.LANCZOS)

    for quality in (88, 82, 76, 70):
        output = io.BytesIO()
        preview.save(output, format="JPEG", quality=quality, optimize=True, progressive=True)
        image_bytes = output.getvalue()
        if len(image_bytes) <= MAX_PREVIEW_BYTES:
            break

    if len(image_bytes) > MAX_PREVIEW_BYTES:
        preview.thumbnail((1300, 1300), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        preview.save(output, format="JPEG", quality=68, optimize=True, progressive=True)
        image_bytes = output.getvalue()

    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def process_image(file_bytes: bytes) -> tuple[list[dict[str, Any]], str, bool]:
    image = load_uploaded_image(file_bytes)
    import numpy as np

    # Beam search and rotation trials favor recognition quality over speed.
    results = get_reader().readtext(
        np.asarray(image),
        detail=1,
        paragraph=False,
        decoder="beamsearch",
        rotation_info=[90, 180, 270],
        batch_size=1,
        workers=0,
        canvas_size=2560,
        mag_ratio=1.0,
    )

    image, extracted, font_missing = annotate_image(image, results)
    output_data_uri = make_preview_data_uri(image)
    return extracted, output_data_uri, font_missing


@app.route("/style.css")
def local_stylesheet():
    """Serve public CSS during local Flask development.

    On Vercel, files in public/ are served directly by its static CDN.
    """
    return send_from_directory(PUBLIC_DIR, "style.css")


@app.route("/refresh-vocabulary/<level>", methods=["POST"])
def refresh_vocabulary(level):
    levels = {"N5": 5, "N4": 4}
    level = level.upper()
    api_level = levels.get(level)
    if api_level is None:
        return redirect(url_for("index"))

    page_offsets = list(range(0, VOCABULARY_TOTALS[level] - VOCABULARY_PAGE_SIZE + 1, VOCABULARY_PAGE_SIZE))
    offsets = session.get("vocabulary_offsets", {})
    current_offset = request.form.get("offset", default=offsets.get(level, 0), type=int)
    if current_offset not in page_offsets:
        current_offset = 0
    next_page = (page_offsets.index(current_offset) + 1) % len(page_offsets)
    offset = page_offsets[next_page]
    cards = get_jlpt_vocabulary(api_level, 12, offset)

    if cards:
        offsets[level] = offset
        session["vocabulary_offsets"] = offsets
        flash(f"{level} vocabulary refreshed.")
    else:
        flash(f"{level} vocabulary could not be refreshed. Please try again.")

    vocabulary = {}
    for label, other_api_level in (("N5", 5), ("N4", 4)):
        if label == level and cards:
            vocabulary[label] = cards
        else:
            vocabulary[label] = get_jlpt_vocabulary(
                other_api_level,
                12,
                offsets.get(label, 0),
            )
    return render_template(
        "index.html",
        vocabulary=vocabulary,
        vocabulary_offsets=offsets,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        uploaded_file = request.files.get("image")

        if not uploaded_file or not uploaded_file.filename:
            flash("Choose an image first.")
            return redirect(url_for("index"))

        extension = uploaded_file.filename.rsplit(".", 1)[-1].lower() if "." in uploaded_file.filename else ""
        if extension not in ALLOWED_EXTENSIONS:
            flash("Please upload a PNG, JPG, JPEG, or WEBP image.")
            return redirect(url_for("index"))

        file_bytes = uploaded_file.stream.read(MAX_UPLOAD_BYTES + 1)
        if not file_bytes:
            flash("The uploaded image is empty.")
            return redirect(url_for("index"))
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            flash("Please use an image smaller than 4 MB. This limit keeps uploads within Vercel's standard request size.")
            return redirect(url_for("index"))

        try:
            rows, output_data_uri, font_missing = process_image(file_bytes)
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("index"))
        except Exception:
            logger.exception("Hajime image processing failed")
            flash("Processing failed. The OCR model may still be downloading, or the server may have reached its resource limit. Please try again.")
            return redirect(url_for("index"))

        return render_template(
            "result.html",
            rows=rows,
            output_data_uri=output_data_uri,
            font_warning=font_missing,
        )

    vocabulary = {}
    offsets = session.get("vocabulary_offsets", {})
    for label, api_level in (("N5", 5), ("N4", 4)):
        previous_offset = offsets.get(label)
        offset = random_vocabulary_offset(label, previous_offset)
        cards = get_jlpt_vocabulary(api_level, VOCABULARY_PAGE_SIZE, offset)
        if cards:
            offsets[label] = offset
        else:
            fallback_offset = previous_offset if previous_offset is not None else 0
            cards = get_jlpt_vocabulary(api_level, VOCABULARY_PAGE_SIZE, fallback_offset)
            if cards:
                offsets[label] = fallback_offset
        vocabulary[label] = cards
    session["vocabulary_offsets"] = offsets
    response = app.make_response(
        render_template(
            "index.html",
            vocabulary=vocabulary,
            vocabulary_offsets=offsets,
        )
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    flash("The upload is too large. Please choose an image smaller than 4 MB.")
    return redirect(url_for("index")), 413


@app.errorhandler(500)
def handle_server_error(_error):
    logger.exception("Unhandled server error")
    vocabulary = {}
    offsets = session.get("vocabulary_offsets", {})
    for label, api_level in (("N5", 5), ("N4", 4)):
        vocabulary[label] = get_jlpt_vocabulary(api_level, 12, offsets.get(label, 0))
    return render_template(
        "index.html",
        vocabulary=vocabulary,
        vocabulary_offsets=offsets,
    ), 500


if __name__ == "__main__":
    print("\nHajime is starting at http://127.0.0.1:5000")
    print("The first OCR request downloads the EasyOCR model files.\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
