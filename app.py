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
MAX_CODE_PROBLEM_CHARS = 20_000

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


def extract_subject_b_text(file_bytes: bytes) -> str:
    """Read a Subject B problem image and return text in reading order."""
    image = load_uploaded_image(file_bytes)
    import numpy as np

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

    detections = []
    for item in results:
        try:
            bbox, text, _confidence = item
            text = str(text).strip()
            if not text:
                continue
            xs = [float(point[0]) for point in bbox]
            ys = [float(point[1]) for point in bbox]
            left, right = min(xs), max(xs)
            top, bottom = min(ys), max(ys)
            detections.append(
                {
                    "left": left,
                    "right": right,
                    "top": top,
                    "bottom": bottom,
                    "center": (top + bottom) / 2,
                    "height": max(1.0, bottom - top),
                    "text": text,
                }
            )
        except Exception:
            continue

    detections.sort(key=lambda item: (item["center"], item["left"]))
    rows: list[list[dict[str, Any]]] = []
    for detection in detections:
        matching_row = None
        for row in reversed(rows):
            row_center = sum(item["center"] for item in row) / len(row)
            row_height = sum(item["height"] for item in row) / len(row)
            if detection["center"] - row_center > max(detection["height"], row_height):
                break
            if abs(detection["center"] - row_center) <= 0.55 * max(detection["height"], row_height):
                matching_row = row
                break
        if matching_row is None:
            rows.append([detection])
        else:
            matching_row.append(detection)

    detected_lines: list[tuple[float, float, str]] = []
    for row in rows:
        row.sort(key=lambda item: item["left"])
        segments: list[str] = []
        current = ""
        current_left = 0.0
        previous = None
        for detection in row:
            token = detection["text"]
            token_is_choice = bool(re.match(r"^\s*[\(\[]?[A-EＡ-Ｅ][.)．、:：_-]", token, re.I))
            current_is_choice = bool(re.match(r"^\s*[\(\[]?[A-EＡ-Ｅ][.)．、:：_-]", current, re.I))
            row_height = detection["height"]
            gap = detection["left"] - previous["right"] if previous else 0
            if current and (
                gap > max(2.0 * row_height, 24.0)
                or (token_is_choice and current_is_choice)
            ):
                detected_lines.append((current_left, row[0]["height"], current))
                current = ""
                previous = None
            if not current:
                current_left = detection["left"]
            current = f"{current} {token}".strip() if current else token
            previous = detection
        if current:
            detected_lines.append((current_left, row[0]["height"], current))

    code_lines = [left for left, _height, text in detected_lines if is_code_line(text)]
    code_base_left = min(code_lines) if code_lines else 0.0
    text_lines = []
    for left, height, text in detected_lines:
        if is_code_line(text):
            indent = max(0.0, left - code_base_left)
            if indent > 0.45 * height:
                levels = max(1, int(round(indent / (1.5 * height))))
                text = "    " * levels + text
        text_lines.append(text)

    return "\n".join(text_lines)


def detect_problem_language(text: str) -> str:
    lower = text.lower()
    if re.search(r"\b(def |import |from |print\(|range\(|__main__)\b", text):
        return "Python"
    if re.search(r"#include|std::|cout\s*<<|cin\s*>>|\bint\s+main\s*\(", text):
        return "C / C++"
    if re.search(r"\b(public|private|protected)\s+(static\s+)?(class|void|int)|System\.out\.print", text):
        return "Java"
    if re.search(r"\b(const|let|var)\b|console\.log|function\s+\w+\s*\(|=>", text):
        return "JavaScript"
    if re.search(r"\b(select|insert|update|delete|from|where|join)\b", lower):
        return "SQL"
    if re.search(r"\b(for|while|if|then|repeat|until)\b", lower):
        return "Pseudocode"
    return "General / Text"


def explain_subject_b_line(raw_line: str, language: str) -> str:
    line = raw_line.strip()
    if not line:
        return ""

    code = line.strip("` ")
    lower = code.lower()

    if re.match(r"^(def|function)\s+", code) or re.search(r"\b(static\s+)?(void|int|string|long|double|float|char)\s+\w+\s*\(", code):
        return "Defines the operation. Its parameters are the inputs available to the rest of the operation."
    if re.match(r"^(class|struct)\s+", code):
        return "Declares a type that groups related data and behavior."
    if re.match(r"^(import|from)\s+", code) or code.startswith("#include"):
        return "Loads a library or required declarations before the algorithm runs."
    if re.match(r"^(input|cin|scan|read)\b", lower) or re.search(r"\b(scanf|scanner)\s*\(", lower):
        return "Reads input and prepares the value for processing."
    if re.match(r"^(if|elif|else\s+if)\b", lower):
        return "Checks a condition; only the matching branch contributes to the result."
    if lower.startswith("else") or lower in ("}", "{"):
        if lower.startswith("else"):
            return "Runs when the preceding condition is false."
        return "Groups the statements into a block belonging to a control structure."
    if re.match(r"^(for|while|repeat|do)\b", lower) or re.search(r"\b(for|while)\s*\(", lower):
        return "Repeats statements, changing or checking state until the loop condition ends."
    if re.search(r"\b(return|break|continue)\b", lower):
        if lower.startswith("return"):
            return "Ends the operation and produces the result for the caller."
        if lower.startswith("break"):
            return "Stops the current loop immediately."
        return "Skips the rest of this iteration and moves to the next loop iteration."
    if re.search(r"(print|console\.log|cout\s*<<|system\.out\.print)", lower):
        return "Outputs the current result or diagnostic value."
    if re.search(r"(\+\+|--|[-+*/%]=|=)", code):
        if re.search(r"(\+\+|--|[-+*/%]=)", code):
            return "Updates a variable or loop state, so trace this value carefully line by line."
        return "Stores or replaces the value of a variable for use in later statements."
    if re.search(r"\b(sort|find|min|max|sum|count|push|pop|append|insert|delete)\b", lower):
        return "Calls or represents a data operation that changes or retrieves values."
    if re.search(r"\b(select|where|join|from)\b", lower):
        return "SQL operation: select or combine records according to the stated table and conditions."
    if re.search(r"^\s*[$#]?\s*(given|input|output|problem|constraints?|sample|example)", lower):
        return "Defines part of the problem statement; use it to identify inputs, required output, and constraints."
    if line.endswith(";") or line.endswith(":"):
        return "An executable or structural statement; follow it in the order shown."

    return "State or operation in the solution; determine how this affects variables or the final output."


CHOICE_RE = re.compile(r"^\s*(?:[\(\[])?([A-EＡ-Ｅ])(?:[\)\]]|[.)．、:：_-])\s*(.*)$", re.I)


def is_code_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return bool(
        re.match(r"^(def |class |import |from |for |while |if |elif |else|return|break|continue|#include)",
                  stripped, re.I)
        or re.match(r"^(endif|end\s+if|endfunction|end\s+function)\b", stripped, re.I)
        or re.search(r"[{};]\s*$", stripped)
        or re.search(r"\b(print|console\.log|cout|System\.out|scanf|cin)\b", stripped, re.I)
        or re.search(r"^\s*\w+\s*(?:\+{2}|--|\+=|-=|\*=|/=|%=|=)", stripped)
        or re.search(r"\b(range|len|sort|sum|append|push|pop)\s*\(", stripped, re.I)
        or re.search(r"\b(?:void|int|long|double|float|string|char|def|function)\s+\w+\s*\(", stripped, re.I)
    )


def partition_subject_b_text(text: str) -> dict[str, Any]:
    lines = text.strip().splitlines()
    choices: list[dict[str, str]] = []
    choice_indexes: set[int] = set()

    for index, line in enumerate(lines):
        match = CHOICE_RE.match(line)
        if not match:
            standalone_label = re.fullmatch(r"\s*[\(\[]?([A-EＡ-Ｅ])[\)\]]?\s*", line, re.I)
            if standalone_label:
                match = standalone_label
        if match:
            label = match.group(1).upper().replace("Ａ", "A").replace("Ｂ", "B").replace("Ｃ", "C").replace("Ｄ", "D").replace("Ｅ", "E")
            option_text = match.group(2).strip() if match.lastindex and match.lastindex > 1 else ""
            choice_indexes.add(index)
            if not option_text:
                next_index = index + 1
                while next_index < len(lines) and not lines[next_index].strip():
                    next_index += 1
                if next_index < len(lines) and not CHOICE_RE.match(lines[next_index]):
                    option_text = lines[next_index].strip()
                    choice_indexes.add(next_index)
            choices.append({"label": label, "text": option_text})

    # Text before the first answer choice is the question. Lines before a blank
    # code block can also be included when OCR does not preserve blank lines.
    first_choice = min(choice_indexes) if choice_indexes else len(lines)
    question_lines = []
    for index, line in enumerate(lines[:first_choice]):
        stripped = line.strip()
        if stripped and not is_code_line(stripped):
            question_lines.append(stripped)

    if not choices:
        for index, line in enumerate(lines):
            stripped = line.strip()
            if stripped and not is_code_line(stripped) and len(stripped) > 12:
                question_lines.append(stripped)

    code_lines = [
        line for index, line in enumerate(lines)
        if index not in choice_indexes and is_code_line(line)
    ]

    return {
        "question": "\n".join(dict.fromkeys(question_lines)).strip(),
        "choices": choices,
        "code": "\n".join(code_lines).strip(),
    }


def safe_python_answer(code: str) -> dict[str, Any]:
    """Execute a limited subset of Python for deterministic Subject B trace questions."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"status": "unavailable", "reason": "The source is not valid Python."}

    forbidden = (ast.Import, ast.ImportFrom, ast.With, ast.Try, ast.AsyncFor, ast.AsyncWith)
    if any(isinstance(node, forbidden) for node in ast.walk(tree)):
        return {"status": "unavailable", "reason": "This code contains constructs outside the safe trace evaluator."}

    builtins = {
        "range": range,
        "len": len,
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "ord": ord,
        "chr": chr,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "list": list,
        "tuple": tuple,
        "dict": dict,
        "set": set,
    }
    output: list[str] = []
    env: dict[str, Any] = {}
    functions: dict[str, ast.FunctionDef] = {}
    steps = 0

    def bump():
        nonlocal steps
        steps += 1
        if steps > 20_000:
            raise RuntimeError("trace limit reached")

    def evaluate(node, local):
        bump()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            if node.id in env:
                return env[node.id]
            if node.id in builtins:
                return builtins[node.id]
            raise NameError(node.id)
        if isinstance(node, ast.List):
            return [evaluate(item, local) for item in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(evaluate(item, local) for item in node.elts)
        if isinstance(node, ast.Dict):
            return {evaluate(k, local): evaluate(v, local) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Set):
            return {evaluate(item, local) for item in node.elts}
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand, local)
            return -value if isinstance(node.op, ast.USub) else +value
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left, local)
            right = evaluate(node.right, local)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div): return left / right
            if isinstance(node.op, ast.FloorDiv): return left // right
            if isinstance(node.op, ast.Mod): return left % right
        if isinstance(node, ast.BoolOp):
            values = [evaluate(item, local) for item in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Compare):
            left = evaluate(node.left, local)
            for op, comparator in zip(node.ops, node.comparators):
                right = evaluate(comparator, local)
                if isinstance(op, ast.Eq): valid = left == right
                elif isinstance(op, ast.NotEq): valid = left != right
                elif isinstance(op, ast.Lt): valid = left < right
                elif isinstance(op, ast.LtE): valid = left <= right
                elif isinstance(op, ast.Gt): valid = left > right
                elif isinstance(op, ast.GtE): valid = left >= right
                elif isinstance(op, ast.In): valid = left in right
                elif isinstance(op, ast.NotIn): valid = left not in right
                else: return False
                if not valid:
                    return False
                left = right
            return True
        if isinstance(node, ast.Subscript):
            return evaluate(node.value, local)[evaluate(node.slice, local)]
        if isinstance(node, ast.Slice):
            return slice(evaluate(node.lower, local) if node.lower else None,
                         evaluate(node.upper, local) if node.upper else None,
                         evaluate(node.step, local) if node.step else None)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in functions:
                args = [evaluate(arg, local) for arg in node.args]
                definition = functions[node.func.id]
                function_local = dict(zip([arg.arg for arg in definition.args.args], args))
                try:
                    execute_statements(definition.body, function_local)
                    return None
                except ReturnSignal as returned:
                    return returned.value
            func = evaluate(node.func, local)
            args = [evaluate(arg, local) for arg in node.args]
            kwargs = {keyword.arg: evaluate(keyword.value, local) for keyword in node.keywords}
            if callable(func):
                return func(*args, **kwargs)
            raise NameError("uncallable")
        raise RuntimeError(type(node).__name__)

    class ReturnSignal(Exception):
        def __init__(self, value):
            self.value = value

    def execute_statements(statements, local, loop_limit=None):
        for statement in statements:
            bump()
            if isinstance(statement, ast.Assign):
                value = evaluate(statement.value, local)
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        local[target.id] = value
                    elif isinstance(target, ast.Tuple):
                        for name, item in zip(target.elts, value):
                            if isinstance(name, ast.Name):
                                local[name.id] = item
            elif isinstance(statement, ast.AugAssign):
                name = statement.target.id
                value = evaluate(statement.value, local)
                old = local.get(name, env.get(name, 0))
                if isinstance(statement.op, ast.Add): local[name] = old + value
                elif isinstance(statement.op, ast.Sub): local[name] = old - value
                elif isinstance(statement.op, ast.Mult): local[name] = old * value
                elif isinstance(statement.op, ast.Div): local[name] = old / value
                elif isinstance(statement.op, ast.Mod): local[name] = old % value
            elif isinstance(statement, ast.Expr):
                if isinstance(statement.value, ast.Call):
                    call = statement.value
                    if isinstance(call.func, ast.Name) and call.func.id == "print":
                        values = [str(evaluate(arg, local)) for arg in call.args]
                        output.append(" ".join(values))
                    else:
                        execute_call_expression(call, local)
            elif isinstance(statement, ast.If):
                branch = statement.body if evaluate(statement.test, local) else statement.orelse
                execute_statements(branch, local)
            elif isinstance(statement, ast.For):
                iterable = evaluate(statement.iter, local)
                count = 0
                for item in iterable:
                    count += 1
                    if loop_limit is not None and count > loop_limit:
                        break
                    if count > 10000:
                        break
                    local[statement.target.id] = item
                    execute_statements(statement.body, local)
            elif isinstance(statement, ast.While):
                count = 0
                while evaluate(statement.test, local):
                    count += 1
                    if count > 10000:
                        raise RuntimeError("while-loop limit reached")
                    execute_statements(statement.body, local)
            elif isinstance(statement, ast.FunctionDef):
                functions[statement.name] = statement
            elif isinstance(statement, ast.Return):
                raise ReturnSignal(evaluate(statement.value, local) if statement.value else None)
            elif isinstance(statement, ast.Break):
                continue

    def execute_call_expression(call, local):
        if not isinstance(call.func, ast.Name) or call.func.id not in functions:
            return evaluate(call, local)
        definition = functions[call.func.id]
        args = [evaluate(arg, local) for arg in call.args]
        function_local = dict(zip([arg.arg for arg in definition.args.args], args))
        try:
            execute_statements(definition.body, function_local)
            return None
        except ReturnSignal as returned:
            return returned.value

    functions.update({node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)})
    try:
        execute_statements([node for node in tree.body if not isinstance(node, ast.FunctionDef)], env)
    except Exception:
        logger.exception("Subject B Python trace could not evaluate the detected source")
        return {
            "status": "unavailable",
            "reason": "The detected code is incomplete or uses an operation outside the safe trace evaluator.",
        }

    # Call a top-level function if the code asks to call it and no print occurred.
    if not output:
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Name) and node.value.func.id in functions:
                    try:
                        value = execute_call_expression(node.value, env)
                        if value is not None:
                            return {"status": "computed", "values": [str(value)], "final_state": env}
                    except Exception:
                        logger.exception("Subject B Python function call could not be traced")
                        return {
                            "status": "unavailable",
                            "reason": "The detected function call could not be traced with the available input.",
                        }

    return {"status": "computed", "values": output, "final_state": env}


def safe_pseudocode_answer(text: str, code: str) -> dict[str, Any]:
    """Trace a bounded recursive pseudocode function using integer expressions."""
    import ast

    lines = code.splitlines()
    header_index = None
    header_match = None
    for index, line in enumerate(lines):
        match = re.match(
            r"^\s*function\s+([A-Za-z_]\w*)\s*\((.*?)\)\s*(?::\s*\w+)?\s*$",
            line,
            re.I,
        )
        if match:
            header_index = index
            header_match = match
            break
    if header_index is None or header_match is None:
        return {"status": "unavailable", "reason": "No supported function declaration was detected."}

    function_name = header_match.group(1)
    parameters = [parameter.split(":", 1)[0].strip() for parameter in header_match.group(2).split(",")]
    parameters = [parameter for parameter in parameters if re.fullmatch(r"[A-Za-z_]\w*", parameter)]
    if not parameters:
        return {"status": "unavailable", "reason": "The function parameters could not be read."}

    one_based = bool(re.search(r"\barray\s*\[\s*1\s*\.\.", header_match.group(2), re.I))
    global_values: dict[str, Any] = {}
    for match in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*(\[[^\]]*\])", text):
        try:
            value = ast.literal_eval(match.group(2))
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, list) and all(isinstance(item, int) for item in value):
            global_values[match.group(1)] = value

    call_matches = list(re.finditer(
        rf"\b{re.escape(function_name)}\s*\(([^()]*)\)",
        text,
        re.I,
    ))
    if not call_matches:
        return {"status": "unavailable", "reason": "No call with concrete arguments was detected."}
    call_arguments = call_matches[-1].group(1).split(",")

    trace: list[str] = []
    recursion_count = 0

    def evaluate_expression(expression: str, local: dict[str, Any], depth: int) -> Any:
        expression = re.sub(r"\bmod\b", "%", expression, flags=re.I)
        expression = expression.replace("<>", "!=")
        expression = re.sub(r"(?<![<>=!])=(?!=)", "==", expression)
        parsed = ast.parse(expression.strip(), mode="eval").body

        def evaluate(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
                return node.value
            if isinstance(node, ast.Name):
                if node.id in local:
                    return local[node.id]
                if node.id in global_values:
                    return global_values[node.id]
                raise ValueError(f"Unknown variable: {node.id}")
            if isinstance(node, ast.List):
                return [evaluate(item) for item in node.elts]
            if isinstance(node, ast.UnaryOp):
                value = evaluate(node.operand)
                if isinstance(node.op, ast.USub):
                    return -value
                if isinstance(node.op, ast.UAdd):
                    return value
                if isinstance(node.op, ast.Not):
                    return not value
            if isinstance(node, ast.BinOp):
                left, right = evaluate(node.left), evaluate(node.right)
                if isinstance(node.op, ast.Add): return left + right
                if isinstance(node.op, ast.Sub): return left - right
                if isinstance(node.op, ast.Mult): return left * right
                if isinstance(node.op, ast.Div): return left / right
                if isinstance(node.op, ast.FloorDiv): return left // right
                if isinstance(node.op, ast.Mod): return left % right
            if isinstance(node, ast.Compare):
                left = evaluate(node.left)
                for operator, comparator in zip(node.ops, node.comparators):
                    right = evaluate(comparator)
                    if isinstance(operator, ast.Eq): valid = left == right
                    elif isinstance(operator, ast.NotEq): valid = left != right
                    elif isinstance(operator, ast.Lt): valid = left < right
                    elif isinstance(operator, ast.LtE): valid = left <= right
                    elif isinstance(operator, ast.Gt): valid = left > right
                    elif isinstance(operator, ast.GtE): valid = left >= right
                    else: raise ValueError("Unsupported comparison")
                    if not valid:
                        return False
                    left = right
                return True
            if isinstance(node, ast.BoolOp):
                values = [bool(evaluate(item)) for item in node.values]
                return all(values) if isinstance(node.op, ast.And) else any(values)
            if isinstance(node, ast.Subscript):
                sequence = evaluate(node.value)
                offset = evaluate(node.slice) - (1 if one_based else 0)
                return sequence[offset]
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id.lower() != function_name.lower():
                    raise ValueError("Unsupported function call")
                arguments = [evaluate(argument) for argument in node.args]
                return run_function(arguments, depth + 1)
            raise ValueError(f"Unsupported expression: {type(node).__name__}")

        return evaluate(parsed)

    def run_block(start: int, local: dict[str, Any], depth: int, execute: bool = True):
        index = start
        while index < len(lines):
            line = lines[index].strip()
            normalized = re.sub(r"\s+", "", line.lower())
            if normalized in {"else", "endif", "endfunction"} or normalized in {"endif;", "endfunction;"}:
                return False, None, index, normalized.rstrip(";")
            if normalized in {"end if", "end function"}:
                return False, None, index, normalized

            conditional = re.match(r"^if\s+(.+?)\s+then\s*$", line, re.I)
            if conditional:
                condition = conditional.group(1).strip()
                condition_value = bool(evaluate_expression(condition, local, depth)) if execute else False
                if execute:
                    state = ", ".join(
                        f"{name}={value}"
                        for name, value in local.items()
                        if not isinstance(value, (list, tuple, dict))
                    )
                    array_reference = re.search(r"\b([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\]", condition)
                    if array_reference:
                        try:
                            element = evaluate_expression(array_reference.group(0), local, depth)
                            state = f"{state}, {array_reference.group(0)}={element}".strip(", ")
                        except (ValueError, IndexError, TypeError):
                            pass
                    trace.append(f"{state}: condition `{condition}` is {str(condition_value).lower()}.")

                returned, value, stop_index, stop = run_block(
                    index + 1,
                    local,
                    depth,
                    execute and condition_value,
                )
                if returned:
                    return True, value, stop_index, stop
                if stop == "else":
                    returned, value, stop_index, stop = run_block(
                        stop_index + 1,
                        local,
                        depth,
                        execute and not condition_value,
                    )
                    if returned:
                        return True, value, stop_index, stop
                if stop == "endif":
                    index = stop_index + 1
                    continue
                return False, None, stop_index, stop

            returned_line = re.match(r"^return\s+(.+?)\s*;?$", line, re.I)
            if returned_line and execute:
                value = evaluate_expression(returned_line.group(1), local, depth)
                trace.append(f"Return value at recursion level {depth}: {value}.")
                return True, value, index + 1, ""
            index += 1
        return False, None, index, ""

    def run_function(arguments: list[Any], depth: int = 0) -> Any:
        nonlocal recursion_count
        recursion_count += 1
        if depth > 100 or recursion_count > 1000:
            raise ValueError("Recursion limit reached")
        if len(arguments) != len(parameters):
            raise ValueError("The function call does not match its parameters")
        local = dict(zip(parameters, arguments))
        returned, value, _index, _stop = run_block(header_index + 1, local, depth)
        if not returned:
            raise ValueError("The function completed without returning a value")
        return value

    try:
        args = [evaluate_expression(argument, global_values, 0) for argument in call_arguments]
        result = run_function(args)
    except Exception:
        logger.exception("Subject B pseudocode could not be traced")
        return {
            "status": "unavailable",
            "reason": "The detected pseudocode is incomplete or uses a construct not supported by this trace.",
        }

    return {"status": "computed", "value": result, "trace": trace}


def normalize_answer_value(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().lower()).strip("\"'[](){}")


def infer_subject_b_answer(part: dict[str, Any], text: str) -> dict[str, Any]:
    choices = part["choices"]

    for line in text.splitlines():
        explicit = re.search(r"(?i)\b(?:answer|correct choice|correct option|正解)\s*[:=]?\s*([A-E])\b", line)
        if explicit:
            label = explicit.group(1).upper()
            choice = next((item for item in choices if item["label"] == label), None)
            return {
                "status": "confirmed",
                "label": label,
                "text": choice["text"] if choice else "",
                "explanation": (
                    f"The provided text explicitly marks choice {label} as correct."
                    if choice
                    else f"The text marks choice {label} as correct, but that choice was not detected in the answer list."
                ),
            }

    code = part["code"]
    if code and re.search(r"^\s*function\s+\w+\s*\(", code, re.I | re.M):
        result = safe_pseudocode_answer(text, code)
        if result["status"] == "computed":
            value = str(result["value"])
            matches = [
                choice for choice in choices
                if normalize_answer_value(choice["text"]) == normalize_answer_value(value)
            ]
            answer = matches[0] if len(matches) == 1 else None
            explanation = f"The recursive calls return {value}."
            if answer:
                explanation += f" That matches choice {answer['label']} ({answer['text']})."
            return {
                "status": "computed",
                "label": answer["label"] if answer else "",
                "text": answer["text"] if answer else value,
                "explanation": explanation,
                "trace": result["trace"],
            }
        return {
            "status": "needs_review",
            "label": "",
            "text": "",
            "explanation": result["reason"],
        }

    if code and detect_problem_language(code) == "Python":
        result = safe_python_answer(code)
        if result["status"] == "computed":
            values = [normalize_answer_value(value) for value in result["values"]]
            if not values:
                final_state = result.get("final_state", {})
                for name, value in final_state.items():
                    values.append(normalize_answer_value(str(value)))

            if choices:
                matches = []
                for choice in choices:
                    choice_value = normalize_answer_value(choice["text"])
                    if choice_value in values:
                        matches.append(choice)
                    elif any(choice_value and (choice_value in value or value in choice_value) for value in values):
                        matches.append(choice)
                if len(matches) == 1:
                    choice = matches[0]
                    return {
                        "status": "computed",
                        "label": choice["label"],
                        "text": choice["text"],
                        "explanation": (
                            f"Tracing the Python code gives {', '.join(result['values'])}. "
                            f"That result matches choice {choice['label']} ({choice['text']})."
                        ),
                    }

            if len(values) == 1:
                return {
                    "status": "computed",
                    "label": "",
                    "text": result["values"][0],
                    "explanation": (
                        f"Tracing the Python statements produces {result['values'][0]}."
                        if result["values"]
                        else "Tracing the Python statements produces this final state: "
                        + ", ".join(f"{name} = {value}" for name, value in result.get("final_state", {}).items())
                        + "."
                    ),
                }

        if choices:
            return {
                "status": "needs_review",
                "label": "",
                "text": "",
                "explanation": result.get(
                    "reason",
                    "The code did not produce a unique result that could be matched to one answer choice.",
                ),
            }

    if choices:
        return {
            "status": "needs_review",
            "label": "",
            "text": "",
            "explanation": (
                "I could not calculate a unique answer from the detected text. "
                "Check the recognized question and code, then trace each branch using the exact input."
            ),
        }

    return {
        "status": "needs_review",
        "label": "",
        "text": "",
        "explanation": (
            "No answer choices or explicit input/output example were detected, so a specific answer cannot be confirmed. "
            "Check the extracted question and add its choices or sample input."
        ),
    }


def build_subject_b_explanation(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    partition = partition_subject_b_text(cleaned)
    lines = partition["code"].splitlines() if partition["code"] else cleaned.splitlines()
    language = detect_problem_language(cleaned)

    line_explanations = []
    for number, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            continue
        line_explanations.append(
            {
                "number": number,
                "code": raw_line,
                "explanation": explain_subject_b_line(raw_line, language),
            }
        )

    lower = cleaned.lower()
    logic = [
        "Read the input format and constraints before choosing a method.",
        "Identify the variables or data structures that must retain state.",
    ]
    if re.search(r"\b(for|while|repeat)\b|\bfor\s*\(|while\s*\(", lower):
        logic.append("Process the data repeatedly, updating the state once per iteration.")
    if re.search(r"\b(if|else|when|where|condition)\b", lower):
        logic.append("Evaluate each condition in order and follow only the matching branch.")
    if re.search(r"\b(sort|sorted|bubble|merge|quick)\b", lower):
        logic.append("Arrange or compare values before producing the final answer.")
    if re.search(r"\brecursive|recursion|return\s+\w+\s*\(", lower):
        logic.append("Reduce the problem to one smaller subproblem and combine its result with the current step.")
    logic.append("Trace the algorithm with a small sample, verify the output format, and compare edge cases.")

    if re.search(r"\bfor\s*\(|\bfor\s+\w+\s+in\s+", lower):
        complexity = "Typically O(n) for a single pass; nested loops may require O(n^2) or more."
    elif re.search(r"\bwhile\s*\(|\bwhile\s+", lower):
        complexity = "Depends on how quickly the loop state changes; trace the number of iterations."
    elif re.search(r"\bsort\b|\bsorted\b", lower):
        complexity = "Sorting-based solutions are commonly O(n log n), plus O(n) for the resulting pass."
    else:
        complexity = "Analyze the number of iterations and data operations to derive the final time complexity."

    answer = infer_subject_b_answer(partition, cleaned)

    return {
        "language": language,
        "lines": line_explanations,
        "logic": logic,
        "complexity": complexity,
        "question": partition["question"],
        "choices": partition["choices"],
        "answer": answer,
    }


@app.route("/style.css")
def local_stylesheet():
    """Serve public CSS during local Flask development.

    On Vercel, files in public/ are served directly by its static CDN.
    """
    return send_from_directory(PUBLIC_DIR, "style.css")


@app.route("/subject-b", methods=["POST"])
def subject_b():
    code_problem = request.form.get("code_problem", "").strip()
    uploaded_file = request.files.get("subject_image")

    if code_problem:
        if len(code_problem) > MAX_CODE_PROBLEM_CHARS:
            flash("The pasted problem is too long. Please use 20,000 characters or fewer.")
            return redirect(url_for("index"))
        source_text = code_problem
        source_label = "Pasted code or problem"
    else:
        if not uploaded_file or not uploaded_file.filename:
            flash("Paste a code problem or choose an image.")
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
            flash("Please use an image smaller than 4 MB.")
            return redirect(url_for("index"))

        try:
            source_text = extract_subject_b_text(file_bytes)
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("index"))
        except Exception:
            logger.exception("Subject B image OCR failed")
            flash("The Subject B image could not be processed. Please try again or paste the problem as text.")
            return redirect(url_for("index"))

        if not source_text.strip():
            flash("No readable code or problem text was found in the image.")
            return redirect(url_for("index"))
        source_label = "Image OCR"

    explanation = build_subject_b_explanation(source_text)
    return render_template(
        "subject_b_result.html",
        source_text=source_text,
        source_label=source_label,
        explanation=explanation,
    )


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
