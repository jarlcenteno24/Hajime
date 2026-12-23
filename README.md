# Hajime

AI-powered Japanese reading assistant for ACTION trainees.

This repository is arranged for shared GitHub/GitLab development and Vercel deployment. The Flask entry point is `app.py`, and static files are served from `public/` on Vercel.

## Project structure

```text
Hajime/
├── app.py
├── requirements.txt
├── .python-version
├── .gitignore
├── vercel.json
├── README.md
├── templates/
│   ├── index.html
│   └── result.html
└── public/
    └── style.css
```

## Run locally on Windows

Python 3.14 is selected in `.python-version`.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

The first image-processing request may download EasyOCR model files. Locally, the model cache is stored in `.cache/easyocr/`, which is excluded from Git.

If PowerShell blocks activation, use this command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Deploy through GitHub or GitLab to Vercel

1. Create a shared repository for the team.
2. Put the contents of this folder in the repository root.
3. Commit and push the code to the repository's default branch.
4. In Vercel, create a project and import the GitHub or GitLab repository.
5. Keep the project root as the repository root. Vercel should detect the Flask app from `app.py`.
6. Deploy. Vercel installs the packages listed in `requirements.txt` and serves `public/` as static assets.
7. Add a strong `SECRET_KEY` environment variable in Vercel Project Settings before using the app publicly, then redeploy.

No `run_windows.bat`, uploaded virtual environment, or local OCR model cache should be committed.

## Team workflow

- Keep `main` as the stable branch.
- Each team member should create a feature branch for their changes.
- Push the feature branch and open a Pull Request (GitHub) or Merge Request (GitLab).
- Review and merge approved changes into `main`.
- Connect Vercel to the same repository. Pushes and merges can trigger Preview and Production deployments according to the Vercel Git settings.

## Important deployment notes

- Uploads are read into memory and are not saved to an `uploads/` or `outputs/` directory.
- The annotated preview is returned as a compact data URL so a later request does not need to retrieve a file from an instance-local folder.
- The application accepts uploads up to 4 MiB to stay below Vercel's default 4.5 MB function request-body limit.
- OCR runs on the full uploaded image. The returned preview is resized/compressed only after recognition.
- On Vercel, EasyOCR model files are cached under `/tmp/easyocr`. `/tmp` is temporary and is not durable storage; a new instance may need to download model weights again.
- The code requests CPU inference and uses beam search plus rotation trials. This favors recognition quality over speed, but increases processing time.
- Image overlay placement still uses each OCR detection box. It is not yet true per-word or per-kanji furigana alignment.
- If no Japanese font is found on the server, the reading results still appear, but the image overlay may not render Japanese glyphs correctly. Set `HAJIME_FONT_PATH` to a Japanese font file available to the deployment if needed. Do not commit a font unless your team has verified its license.
- SudachiPy is pinned to 0.6.11 with the 20260428 dictionary because SudachiPy 0.7 changed dictionary format compatibility. Revisit these pins together when upgrading.

## Vercel resource warning

This is a deployment candidate, not a guarantee that EasyOCR will run successfully on every Vercel plan. EasyOCR depends on PyTorch and other native/scientific packages. Vercel's standard Python Function bundle limit is 500 MB uncompressed, and Hobby functions have 2 GB memory. The CPU-only PyTorch wheels reduce the installation footprint, but the actual Vercel build size and runtime memory must be checked in deployment logs. If the bundle or memory limit is exceeded, this OCR stack will need a lighter inference runtime/model or a different hosting arrangement.

Vercel currently documents a Large Functions beta for larger bundles; availability and account eligibility should be checked in the Vercel dashboard. A larger bundle does not raise the Hobby memory ceiling.

## Current feature scope

- Japanese and English OCR with EasyOCR.
- Japanese readings from SudachiPy, with pykakasi fallback.
- Hiragana and romaji display.
- English translation for recognized Japanese text.
- N4 and N5 vocabulary flashcards loaded from the JLPT Vocabulary API.
- Annotated image preview and download.

## Before using this publicly

This repository is prepared for Git-based collaboration and a Vercel deployment attempt, but it is not a guarantee that the EasyOCR/PyTorch stack will fit Vercel Hobby. The CPU-only wheels reduce unnecessary GPU dependencies; they do not make PyTorch small. Confirm the Vercel build bundle size, cold-start behavior, model download time, and peak memory with a Preview deployment before treating it as production-ready.

The current PyTorch pairing follows the official installation pairing `torch==2.14.1` with `torchvision==0.29.1`, using the CPU wheel index. SudachiPy 0.6.11 is paired with the 20260428 core dictionary to stay on the v0.6 dictionary format. Check release compatibility again before upgrading either package.
