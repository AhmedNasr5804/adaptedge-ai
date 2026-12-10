# Phase A: compute and API setup (status and steps)

Recorded 10 December 2026. What was actually used for the submission build is marked **USED**.

## 1. Local environment (USED)

- Python 3.11.16 in `.venv`, created with `uv venv --python 3.11 .venv`.
- CPU PyTorch 2.15.0 and torchvision 0.29.2 from `https://download.pytorch.org/whl/cpu`, plus onnxruntime 1.32,
  LightGBM 4.7, scikit-learn 1.9, OpenCV 5.1, edge-tts 7.4, FastAPI and Playwright.
- `python -m adaptedge doctor` prints every version and writes `outputs/doctor.json`.
- ffmpeg 9.0.1 (gyan.dev essentials build) was already on PATH.

## 2. GPU training: why Colab was not used

The machine has an RTX 3060 Laptop GPU (6 GB), but the connection on build day measured about 1.2 MB/s with
intermittent timeouts. The CUDA PyTorch wheel (~3 GB) would have taken longer than the whole time box, so we
switched to the CPU wheel. MobileNetV3-Small takes ~13 s per epoch on the i7-12650H, so CPU training was fast
enough. This is logged in `docs/LIMITATIONS.md`.

The Colab CLI was not set up. Notes for later (Phase C):

- The official package is `google-colab-cli` (repo `googlecolab/google-colab-cli`, announced on the Google
  Developers Blog, June 2026). Other projects use the same "colab-cli" name; do not install those.
- Third-party reviews report Linux/macOS support only. On this Windows laptop, run it inside WSL (Ubuntu).
- Typical flow from the README: `uv tool install google-colab-cli` → sign in when prompted (a browser opens;
  use the Google account that holds the AI Pro subscription) → `colab new --gpu T4` (or L4/A100) →
  `colab exec -f script.py` → `colab stop`. Check remaining compute units at colab.research.google.com →
  *Runtime → View resources* before choosing an A100.
- `scripts/colab_train.sh` wraps that flow for our training commands. It is untested, because the CLI was
  never authenticated on this machine.

## 3. Gemini API (needed for the LLM explanation layer)

1. Open https://aistudio.google.com/apikey and sign in with the AI Pro Google account.
2. Click **Create API key** and copy the key.
3. Create `E:\src\AdaptEdge\.env` with the line `GEMINI_API_KEY=...` (the file is git-ignored).
4. Optional: add `GEMINI_MODEL=<model id>` to pick a model. `scripts/llm_eval.py` lists the models available
   to the key and records which ones it compared.

The key is used only by the local FastAPI server (`adaptedge/server.py`) and the offline explanation scripts.
It is never written into `web/`.

## 4. Antigravity CLI

`agy` 1.5.14 is installed. We did not delegate to it: the page, planner port and predictors share exact
interfaces, so a single author was safer under the deadline.

Sources: [Introducing the Google Colab CLI](https://developers.googleblog.com/en/introducing-the-google-colab-cli/),
[googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli),
[Gemini API rate limits](https://ai.google.dev/gemini-api/docs/rate-limits).
