# nkz's Inference (iQOO 15 local LLM app)

Local GGUF inference tuned for the iQOO 15 (Snapdragon 8 Elite Gen 5): CPU, Adreno GPU (OpenCL) and
Hexagon NPU backends. No logging, no telemetry. The only permission is INTERNET.

## Status
- [x] Milestone 1: native layer + workflow (built green)
- [x] Milestone 2: app shell: chat, model import, settings, Material You, no animations
- [x] Milestone 3: Hugging Face browser, documents + retrieval, web search with automatic fallback  <- this zip
- [ ] Later: OCR / vision for pictures and scanned PDFs, embedding-based retrieval

## Build
1. Replace the old `.github/workflows/native.yml` with `.github/workflows/build.yml` (delete the old file).
2. Upload everything else from this zip to the repo (keep folder structure).
3. Actions -> "Build app" -> Run workflow. The `iqoo-llm-apk` artifact is the installable APK.
4. Optional, so updates install over the old version: create a keystore once and add repo secrets
   `KEYSTORE_B64` (base64 of the .jks) and `KEYSTORE_PASS`, with key alias `app`.
   Without them each build uses a temporary key and you must uninstall the previous build first.

If a step fails, send Claude the failing step's log.

## Layout
- `native/jni`: llama.cpp bridge (C++), added into the llama.cpp tree by the workflow
- `app/`: Kotlin + Jetpack Compose app. All app data lives in the app's private folder:
  `models/`, `chats/`, `settings.json`

Licenses: llama.cpp is MIT.
