# iQOO 15 local LLM app

Local GGUF inference tuned for the iQOO 15 (Snapdragon 8 Elite Gen 5): CPU, Adreno GPU (OpenCL) and
Hexagon NPU backends, no logging, no telemetry.

## Status
- [x] Milestone 1: native layer (`native/`) + workflow that builds it  ← you are here
- [ ] Milestone 2: Android app (Compose / Material You, no animations) on top of SmolChat
- [ ] Milestone 3: settings, Hugging Face browser, RAG, web search with fallbacks, APK workflow

## Try milestone 1
1. Create a GitHub repo and upload this folder's contents (keep the `.github`, `native` folders).
2. Actions tab -> "Build native libraries (milestone 1)" -> Run workflow.
3. A green run uploads an `iqoo-native-libs` artifact. If it fails, copy the failing step's log to Claude.

Licenses: llama.cpp is MIT. The SmolChat base used later is Apache-2.0.
