# nkz's Inference

Local GGUF chat for the iQOO 15 and Snapdragon 8 Elite Gen 5. The ARM64 APK contains llama.cpp, the Adreno OpenCL and Hexagon backends, and the v81 DSP kernel. Inference and document retrieval happen on the phone.

## Use

- In **Models**, import a GGUF or download one from Hugging Face. Load it to start chatting. **Unload** frees the model, context, and image projector while keeping the files and chats.
- **Settings → Backend → Auto** tries the NPU, GPU, and CPU in that order. It retries with the next backend if model loading or decoding fails. The chat header shows the active backend. The NPU status in Settings distinguishes a missing FastRPC driver from a failed Hexagon session. OriginOS must expose the public driver to the app.
- **Automatic context length** estimates capacity from available RAM, model files, and GGUF metadata. Manual context, CPU threads, batch size, and sampling controls are also available.
- **Settings → Response length** offers up to 32,768 final-answer tokens and a separate Think budget. The model's context is shared by chat history, excerpts, reasoning, and the answer. Use a larger context if both limits cannot fit. If the model ends before answering, the app retries once with the same retrieved evidence and Think off.
- The **Web** chip enables DuckDuckGo search or reading HTTPS links in the message. Keyless Keenable is the default fallback for new installs. Settings let you reorder providers, add a Keenable key or another provider, and test the chain.
- Import PDFs with selectable text, DOCX, PPTX, XLSX, or text in **Manage docs** and turn on **Docs** to retrieve passages. Image-only PDFs require OCR outside the app.
- For vision, import the matching `mmproj` GGUF using **Add image projector** under the model. Load the model, then use **Image** to attach a picture to a message. The image encoder runs on CPU.
- Model reasoning appears in a collapsible card when the model emits reasoning delimiters. **Settings → Behavior** controls whether the chat scrolls as a reply streams.

The app has no analytics or app-generated logs. Internet is the only platform permission it requests, for Hugging Face and explicitly enabled web requests. Models, projectors, settings, documents, and chats stay in private app storage.

## Build

The **Build app** workflow produces a signed ARM64 APK in the `iqoo-llm-apk` artifact. It also supports manual dispatch. The Snapdragon build uses the pinned llama.cpp version, FP16, dot-product and I8MM CPU instructions, O3 and LTO. The build adds Clang's Oryon scheduling flag when available, enables compatible KleidiAI CPU kernels, and strips the ARM libraries.

For in-place updates, set the `KEYSTORE_B64` and `KEYSTORE_PASS` repository secrets using the original signing key with alias `app`. Without those secrets, each run creates a temporary key. Android requires the same signing certificate for an update that retains app data.

llama.cpp is MIT licensed.
