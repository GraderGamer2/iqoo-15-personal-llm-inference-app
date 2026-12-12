# nkz's Inference

Local GGUF chat for the iQOO 15 and Snapdragon 8 Elite Gen 5. The ARM64 APK contains llama.cpp, the Adreno OpenCL and Hexagon backends, and the v81 DSP kernel. Inference and document retrieval happen on the phone.

## Use

- In **Models**, import a GGUF or download one from Hugging Face. Load it to start chatting. **Unload** frees the model, context, and image projector while keeping the files and chats.
- **Settings → Hexagon sessions** selects one, two, or three virtual sessions on the same NPU. **Auto** estimates the split from the GGUF size and context. If multiple sessions fail to open, load, or decode, the app tries fewer sessions before switching backends. The chat header shows the actual session count when a split is active. OriginOS must expose the public FastRPC driver.
- **Settings → NPU power profile** controls the clock targets for the next Hexagon request. **Burst** requests the highest clocks and uses the most power. **Sustained high** is the default and allows dynamic clock scaling for longer runs. **Balanced** requests lower clocks to reduce heat and battery use.
- **Benchmark model** compares prompt processing and decoding on the loaded GGUF with fixed inputs and matching context and precision settings. It reloads one backend at a time and restores the original configuration afterward. **Backend → Auto** uses the fastest combined result for the matching model, settings, and NPU power profile during this app session. Its default order is Hexagon, Adreno, then CPU.
- **Automatic context length** estimates capacity from available RAM, model files, and GGUF metadata. If context allocation fails, the app retries with smaller compute buffers or a smaller context while keeping the weights loaded.
- **Settings → Response length** offers up to 32,768 final-answer tokens and a separate Think budget. The model's context is shared by chat history, excerpts, reasoning, and the answer. Use a larger context if both limits cannot fit. If the model ends before answering, the app retries once with the same retrieved evidence and Think off.
- The **Web** chip enables DuckDuckGo search or reading HTTPS links in the message. Keyless Keenable is the default fallback for new installs. Settings let you reorder providers, add a Keenable key or another provider, and test the chain.
- Import PDFs with selectable text, DOCX, PPTX, XLSX, or text in **Manage docs** and turn on **Docs** to retrieve passages. Text is extracted once. A bounded in-memory keyword index speeds up repeated document queries.
- For vision, import the matching `mmproj` GGUF using **Add image projector** under the model. Use **Image** to attach a picture or a scan saved as an image. The image encoder prefers Adreno with any text backend and retries on CPU if it fails. The reply footer shows the image encoder used.
- Model reasoning and sources have separate collapsible sections. **Jump to reasoning** returns to the reasoning header. The reply footer reports reused prompt tokens when the live context has a matching prefix.

The app has no analytics or app-generated logs. Internet is the only platform permission it requests, for Hugging Face and explicitly enabled web requests. Models, projectors, settings, documents, and chats stay in private app storage.

## Idle behavior

Opening the app keeps the selected model asleep. It loads on Send, Load, or Benchmark. While you read, the accelerator releases its performance votes and waits for work. The foreground model retains its weights and prompt cache so another message can start quickly. After the app goes to the background, it releases the loaded model once inference is idle. The next message reloads the model and may need to process the chat history again. Active downloads continue until they finish or you pause them.

## Inference overhead

- CPU workers belong to the loaded context. They block when their graph finishes and are released on unload. The native bridge reuses the same workers during prompt processing, token generation and the model benchmark.
- Burst keeps the driver's default completion polling. Sustained high caps polling at 2 ms per batch before blocking, and Balanced waits without polling. Drivers that lack nonblocking reads always use blocking waits. These settings do not override Android thermal limits.
- Adreno programs can be reused from the private Android code cache. A change in the source, compiler options or driver invalidates the relevant binary. This cache contains no conversations.
- Prompt preparation counts the model's own tokens in native memory. Long histories are trimmed by complete exchanges, with the selected prompt staged for generation. Retrieval still uses fresh evidence for each question.
- While a thought is collapsed the app keeps accumulating the text without publishing every intermediate thought. Only the live row needs streaming updates. The entire answer and reasoning are saved at the end, including partial replies stopped by the user.

## Verification

See the [0.5.3 performance report](PERFORMANCE.md) for measurements, the [offline temperature simulator](benchmarks/iQOO15-Inference-Lab.html) and on-device checks.

Run `gradle :app:test :app:assembleRelease` with the native libraries in place. The Android workflow runs the same tests before publishing. They cover streaming, UTF-8 boundaries, reasoning, prompt selection, backend fallbacks, document ranking and Markdown.

For an on-device comparison, use the same GGUF, context, threads, batch, cache settings and NPU profile. Run **Benchmark model** from the same starting temperature and compare prompt and decode rates separately. The fixed replay uses up to 512 input tokens and 64 decode steps. It excludes sampling and display work. Check longer Web + Think conversations separately, as the short replay does not measure sustained heating.

## Build

The **Build app** workflow produces a signed ARM64 APK in the `iqoo-llm-apk` artifact. It also supports manual dispatch. The Snapdragon build uses the pinned llama.cpp version, FP16, dot-product and I8MM CPU instructions, O3, LTO, and Clang's precise floating-point model. The build adds Clang's Oryon scheduling flag when available, enables compatible KleidiAI CPU kernels, and strips the ARM libraries. The backend checks each tensor's actual format and shape before offloading.

For in-place updates, set the `KEYSTORE_B64` and `KEYSTORE_PASS` repository secrets using the original signing key with alias `app`. Without those secrets, each run creates a temporary key. Android requires the same signing certificate for an update that retains app data.

llama.cpp is MIT licensed.
