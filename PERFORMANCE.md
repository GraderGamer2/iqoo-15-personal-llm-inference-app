# iQOO 15 performance report

December 12, 2026 · nkz's Inference 0.5.3 · Snapdragon 8 Elite Gen 5

[Code changes from 0.5.2](https://github.com/GraderGamer2/iqoo-15-personal-llm-inference-app/compare/9df25a851cd5086ded83602a390dbec04816f771...f7e3888fcdad064c598d9f91a4deed3f55a690c6) · [Build and APK](https://github.com/GraderGamer2/iqoo-15-personal-llm-inference-app/actions/runs/48929191221) · [Interactive temperature simulator](benchmarks/iQOO15-Inference-Lab.html)

Long chats took less CPU time to prepare. The app created fewer temporary strings while reasoning and launched fewer worker threads. Full inference results were mixed, including slower Qwen prompt processing in the six-thread CPU tests. Phone speed, battery life, NPU throughput and heat still need measurements on the iQOO 15. Inference still needs power. The display, memory traffic and model calculations still consume power.

## Verified release

- App changes are on main at [f7e3888](https://github.com/GraderGamer2/iqoo-15-personal-llm-inference-app/commit/f7e3888fcdad064c598d9f91a4deed3f55a690c6). The local Android build passed all eight unit tests, release lint and R8. The first local lint attempt crashed. The next build passed with checks enabled.
- The [first packaging job](https://github.com/GraderGamer2/iqoo-15-personal-llm-inference-app/actions/runs/48921163490) failed when Maven Central returned HTTP 429. The [build fix](https://github.com/GraderGamer2/iqoo-15-personal-llm-inference-app/commit/06a1c4b94f9168b21a822367d80cb4c4703e7f9e) alternates between Google's Maven Central mirror and the primary endpoint on retries. Both jobs passed on the new run, including unit tests, release lint, R8, APK signature and library checks.
- [Download the signed APK archive](https://github.com/GraderGamer2/iqoo-15-personal-llm-inference-app/actions/runs/48929191221/artifacts/16596948000). The 0.5.3 APK is 13,532,112 bytes, down 97,808 bytes from the previous 13,629,920. The native archive shrank from 8,358,465 to 8,248,850 bytes. The build confirmed Oryon tuning, ARM64 only, CPU, OpenCL, Hexagon and a single v81 DSP library. The workflow archive SHA-256 is `2d0975a831e445e4295bfcb03fef031bd8ef6ea201949551c8a9f06f9da4a1c1`. This digest applies to the ZIP as downloaded.
- **Signing warning.** The 0.5.2 and 0.5.3 workflow builds each generated a different temporary signing key. Android will reject an in-place update signed with another key. Uninstalling deletes private chats, documents, models and settings. Preserve important data before removing an existing install.
- The offline simulator is separate from the app. Download the HTML file and open it in a browser. It adds no background task, telemetry or runtime dependency to the APK.

## Where processing time went

| Work | Change in 0.5.3 | Code |
| --- | --- | --- |
| CPU inference | One worker pool per loaded context, shared between prompt and decode. Workers block between graphs and are freed on unload. | [JNI bridge](native/jni/iqoo_llm.cpp) |
| NPU completion waits | Burst retains the driver default. Sustained high caps the normal 50 ms polling window at 2 ms. Balanced blocks immediately. Drivers without nonblocking reads already block. Existing power release and Android thermal controls remain. | [Hexagon patch](native/jni/hexagon-idle.patch) |
| Adreno | Reuse compiled kernels in the app's private code cache when the device, driver, source and compiler options match. Image projection still prefers GPU with CPU fallback. | [Engine](app/src/main/java/app/iqoo/llm/Engine.kt) |
| Long Web + Think prompts | Encode complete exchanges once, find the fitting suffix by whole turns, stage the selected template and token IDs natively. Keep web evidence for the final-answer retry. | [Context fitting](app/src/main/java/app/iqoo/llm/ContextWindow.kt) |
| Streaming | Publish the first piece and delimiters immediately. Batch small native callbacks, limit long-message updates and skip hidden previews. Collapsed reasoning accumulates without copying the entire thought each update. Keep completed Markdown blocks separate. | [Streaming](app/src/main/java/app/iqoo/llm/ReplyStream.kt) |
| Retrieval and I/O | Use bounded stable top results, cache document metadata, read and write chat JSON incrementally, wait for web results without a polling timer and buffer downloads. | [Ranking](app/src/main/java/app/iqoo/llm/Rag.kt) and [storage](app/src/main/java/app/iqoo/llm/Store.kt) |
| Images | Convert 32 rows at a time. A 1024 × 1024 image needs 128 KiB of temporary integer pixels instead of 4 MiB. This excludes the bitmap and final RGB data. | [Image conversion](app/src/main/java/app/iqoo/llm/ChatImage.kt) |

## Before and after

These are measurements of application code on a shared Linux x86-64 Xeon Platinum 8573C host. They do not measure Android display work, ART, Adreno, Hexagon, battery draw or phone temperature. The same model precision and settings were used for both releases.

| Workload | 0.5.2 | 0.5.3 |
| --- | ---: | ---: |
| 80 exchanges, 240-token prompt budget, CPU time | 683.82 ms | 53.81 ms |
| Same history with room for all 1,712 tokens | 16.49 ms | 15.51 ms |
| Java allocation for the tight prompt | 1,431,400 B | 12,936 B |
| 30,000 characters of collapsed reasoning, snapshots | 750 | 1 |
| Collapsed reasoning, cumulative allocation | 22,787,952 B | 107,360 B |
| Expanded reasoning, cumulative allocation | 22,787,952 B | 11,402,280 B |
| Rank 320 indexed passages 200 times, CPU time | 103.64 ms | 18.82 ms |
| Same ranking, cumulative allocation | 7,779,200 B | 2,513,600 B |
| New worker starts during one six-thread replay | 330 | 0 |

The prompt harness reproduced the old whole-exchange trimming loop using the old Kotlin bridge and compared it with the new PromptHistory.fit using Qwen3-0.6B Q8_0. Medians of nine runs after three warm-ups. Both selected 240 tokens in the tight test and 1,712 with room to spare. Timing excludes model loading and inference.

Streaming and retrieval used the compiled Kotlin release classes before R8 on JDK 21. Medians of 15 runs after six warm-ups using thread CPU time and allocated bytes. The stream received 6,000 five-character pieces, with a preview requested every eight pieces. Final text and reasoning matched. Ranking used 262,774 indexed characters across 12 sources and returned the same five hits. Allocations are cumulative and do not measure peak memory.

### CPU model replay

| Model and threads | Prompt tokens/s, old → new | Decode tokens/s, old → new | Full replay time, old → new |
| --- | ---: | ---: | ---: |
| SmolVLM-256M-Instruct Q8_0, 2 threads, text | 212.81 → 225.47 | 55.41 → 62.43 | 3.84 → 3.45 s |
| Qwen3-0.6B Q8_0, 6 threads, first series | 105.92 → 84.93 | 5.36 → 7.62 | 19.59 → 14.95 s |
| Qwen3-0.6B Q8_0, 6 threads, repeat | 99.40 → 49.98 | 5.64 → 1.97 | 16.79 → 46.64 s |
| Qwen3-0.6B Q8_0, 1 thread, control | 25.71 → 27.39 | 5.48 → 4.95 | 33.29 → 33.37 s |

The Qwen prompt stage slowed by about 20% in the first series. A local Android build also ran during that series. Its decode rates ranged from 2.02 to 6.87 tokens/s before and 3.11 to 13.63 after. The shared machine is noisy. There is no reliable whole-phone speedup estimate from these numbers.

Both JNI versions used the same CPU build of [llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44) with OpenMP off. The native benchmark used a 4,096-token context and batch 512. Each replay includes a 32-token warm-up, 512 prompt tokens and 64 fixed decode steps. No sampling, network or display work. The process order was old, new, new, old with fixed CPU affinity. Discard the first replay per process and take six measured replays per version. A host-only pthread counter measured five worker starts at load for six threads, followed by zero during the measured work. The counter is absent from the app.

The JNI smoke tests covered text, reasoning, a red image with the SmolVLM projector, stop, unload and reload. A repeated 240-token prompt reused 239 tokens. Forcing a tiny reasoning budget produced an empty answer once. Replaying the app's final-only retry with the same test excerpt returned Tokyo. No live search provider was used in that fixture. A 1,345,254-byte Unicode chat survived old-to-new and new-to-old storage checks.

The repeat used the same Qwen GGUF after the local build had finished. Median process CPU time per replay was 81.56 → 175.40 s. Decode ranged from 0.41 to 20.52 and 0.53 to 5.27 tokens/s for the old and new versions respectively. Other activity on this shared host was uncontrolled. The worker counts and allocation reductions are more reliable than the timing differences.

Across two 15-second windows after the last replay, the five workers created at load accumulated zero additional scheduled CPU time. The workers exited after unload. A separate check before the first replay also measured zero scheduled time across the five workers during 20 seconds of idle with Qwen loaded. This Linux scheduler measurement excludes the rest of the process and the screen. It cannot establish Android standby power.

### Interpreting the slowdown

The six-thread repeat was slower in both stages, and prompt processing was slower in both six-thread series. The results cannot rule out a regression on CPU. The same old binary took between 7.18 and 162.65 seconds on the same input during the repeat. Host contention and scheduling differed considerably across runs. None of these comparisons times the Snapdragon or its NPU.

A [single-thread control](benchmarks/host/qwen-single-0.5.3.csv) used the same binary pair and model on logical CPU 3. It overlapped part of the repeat on a separate CPU. Its median process CPU time was 29.11 → 27.92 s. There are no secondary inference workers at one thread. Median wall time was nearly unchanged at 33.29 versus 33.37 seconds. This control shows timing variation even without creating workers. Do not use it to select a phone thread count.

To isolate worker overhead, [a paired test](benchmarks/host/pool.cpp) ran 66 tiny 32 × 32 float additions with six threads, alternating the order of a fresh and a reused pool. It checked all 1,024 output values after every block. After omitting the warm-up pair, the reused pool finished sooner in all [eight pairs](benchmarks/host/pool-0.5.3.csv). Median wall time dropped from 204.87 to 11.37 ms per block. Median aggregate CPU time fell from 757.87 to 42.62 ms. This isolates the cost of dispatching small graphs. Matrix operations, synchronization during larger graphs and memory bandwidth dominate real inference.

With the same six-thread Qwen model kept loaded, a Linux-only test alternated between new workers per graph and a shared pool. It called llama_detach_threadpool or llama_attach_threadpool immediately before each replay, reversing the order between pairs. After a warm-up pair, the shared pool finished sooner in all three pairs. Decoding improved in all three and prompt processing slowed in two. The medians for fresh and shared workers were 104.36 → 70.95 prompt tokens/s, 4.13 → 16.30 decode tokens/s and 20.72 → 11.71 seconds per replay. Reload time was excluded from both comparisons. Keeping the same context removed possible differences at load time, but external CPU load still varied. [Paired results](benchmarks/host/qwen-paired-0.5.3.csv)

The work that is demonstrably cheaper is scheduling small graphs, preparing overlong histories, handling hidden reasoning and ranking passages. For actual throughput, use the phone's Benchmark model result for the chosen model and profile. Avoid choosing a new default backend from these desktop timings.

### Reproduce the six-thread repeat

The [host runner](benchmarks/host/replay.sh) compares the original JNI source with the current checkout using the real fixed-token benchmark. It requires Linux x86-64 with AVX2, CMake, a C++17 compiler, a JDK 21 installation in JAVA_HOME and the baseline commit in local Git history. Pass a clean checkout of [llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0), the [Qwen3-0.6B-Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) and a dedicated build directory outside the app. The runner checks the exact upstream commit. It does not download any model.

```bash
IDLE_SECONDS=15 THREADS=6 ROUNDS=3 taskset -c 0,1,2,4,6,8 \
  bash benchmarks/host/replay.sh ../llama.cpp ../qwen.gguf ../host-run >replay.csv
```

Adjust the affinity list to six available processors. [Raw replay results](benchmarks/host/qwen-0.5.3.csv) include round -1 for each process. Discard these warm-up rows when calculating medians. Process CPU time adds up CPU work across threads and can exceed elapsed wall time. The repeat used the JDK operating system bean for process time and Linux per-thread scheduler counters for idle time. It ran without the first series' thread counter. No benchmark code is included in the Android app beyond its existing native replay.

To repeat the one-thread control, set THREADS=1, IDLE_SECONDS=0 and pin the runner to one processor. The model used for these replays had SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`. To run the isolated worker test after the host build, use the same checkout and build directories.

```bash
g++ -O2 -std=c++17 -I../llama.cpp/ggml/include benchmarks/host/pool.cpp \
  -L../host-run/host/bin -lggml-cpu -lggml-base -pthread -o ../host-run/pool
LD_LIBRARY_PATH=../host-run/host/bin taskset -c 0,1,2,4,6,8 ../host-run/pool
```

## Temperature simulation

Assume a 25 °C room, a 30 °C starting back surface, 2.6 °C/W thermal resistance and a six-minute response time. The following are illustrative whole-phone power scenarios. No wattage has been measured for any in-app profile.

| Assumed power | 1 min | 5 min | 10 min | 20 min |
| --- | ---: | ---: | ---: | ---: |
| 4 W | 30.8 °C | 33.1 °C | 34.4 °C | 35.2 °C |
| 6 W | 31.6 °C | 36.0 °C | 38.6 °C | 40.2 °C |
| 8 W | 32.4 °C | 38.9 °C | 42.8 °C | 45.2 °C |

The calculation is T(t) = room + R × power + (start − room − R × power) × exp(−t / τ). Time and τ are in minutes. A reply's active seconds equal prompt time plus total reasoning and answer tokens divided by decode speed. The simulator also models cooling between replies.

A [published iQOO 15 gaming test](https://www.sohu.com/a/945825387_121124374) reported a 46.5 °C peak on the back after 20 minutes at 8.455 W. The default resistance was chosen to approximate this result and gives 46.4 °C. The same review measured 38.1 °C after ten minutes at 3.631 W, while this formula gives 33.6 °C. The 4.5 °C miss shows the uncertainty. Neither starting surface nor response time was measured in the review. Workload, charging, case, airflow, screen and changing clocks affect the outcome. This is a surface estimate only. It cannot predict chip or battery temperatures or the point when the phone throttles.

## Compilation and remaining checks

The release targets ARM64 only, the Hexagon v81 skeleton, ARMv8.7-A with FP16, dot product and I8MM, Oryon scheduling when accepted by Clang, KleidiAI, O3, LTO, precise floating point, R8 and resource shrinking. The build enables section removal and safe identical code folding, keeps the embedded Adreno kernels and disables OpenCL profiling. No global fast math, forced ARMv9.1 or guessed profile-guided optimization. There is no representative on-device profile yet.

1. Keep a consistent signing key for future releases using the existing KEYSTORE_B64 and KEYSTORE_PASS secrets with alias `app`. A new key cannot recover the certificate of an older temporary-key install.
2. For a phone comparison, keep the GGUF, context, batch, thread count, KV type, room, brightness, charge state and starting temperature consistent. Benchmark model tests CPU, GPU and NPU. Compare prompt and decode separately with at least three runs per setting.
3. For sustained performance, replay the same long prompt and fixed local excerpts. Measure rear surface at the same spot before each run and after 5, 10 and 20 minutes if available. Compare a shorter response after cooling. Live web results can vary. Keep Android thermal controls intact.
4. The next useful measurements are CPU thread count during NPU offload, cold versus warm GPU kernel startup, NPU session count for larger models and any cost from blocking completion waits. A short benchmark cannot establish sustained performance.
