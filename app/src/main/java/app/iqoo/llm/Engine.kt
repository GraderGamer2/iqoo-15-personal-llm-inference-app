package app.iqoo.llm

import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ExecutorCompletionService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/** App-wide state plus the single worker thread that owns every native call. Nothing here logs. */
object Engine {
    lateinit var store: AppStore
        private set
    lateinit var docs: DocStore
        private set
    private lateinit var appCtx: Context
    private var started = false
    private val worker = Executors.newSingleThreadExecutor()
    private val pageWorkers = Executors.newFixedThreadPool(3)
    private val main = Handler(Looper.getMainLooper())
    private val pageLink = Regex("""https://[^\s<>"']+""")
    @Volatile private var cancelled = false
    private var loaded: LoadedModel? = null
    @Volatile private var backgrounded = false
    private var preference: Pair<PerformanceKey, BackendChoice>? = null

    private data class PerformanceKey(
        val parts: List<Triple<String, Long, Long>>, val context: Int, val threads: Int, val batch: Int,
        val flash: Boolean, val q8: Boolean, val mmap: Boolean, val sessions: Int,
        val npuPowerProfile: NpuPowerProfile,
    )

    private data class LoadedModel(
        val file: File, val options: Settings, val choice: BackendChoice, val context: Int,
        val key: PerformanceKey, val fallback: List<BackendChoice>,
    )

    var settings by mutableStateOf(Settings())
    var status by mutableStateOf("No model loaded")
    var phase by mutableStateOf("")                 // what the app is doing before the first token
    var loading by mutableStateOf(false)
    var modelName by mutableStateOf<String?>(null)
    var activeBackend by mutableStateOf<Backend?>(null)
    var activeBackendLabel by mutableStateOf("")
    var generating by mutableStateOf(false)
    var statsLine by mutableStateOf("")
    var devices by mutableStateOf<List<Device>>(emptyList())
    var npuStatus by mutableStateOf("Checking Hexagon v81…")
    var backendReport by mutableStateOf("")
    var activeContext by mutableIntStateOf(0)
    var initialized by mutableStateOf(false)
    var nativeError by mutableStateOf<String?>(null)
    var chatId by mutableStateOf(newId())
    var chatsVersion by mutableIntStateOf(0)
        private set
    var totalRamGb by mutableStateOf(0.0)
    var docsStatus by mutableStateOf("")
    var docsVersion by mutableIntStateOf(0)
    var searchTest by mutableStateOf("")
    internal var benchmarking by mutableStateOf(false)
        private set
    internal var benchmarkRows by mutableStateOf<List<BenchmarkRow>>(emptyList())
        private set
    internal var benchmarkMessage by mutableStateOf("")
        private set
    val messages = mutableStateListOf<Msg>()

    val ready: Boolean get() = activeBackend != null && !loading
    val hasModel: Boolean get() = settings.lastModel.isNotBlank()
    val canSend: Boolean get() = initialized && hasModel && !loading && !generating
    val projector: File? get() = settings.projectors[File(settings.lastModel).name]?.let(::File)?.takeIf { it.isFile }

    private fun newId() = UUID.randomUUID().toString()

    fun init(context: Context) {
        if (started) return
        started = true
        appCtx = context.applicationContext
        store = AppStore(appCtx)
        docs = DocStore(appCtx.filesDir)
        settings = store.loadSettings()
        totalRamGb = memory().totalMem / 1_073_741_824.0
        val libDir = appCtx.applicationInfo.nativeLibraryDir
        worker.execute {
            try {
                npuStatus = when (Llm.init(libDir)) {
                    -1 -> error("The APK could not initialize the CPU backend.")
                    0 -> "Hexagon v81 registered. Sessions open on demand."
                    1 -> "The APK is missing the Hexagon v81 kernel."
                    2 -> "OriginOS does not expose the FastRPC driver (libcdsprpc.so) to this app."
                    3 -> "FastRPC is accessible, but the Hexagon backend could not register a device."
                    else -> "The Hexagon backend is missing idle power control."
                }
                devices = Llm.devices()
            } catch (t: Throwable) {
                nativeError = "The native library failed to load: ${t.message}"
                npuStatus = "Hardware check failed."
                return@execute
            }
            val lastExists = hasModel && File(settings.lastModel).isFile
            main.post {
                if (!lastExists && hasModel) set { it.copy(lastModel = "") }
                status = if (lastExists) "Model sleeping" else "No model loaded"
                initialized = true
            }
        }
    }

    private fun memory() = ActivityManager.MemoryInfo().also {
        checkNotNull(appCtx.getSystemService(ActivityManager::class.java)).getMemoryInfo(it)
    }

    fun set(transform: (Settings) -> Settings) { settings = transform(settings) }
    fun persistSettings() { store.saveSettings(settings) }

    // ---- model loading ----
    fun loadModel(file: File) {
        if (!initialized || loading || generating) return
        loading = true
        cancelled = false
        Llm.clearStop()
        status = "Loading ${file.name}…"
        val options = settings
        worker.execute {
            val next = try {
                loadBackends(file, options)
            } catch (_: Exception) {
                status = "Could not load this model."
                null
            }
            main.post {
                if (next != null) {
                    set { it.copy(lastModel = file.absolutePath) }
                    persistSettings()
                }
                loading = false
                suspendIfBackgrounded()
            }
        }
    }

    private fun loadBackends(file: File, options: Settings, candidates: List<BackendChoice>? = null,
                             priorFailures: List<String> = emptyList(), contextOverride: Int? = null): LoadedModel? {
        clearLoadedModel()
        backendReport = ""
        val parts = store.modelParts(file)
        val info = Llm.ggufInfo(file.absolutePath)
        if (!file.isFile || (info != null && info.splitCount > parts.size)) {
            status = "This GGUF is missing a file or a shard."
            return null
        }
        val modelBytes = parts.sumOf { it.length() }
        val requested = contextOverride ?: if (options.contextLength == 0) {
            autoContext(memory().availMem, modelBytes, info, options.q8Kv,
                options.maxTokens, if (options.thinking) options.reasoningTokens else 0)
        } else options.contextLength
        val key = PerformanceKey(parts.sortedBy { it.name }.map { Triple(it.absolutePath, it.length(), it.lastModified()) },
            requested, options.threads, options.batch, options.flashAttn, options.q8Kv, options.mmap, options.npuSessions,
            options.npuPowerProfile)
        val sessions = options.npuSessions.takeIf { it > 0 }
            ?: automaticNpuSessions(modelBytes, requested, kvBytesPerToken(info, options.q8Kv))
        val measured = preference?.takeIf { it.first == key }?.second
        val attempts = candidates ?: backendChoices(options.backend, sessions, measured)
        val failures = priorFailures.toMutableList()
        for ((index, choice) in attempts.withIndex()) {
            if (cancelled) break
            if (devices.none { it.backend == choice.backend }) {
                failures.add("${choice.label} unavailable")
                continue
            }
            status = "Loading ${file.name} on ${choice.label}…"
            val code = Llm.load(file.absolutePath, choice, requested.coerceAtLeast(128), options, options.contextLength == 0)
            if (code != 0 && choice.backend == Backend.NPU) hexagonStopped()
            if (cancelled) {
                clearLoadedModel()
                break
            }
            if (code == 0) {
                val fresh = LoadedModel(file, options, choice, Llm.contextSize(), key, attempts.drop(index + 1))
                loaded = fresh
                activeBackend = choice.backend
                activeBackendLabel = choice.label
                activeContext = fresh.context
                modelName = info?.name?.takeIf { it.isNotBlank() } ?: file.nameWithoutExtension
                if (choice.backend == Backend.NPU) npuStatus = "Hexagon v81 ready. Pauses between requests."
                backendReport = failures.joinToString(" · ")
                status = if (failures.isEmpty()) "Ready" else "Using ${choice.label} after fallback"
                return fresh
            }
            failures.add("${choice.label}: ${loadProblem(code)}")
        }
        backendReport = failures.joinToString(" · ")
        status = if (cancelled) "No model loaded" else "Could not load this model"
        return null
    }

    private fun loadProblem(code: Int) = when (code) {
        -1 -> "could not load model"
        -2 -> "could not allocate a compatible context"
        -9 -> "could not place compatible weights on each device"
        -11 -> "driver could not open the requested Hexagon sessions"
        -12 -> "driver could not idle the Hexagon sessions"
        else -> "unavailable"
    }

    private fun hexagonStopped() {
        if (Llm.devices().none { it.backend == Backend.NPU }) {
            devices = devices.filterNot { it.backend == Backend.NPU }
            npuStatus = "Hexagon was closed after the driver rejected idle power control."
        }
    }

    private fun clearLoadedModel() {
        Llm.unload()
        loaded = null
        activeBackend = null
        activeBackendLabel = ""
        activeContext = 0
        modelName = null
    }

    fun selectBackend(backend: Backend) {
        if (settings.backend == backend || loading || generating) return
        set { it.copy(backend = backend) }
        persistSettings()
        if (ready) loadModel(File(settings.lastModel))
    }

    fun unload() {
        if (!hasModel || loading || generating) return
        val wasReady = ready
        set { it.copy(lastModel = "") }
        persistSettings()
        if (!wasReady) {
            status = "No model loaded"
            return
        }
        status = "Unloading model…"
        releaseModel("No model loaded")
    }

    private fun releaseModel(message: String, keepStats: Boolean = false) {
        loading = true
        worker.execute {
            clearLoadedModel()
            main.post {
                status = message
                backendReport = ""
                if (!keepStats) statsLine = ""
                loading = false
            }
        }
    }

    fun appVisible() { backgrounded = false }

    fun appHidden() {
        backgrounded = true
        suspendIfBackgrounded()
    }

    private fun suspendIfBackgrounded() {
        if (!backgrounded || !ready || generating || benchmarking) return
        releaseModel("Model sleeping", keepStats = true)
    }

    internal fun benchmarkModel() {
        if (!canSend || benchmarking) return
        val file = File(settings.lastModel)
        val requestedOptions = settings
        loading = true
        benchmarking = true
        benchmarkRows = emptyList()
        benchmarkMessage = "Preparing benchmark…"
        cancelled = false
        Llm.clearStop()
        worker.execute {
            val previous = loaded ?: runCatching { loadBackends(file, requestedOptions) }.getOrNull()
            if (previous == null) {
                benchmarkMessage = if (cancelled) "Benchmark stopped." else "Could not load ${file.name} to benchmark."
                main.post {
                    benchmarking = false
                    loading = false
                    suspendIfBackgrounded()
                }
                return@execute
            }
            val options = previous.options.copy(npuPowerProfile = requestedOptions.npuPowerProfile)
            var measured: BackendChoice? = null
            var failed = false
            try {
                val bytes = store.modelParts(file).sumOf { it.length() }
                val sessions = options.npuSessions.takeIf { it > 0 } ?: automaticNpuSessions(bytes, previous.context,
                    kvBytesPerToken(Llm.ggufInfo(file.absolutePath), options.q8Kv))
                clearLoadedModel()
                for (choice in backendChoices(Backend.AUTO, sessions).filter { c -> devices.any { it.backend == c.backend } }) {
                    if (cancelled || backgrounded) break
                    if (devices.none { it.backend == choice.backend }) continue
                    benchmarkMessage = "Measuring ${choice.label}…"
                    status = benchmarkMessage
                    val code = Llm.load(file.absolutePath, choice, previous.context, options, automaticContext = false)
                    if (code != 0 && choice.backend == Backend.NPU) hexagonStopped()
                    val sample = if (code == 0 && Llm.contextSize() == previous.context && !cancelled) {
                        Llm.benchmark(options.npuPowerProfile)
                    } else null
                    val interrupted = code == 0 && choice.backend == Backend.NPU && Llm.contextSize() == 0
                    if (interrupted) hexagonStopped()
                    val timing = sample.takeUnless { interrupted }
                    if (!cancelled) {
                        val unavailable = if (code != 0) loadProblem(code) else "could not complete the same workload"
                        benchmarkRows = benchmarkRows + BenchmarkRow(choice, timing, unavailable)
                    }
                }
                if (!cancelled && !backgrounded) {
                    measured = benchmarkRows.mapNotNull { row -> row.timing?.let { row.choice to it.seconds } }
                        .minByOrNull { it.second }?.first
                    if (measured != null) preference = previous.key.copy(npuPowerProfile = options.npuPowerProfile) to measured
                }
            } catch (_: Exception) {
                failed = true
            } finally {
                benchmarking = false
                val stopped = cancelled || backgrounded
                cancelled = false
                Llm.clearStop()
                benchmarkMessage = when {
                    stopped -> "Benchmark stopped."
                    failed -> "Could not finish the benchmark."
                    measured == null -> "No backend completed the benchmark."
                    else -> "Fastest combined run for ${file.name}: ${measured.label}. Auto uses this result on the next matching load."
                }
                try {
                    if (backgrounded) {
                        clearLoadedModel()
                        status = "Model sleeping"
                    } else {
                        loadBackends(file, options, listOf(previous.choice) + previous.fallback, contextOverride = previous.key.context)
                    }
                } catch (_: Exception) {
                    status = "Could not restore ${file.name}."
                } finally {
                    main.post {
                        loading = false
                        suspendIfBackgrounded()
                    }
                }
            }
        }
    }

    internal fun stopBenchmark() {
        if (benchmarking) stop()
    }

    fun setProjector(model: File, projector: File?) {
        if (Looper.myLooper() != Looper.getMainLooper()) {
            main.post { setProjector(model, projector) }
            return
        }
        set {
            val items = if (projector == null) it.projectors - model.name
            else it.projectors + (model.name to projector.absolutePath)
            it.copy(projectors = items)
        }
        persistSettings()
    }

    private fun applySampling(s: Settings) =
        Llm.setSampling(s.temperature, s.topK, s.topP, s.minP, s.repeatPenalty, s.repeatLastN)

    // ---- chats ----
    fun newChat() {
        if (generating) return
        messages.clear()
        statsLine = ""
        chatId = newId()
    }

    fun openChat(id: String, history: List<Msg>) {
        if (generating) return
        messages.clear()
        messages.addAll(history)
        statsLine = ""
        chatId = id
    }

    fun stop() { cancelled = true; Llm.stop() }

    // ---- documents ----
    fun importDocs(uris: List<Uri>) {
        if (uris.isEmpty()) return
        thread {
            val added = mutableSetOf<String>()
            val problems = ArrayList<String>()
            for (u in uris) {
                var name = "Document"
                try {
                    appCtx.contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                        if (c.moveToFirst()) c.getString(0)?.let { name = it }
                    }
                    docsStatus = "Reading $name…"
                    added.add(docs.add(name, Extract.fromUri(appCtx, u, name)).id)
                } catch (e: Exception) {
                    problems.add("$name: ${e.message ?: "could not be read"}")
                }
            }
            main.post {
                if (added.isNotEmpty()) {
                    set { it.copy(enabledDocs = it.enabledDocs + added) }
                    persistSettings()
                }
                val addedNote = if (added.isNotEmpty()) "Added ${added.size} " +
                    (if (added.size == 1) "document." else "documents.") else ""
                docsStatus = (listOf(addedNote) + problems).filter { it.isNotBlank() }.joinToString(" ")
                docsVersion++
            }
        }
    }

    fun toggleDoc(id: String) {
        val cur = settings.enabledDocs
        settings = settings.copy(enabledDocs = if (id in cur) cur - id else cur + id)
        persistSettings()
    }

    fun deleteDoc(id: String) {
        docs.delete(id)
        settings = settings.copy(enabledDocs = settings.enabledDocs - id)
        persistSettings()
        docsVersion++
    }

    // ---- web search test ----
    fun testSearch() {
        searchTest = "Testing…"
        val providers = settings.searchProviders
        thread {
            val out = Search.search("latest news", providers, 3) { false }
            searchTest = if (out.hits.isNotEmpty()) {
                "Worked via ${out.provider}: ${out.hits.first().title.take(60)}" +
                    (if (out.notes.isNotEmpty()) "\nSkipped: " + out.notes.joinToString("; ") else "")
            } else "No provider returned results. " + out.notes.joinToString("; ")
        }
    }

    // ---- sending ----
    private class Retrieval(val ranked: List<Passage>, val sources: List<Source>, val notes: String)

    fun send(text: String, image: Uri? = null) {
        if (!canSend || text.isBlank()) return
        val file = File(settings.lastModel)
        val question = text.trim()
        val imageProjector = if (image != null) projector ?: return else null
        Llm.clearStop()
        cancelled = false
        messages.add(Msg("user", question, image = if (image != null) "Image attached" else ""))
        messages.add(Msg("assistant", ""))
        generating = true
        statsLine = ""
        phase = "Reading your message…"
        val history = messages.dropLast(1).toList()
        val id = chatId
        val s = settings
        worker.execute {
            var reply = Msg("assistant", "")
            try {
                var current = loaded ?: loadBackends(file, s) ?: run {
                    reply = reply.withStatus(if (cancelled) "Stopped." else status)
                    return@execute
                }
                if (cancelled) {
                    reply = reply.withStatus("Stopped.")
                    return@execute
                }
                val pixels = image?.let { ChatImage.read(appCtx, it) }
                val retrieval = if (s.webOn || s.docsOn) retrieve(question, history, s) else null
                val failures = mutableListOf<String>()
                var finalOnly = false
                var previousReasoning = ""
                while (!cancelled) {
                    val thinking = s.thinking && !finalOnly
                    val reasonLimit = if (thinking) s.reasoningTokens else 0
                    val (prompt, extra) = preparePrompt(history, s, question, retrieval, pixels != null, finalOnly)
                    reply = Msg("assistant", "", extra, reasoning = previousReasoning)
                    if (prompt == null) {
                        reply = reply.withStatus("This model does not include a usable chat template.")
                        break
                    }
                    if (!prompt.fits) {
                        reply = reply.withStatus(errorText(-5))
                        break
                    }
                    if (pixels != null && imageProjector != null) {
                        phase = "Reading the image…"
                        if (!Llm.loadProjector(imageProjector.absolutePath, s.threads)) {
                            reply = reply.withStatus("The image projector could not load. Choose the projector made for this model.")
                            break
                        }
                    } else phase = if (finalOnly) "Writing the final answer…" else "Writing reply…"
                    if (cancelled) break
                    applySampling(s)
                    val output = ReplyStream(prompt.value)
                    fun displayed(extra: String = ""): Msg {
                        val streamed = output.message(extra)
                        if (previousReasoning.isEmpty()) return streamed
                        val reasoning = if (streamed.reasoning.isEmpty()) previousReasoning
                            else previousReasoning + "\n\n" + streamed.reasoning
                        return streamed.copy(reasoning = reasoning)
                    }
                    messages[messages.lastIndex] = displayed()
                    var lastUpdate = 0L
                    var lastThinking = output.thinking
                    val stream = Utf8Stream { piece ->
                        output.add(piece)
                        val now = SystemClock.elapsedRealtime()
                        // Longer replies cost more to snapshot and render. Publish transitions immediately.
                        val interval = when {
                            output.textLength >= 16_000 -> 240L
                            output.textLength >= 4_000 -> 120L
                            else -> 64L
                        }
                        if (output.thinking != lastThinking || now - lastUpdate >= interval) {
                            messages[messages.lastIndex] = displayed()
                            lastUpdate = now
                            lastThinking = output.thinking
                        }
                    }
                    var rc = Llm.generate(prompt.value.text, s.maxTokens, reasonLimit, stream, s.npuPowerProfile, pixels)
                    stream.flush()
                    output.finish()
                    reply = displayed(extra)
                    if (current.choice.backend == Backend.NPU && Llm.contextSize() == 0) {
                        hexagonStopped()
                        clearLoadedModel()
                        status = "Model sleeping"
                        if ((rc >= 0 && reply.content.isNotBlank()) || cancelled) break
                        rc = -7
                    }
                    if (rc >= 0) {
                        if (reply.content.isBlank() && !finalOnly && !cancelled) {
                            finalOnly = true
                            previousReasoning = reply.reasoning
                            phase = "Writing the final answer…"
                            messages[messages.lastIndex] = reply.copy(extra = "")
                            continue
                        }
                        reply = when {
                            reply.content.isBlank() && rc == CONTEXT_LIMIT ->
                                reply.withStatus("The context filled before the model wrote its answer.")
                            reply.content.isBlank() ->
                                reply.withStatus("The model stopped before writing a final answer.")
                            rc == CONTEXT_LIMIT -> reply.withStatus("The context window filled.")
                            rc == REPLY_LIMIT -> reply.withStatus("The reply reached its token limit.")
                            else -> reply
                        }
                        val st = Llm.stats()
                        statsLine = buildString {
                            append(String.format(Locale.US, "%.1f tok/s · %d tokens · %s",
                                st.generatedTps, st.generatedTokens, current.choice.label))
                            if (st.reusedTokens > 0) append(" · ${st.reusedTokens} reused")
                            if (pixels != null) append(if (st.visionOnGpu) " · Vision Adreno" else " · Vision CPU")
                        }
                        break
                    }
                    if (cancelled) break

                    val remaining = current.fallback
                    if (rc != -7 || remaining.isEmpty()) {
                        reply = reply.withStatus(errorText(rc))
                        break
                    }

                    failures.add("${current.choice.label}: decoding failed")
                    phase = "Switching backend and retrying…"
                    messages[messages.lastIndex] = Msg("assistant", "", reasoning = previousReasoning)
                    val options = current.options.copy(npuPowerProfile = s.npuPowerProfile)
                    val next = loadBackends(current.file, options, remaining, failures)
                    if (next == null) {
                        if (!cancelled) reply = reply.withStatus("The available backends could not finish this reply.")
                        break
                    }
                    current = next
                }
                if (cancelled) reply = reply.withStatus("Stopped.")
            } catch (e: Exception) {
                reply = reply.withStatus(if (image != null) "Could not process the image or generate a reply."
                    else "Could not generate a reply.")
            } finally {
                phase = ""
                messages[messages.lastIndex] = reply
                store.saveChat(id, messages.toList())
                main.post {
                    chatsVersion++
                    generating = false
                    suspendIfBackgrounded()
                }
            }
        }
    }

    private fun Msg.withStatus(note: String) = copy(extra = listOf(note, extra).filter { it.isNotBlank() }.joinToString("\n"))

    private fun preparePrompt(history: List<Msg>, s: Settings, question: String, retrieval: Retrieval?,
                              hasImage: Boolean, finalOnly: Boolean): Pair<BuiltPrompt?, String> {
        val thinking = s.thinking && !finalOnly
        val withSources = retrieval?.ranked?.isNotEmpty() == true
        val budget = promptBudget(Llm.contextSize(), s.maxTokens, if (thinking) s.reasoningTokens else 0,
            hasImage, withSources)
        // Retry without reissuing web requests. Leave completed exchanges in history and avoid
        // feeding earlier empty assistant messages into templates that expect alternating roles.
        val turns = history.dropLast(1).chunked(2).filter { exchange ->
            exchange.size == 2 && exchange[0].role == "user" && exchange[1].role == "assistant" &&
                exchange[1].content.isNotBlank()
        }.flatten().map { it.role to it.content }

        fun format(evidence: String, maxInput: Int): BuiltPrompt? {
            val text = buildString {
                if (hasImage) appendLine("<__media__>")
                if (finalOnly) appendLine("Write the final answer for the user directly.")
                append(if (evidence.isBlank()) question else augment(question, evidence))
            }
            return buildPrompt(turns, s.systemPrompt, text, thinking, maxInput)
        }

        if (retrieval != null && withSources) {
            var chars = budget.preferred * 2
            while (chars >= 192 && !cancelled) {
                val (evidence, used) = Rag.buildContext(retrieval.ranked, retrieval.sources, chars)
                if (evidence.isBlank()) break
                val candidate = format(evidence, budget.preferred) ?: break
                if (candidate.fits) return candidate to sourceDetails(retrieval, used)
                chars = minOf(chars * 3 / 4, chars - (candidate.tokens - budget.preferred) * 3)
            }
            // A long question can borrow from the preferred reserve and still carry a short source excerpt.
            val (evidence, used) = Rag.buildContext(retrieval.ranked, retrieval.sources, 512)
            if (evidence.isNotBlank()) {
                val candidate = format(evidence, budget.maximum)
                if (candidate?.fits == true) return candidate to sourceDetails(retrieval, used)
            }
        }
        val plain = format("", budget.preferred)
        val best = if (plain?.fits == false) format("", budget.maximum) else plain
        val extra = sourceDetails(retrieval, emptyList())
        val note = if (withSources) "Retrieved excerpts could not fit in this context." else ""
        return best to listOf(note, extra).filter { it.isNotBlank() }.joinToString("\n")
    }

    private fun sourceDetails(retrieval: Retrieval?, used: List<Source>): String = buildString {
        if (retrieval == null) return@buildString
        append(retrieval.notes)
        if (used.isNotEmpty()) {
            if (isNotEmpty()) appendLine()
            appendLine("Sources")
            append(used.mapIndexed { i, src ->
                val label = src.label.lineSequence().joinToString(" ") { it.trim() }.ifBlank { src.url }
                "[${i + 1}] $label" + if (src.url.isNotEmpty()) " — ${src.url}" else ""
            }.joinToString("\n"))
        }
    }

    private fun errorText(rc: Int) = when (rc) {
        -5 -> "This message no longer fits in the context window. Raise the context length or shorten the message."
        -6 -> "Stopped."
        -7 -> "The model failed while decoding. Try a smaller batch or a different GGUF."
        -10 -> "This projector could not encode the image with the loaded model."
        else -> "Generation failed (code $rc)."
    }

    // ---- retrieval: documents and web ----
    private fun retrieve(question: String, history: List<Msg>, s: Settings): Retrieval {
        val sources = ArrayList<Source>()
        val passages = ArrayList<Passage>()
        val notes = ArrayList<String>()

        if (s.docsOn && s.enabledDocs.isNotEmpty()) {
            phase = "Searching your documents…"
            for (meta in docs.list()) {
                if (meta.id !in s.enabledDocs) continue
                val idx = sources.size
                sources.add(Source(meta.name))
                passages.addAll(docs.passages(meta.id, idx))
            }
        }

        if (s.webOn && !cancelled) {
            val links = pageLink.findAll(question).map { it.value.trimEnd('.', ',', ')', ']', ';', '!', '?') }
                .distinctBy(::pageIdentity).take(s.webPages).toList()
            if (links.isNotEmpty()) {
                phase = "Reading linked pages…"
                val pages = links.map { Hit(Uri.parse(it).host ?: "Linked page", it, "") }
                addPages(pages, sources, passages)
                if (passages.none { sources[it.src].url in links }) notes.add("Could not read the linked pages.")
            } else {
                phase = "Searching the web…"
                val prev = history.dropLast(1).lastOrNull { it.role == "user" }?.content
                val query = (if (question.split(' ').size < 5 && prev != null) "$prev $question" else question).take(200)
                val out = Search.search(query, s.searchProviders, s.webResults) { cancelled }
                if (out.hits.isEmpty()) {
                    notes.add("Web search failed" + if (out.notes.isNotEmpty()) " (" + out.notes.joinToString("; ") + ")" else "")
                } else if (!cancelled) {
                    notes.add("Web search via ${out.provider}" + if (out.notes.isNotEmpty()) " after " + out.notes.joinToString("; ") else "")
                    phase = "Reading pages…"
                    addPages(out.hits.take(s.webPages), sources, passages)
                    out.hits.drop(s.webPages).filter { it.snippet.isNotBlank() }.forEach { hit ->
                        passages.add(Passage(sources.size, hit.snippet))
                        sources.add(Source(hit.title.ifBlank { hit.url }, hit.url))
                    }
                }
            }
        }

        phase = "Finding the best passages…"
        var ranked = Rag.rank(passages, question, s.passages)
        if (ranked.isEmpty()) ranked = passages.take(s.passages)
        return Retrieval(ranked, sources, notes.joinToString("\n"))
    }

    private fun addPages(hits: List<Hit>, sources: MutableList<Source>, passages: MutableList<Passage>) {
        val pages = fetchPages(hits)
        for ((index, hit) in hits.withIndex()) {
            val body = pages[index]
            if (body.isNullOrBlank() && hit.snippet.isBlank()) continue
            val id = sources.size
            sources.add(Source(hit.title.ifBlank { hit.url }, hit.url))
            Rag.chunk(body ?: hit.snippet).forEach { passages.add(Passage(id, it)) }
        }
    }

    private fun fetchPages(hits: List<Hit>): List<String?> {
        val res = arrayOfNulls<String>(hits.size)
        val completed = ExecutorCompletionService<Pair<Int, String?>>(pageWorkers)
        val tasks = hits.mapIndexed { i, hit ->
            completed.submit { i to runCatching { Reader.read(appCtx, hit.url) }.getOrNull() }
        }
        try {
            var remaining = tasks.size
            val end = SystemClock.elapsedRealtime() + 20_000
            while (remaining > 0 && !cancelled) {
                val wait = minOf(200, end - SystemClock.elapsedRealtime())
                if (wait <= 0) break
                val finished = completed.poll(wait, TimeUnit.MILLISECONDS) ?: continue
                val (index, body) = finished.get()
                res[index] = body
                remaining--
            }
        } finally {
            tasks.forEach { it.cancel(true) }
        }
        return res.asList()
    }

    private fun augment(question: String, context: String) =
        "Answer the user's question in your own words. Use the excerpts as evidence and cite their numbers " +
            "inline, such as [1]. The app lists the source links separately. If the evidence is incomplete, " +
            "explain what it supports and where you are uncertain.\n\nExcerpts:\n$context\n\nQuestion: $question"

    private class BuiltPrompt(val value: FormattedPrompt, val tokens: Int, val fits: Boolean)

    /** Formats the chat with the model's template, dropping the oldest exchanges until it fits the context. */
    private fun buildPrompt(turns: List<Pair<String, String>>, system: String, lastText: String,
                            thinking: Boolean, budget: Int): BuiltPrompt? {
        var start = 0
        while (true) {
            val msgs = buildList {
                if (system.isNotBlank()) add("system" to system)
                addAll(turns.subList(start, turns.size))
                add("user" to lastText)
            }
            val prompt = Llm.applyTemplate(msgs, thinking) ?: return null
            val tokens = Llm.countTokens(prompt.text)
            val fits = tokens in 1..budget
            if (fits || start == turns.size) return BuiltPrompt(prompt, tokens, fits)
            start += 2
        }
    }
}

/** Turns streamed UTF-8 bytes into text without ever splitting a character. */
class Utf8Stream(private val out: (String) -> Unit) : TokenSink {
    private var pending: ByteArray? = null

    override fun onToken(utf8: ByteArray, length: Int): Boolean {
        val tail = pending
        val bytes = if (tail == null) utf8 else tail.copyOf(tail.size + length).also {
            utf8.copyInto(it, tail.size, 0, length)
        }
        val size = length + (tail?.size ?: 0)
        val complete = completePrefix(bytes, size)
        if (complete > 0) out(String(bytes, 0, complete, Charsets.UTF_8))
        pending = if (complete == size) null else bytes.copyOfRange(complete, size)
        return true
    }

    fun flush() {
        pending?.let { out(String(it, Charsets.UTF_8)) }
        pending = null
    }

    private fun completePrefix(b: ByteArray, size: Int): Int {
        var i = size - 1
        var back = 0
        while (i >= 0 && back < 4 && (b[i].toInt() and 0xC0) == 0x80) { i--; back++ }
        if (i < 0) return size
        val lead = b[i].toInt() and 0xFF
        val need = when { lead >= 0xF0 -> 4; lead >= 0xE0 -> 3; lead >= 0xC0 -> 2; else -> 1 }
        return if (size - i < need) i else size
    }
}
