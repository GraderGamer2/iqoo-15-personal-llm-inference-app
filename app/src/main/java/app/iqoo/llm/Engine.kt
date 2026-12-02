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
import java.util.concurrent.Executors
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
    private val main = Handler(Looper.getMainLooper())
    private val pageLink = Regex("""https://[^\s<>"']+""")
    @Volatile private var cancelled = false
    private var loaded: LoadedModel? = null

    private data class LoadedModel(val file: File, val options: Settings, val backend: Backend, val context: Int)

    var settings by mutableStateOf(Settings())
    var status by mutableStateOf("No model loaded")
    var phase by mutableStateOf("")                 // what the app is doing before the first token
    var loading by mutableStateOf(false)
    var modelName by mutableStateOf<String?>(null)
    var activeBackend by mutableStateOf<Backend?>(null)
    var generating by mutableStateOf(false)
    var statsLine by mutableStateOf("")
    var devices by mutableStateOf<List<Device>>(emptyList())
    var npuStatus by mutableStateOf("Checking Hexagon v81…")
    var backendReport by mutableStateOf("")
    var activeContext by mutableIntStateOf(0)
    var initialized by mutableStateOf(false)
    var nativeError by mutableStateOf<String?>(null)
    var chatId by mutableStateOf(newId())
    var totalRamGb by mutableStateOf(0.0)
    var docsStatus by mutableStateOf("")
    var docsVersion by mutableIntStateOf(0)
    var searchTest by mutableStateOf("")
    val messages = mutableStateListOf<Msg>()

    val ready: Boolean get() = activeBackend != null && !loading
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
                    0 -> "Hexagon v81 session opened."
                    1 -> "The APK is missing the Hexagon v81 kernel."
                    2 -> "OriginOS does not expose the FastRPC driver (libcdsprpc.so) to this app."
                    3 -> "FastRPC is accessible, but the Hexagon backend could not register a device."
                    else -> "FastRPC is accessible, but the Hexagon v81 session could not open."
                }
                devices = Llm.devices()
            } catch (t: Throwable) {
                nativeError = "The native library failed to load: ${t.message}"
                npuStatus = "Hardware check failed."
                return@execute
            }
            main.post {
                initialized = true
                val last = File(settings.lastModel)
                if (last.isFile) loadModel(last)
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
        status = "Loading ${file.name}…"
        val options = settings
        worker.execute {
            val next = try {
                loadBackends(file, options, options.backend.candidates())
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
            }
        }
    }

    private fun loadBackends(file: File, options: Settings, candidates: List<Backend>,
                             priorFailures: List<String> = emptyList()): LoadedModel? {
        clearLoadedModel()
        backendReport = ""
        val parts = store.modelParts(file)
        val info = Llm.ggufInfo(file.absolutePath)
        if (!file.isFile || (info != null && info.splitCount > parts.size)) {
            status = "This GGUF is missing a file or a shard."
            return null
        }
        val requested = if (options.contextLength == 0) {
            autoContext(memory().availMem, parts.sumOf { it.length() }, info, options.q8Kv,
                options.maxTokens, if (options.thinking) options.reasoningTokens else 0)
        } else options.contextLength
        val failures = priorFailures.toMutableList()
        for (backend in candidates) {
            if (cancelled) break
            if (devices.none { it.backend == backend }) {
                failures.add("${backend.label} unavailable")
                continue
            }
            status = "Loading ${file.name} on ${backend.label}…"
            var ctx = requested.coerceAtLeast(128)
            var code: Int
            do {
                code = Llm.load(file.absolutePath, backend, ctx, options.threads, minOf(options.batch, ctx),
                    options.flashAttn, options.q8Kv, options.mmap)
                if (code == 0) {
                    val fresh = LoadedModel(file, options, backend, Llm.contextSize())
                    loaded = fresh
                    activeBackend = backend
                    activeContext = fresh.context
                    modelName = info?.name?.takeIf { it.isNotBlank() } ?: file.nameWithoutExtension
                    backendReport = failures.joinToString(" · ")
                    status = if (failures.isEmpty()) "Ready" else "Using ${backend.label} after fallback"
                    return fresh
                }
                if (code != -2 || options.contextLength != 0 || ctx <= 2048 || cancelled) break
                ctx = maxOf(2048, ctx / 2)
            } while (true)
            failures.add("${backend.label}: " + when (code) {
                -1 -> "could not load model"
                -2 -> "could not allocate context"
                -9 -> "no compatible model weights offloaded"
                else -> "unavailable"
            })
        }
        backendReport = failures.joinToString(" · ")
        status = if (cancelled) "No model loaded" else "Could not load this model"
        return null
    }

    private fun clearLoadedModel() {
        Llm.unload()
        loaded = null
        activeBackend = null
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
        if (!ready || generating) return
        loading = true
        status = "Unloading model…"
        set { it.copy(lastModel = "") }
        persistSettings()
        worker.execute {
            clearLoadedModel()
            main.post {
                status = "No model loaded"
                backendReport = ""
                statsLine = ""
                loading = false
            }
        }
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

    fun openChat(id: String) {
        if (generating) return
        messages.clear()
        messages.addAll(store.loadChat(id))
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
        if (generating || !ready || text.isBlank()) return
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
                val pixels = image?.let { ChatImage.read(appCtx, it) }
                val retrieval = if (s.webOn || s.docsOn) retrieve(question, history, s) else null
                var current = checkNotNull(loaded)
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
                    val rc = Llm.generate(prompt.value.text, s.maxTokens, reasonLimit, stream, pixels)
                    stream.flush()
                    output.finish()
                    reply = displayed(extra)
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
                        statsLine = String.format(Locale.US, "%.1f tok/s · %d tokens · %s",
                            st.generatedTps, st.generatedTokens, current.backend.label)
                        break
                    }
                    if (cancelled) break

                    val remaining = current.options.backend.candidates().dropWhile { it != current.backend }.drop(1)
                    if (rc != -7 || remaining.isEmpty()) {
                        reply = reply.withStatus(errorText(rc))
                        break
                    }

                    failures.add("${current.backend.label}: decoding failed")
                    phase = "Switching backend and retrying…"
                    messages[messages.lastIndex] = Msg("assistant", "", reasoning = previousReasoning)
                    val next = loadBackends(current.file, current.options, remaining, failures)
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
                generating = false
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
                "[${i + 1}] ${src.label}" + if (src.url.isNotEmpty()) " — ${src.url}" else ""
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
                docs.chunks(meta.id).forEach { passages.add(Passage(idx, it)) }
            }
        }

        if (s.webOn && !cancelled) {
            val links = pageLink.findAll(question).map { it.value.trimEnd('.', ',', ')', ']', ';', '!', '?') }
                .distinct().take(s.webPages).toList()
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
        val threads = hits.mapIndexed { i, h ->
            thread { res[i] = try { Reader.read(appCtx, h.url) } catch (_: Throwable) { null } }
        }
        val end = SystemClock.elapsedRealtime() + 20_000
        threads.forEach { t ->
            while (t.isAlive && !cancelled && SystemClock.elapsedRealtime() < end) t.join(250)
        }
        return res.toList()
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
    private var pending = ByteArray(0)

    override fun onToken(utf8: ByteArray): Boolean {
        pending += utf8
        val n = completePrefix(pending)
        if (n > 0) {
            out(String(pending, 0, n, Charsets.UTF_8))
            pending = pending.copyOfRange(n, pending.size)
        }
        return true
    }

    fun flush() {
        if (pending.isNotEmpty()) out(String(pending, Charsets.UTF_8))
        pending = ByteArray(0)
    }

    private fun completePrefix(b: ByteArray): Int {
        var i = b.size - 1
        var back = 0
        while (i >= 0 && back < 4 && (b[i].toInt() and 0xC0) == 0x80) { i--; back++ }
        if (i < 0) return b.size
        val lead = b[i].toInt() and 0xFF
        val need = when { lead >= 0xF0 -> 4; lead >= 0xE0 -> 3; lead >= 0xC0 -> 2; else -> 1 }
        return if (b.size - i < need) i else b.size
    }
}
