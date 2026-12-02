package app.iqoo.llm

import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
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
    @Volatile private var cancelled = false

    var settings by mutableStateOf(Settings())
    var status by mutableStateOf("No model loaded")
    var phase by mutableStateOf("")                 // what the app is doing before the first token
    var loading by mutableStateOf(false)
    var modelName by mutableStateOf<String?>(null)
    var activeBackend by mutableStateOf<Backend?>(null)
    var generating by mutableStateOf(false)
    var statsLine by mutableStateOf("")
    var devices by mutableStateOf<List<String>>(emptyList())
    var nativeError by mutableStateOf<String?>(null)
    var chatId by mutableStateOf(newId())
    var totalRamGb by mutableStateOf(0.0)
    var docsStatus by mutableStateOf("")
    var docsVersion by mutableIntStateOf(0)
    var searchTest by mutableStateOf("")
    val messages = mutableStateListOf<Msg>()

    val ready: Boolean get() = activeBackend != null && !loading

    private fun newId() = UUID.randomUUID().toString()

    fun init(context: Context) {
        if (started) return
        started = true
        appCtx = context.applicationContext
        store = AppStore(appCtx)
        docs = DocStore(appCtx.filesDir)
        settings = store.loadSettings()
        val mi = ActivityManager.MemoryInfo()
        (appCtx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mi)
        totalRamGb = mi.totalMem / 1_073_741_824.0
        val libDir = appCtx.applicationInfo.nativeLibraryDir
        worker.execute {
            try {
                Llm.init(libDir)
                devices = Llm.devices()
            } catch (t: Throwable) {
                nativeError = "The native library failed to load: ${t.message}"
                return@execute
            }
            val last = File(settings.lastModel)
            if (settings.lastModel.isNotEmpty() && last.isFile) doLoad(last)
        }
    }

    fun set(transform: (Settings) -> Settings) { settings = transform(settings) }
    fun persistSettings() { store.saveSettings(settings) }

    // ---- model loading ----
    fun loadModel(file: File) {
        if (nativeError != null || loading || generating) return
        worker.execute { doLoad(file) }
    }

    private fun doLoad(file: File) {
        loading = true
        status = "Loading ${file.name}…"
        val s = settings
        val chain = when (s.backend) {
            Backend.NPU -> listOf(Backend.NPU, Backend.GPU, Backend.CPU)
            Backend.GPU -> listOf(Backend.GPU, Backend.CPU)
            Backend.CPU -> listOf(Backend.CPU)
        }
        var rc = -1
        var used: Backend? = null
        Llm.unload()
        activeBackend = null
        for (b in chain) {
            status = "Loading ${file.name} on ${b.name}…"
            rc = Llm.load(file.absolutePath, b, s.contextLength, s.threads, s.batch, s.flashAttn, s.q8Kv, s.mmap)
            if (rc == 0) { used = b; break }
        }
        if (used == null) {
            modelName = null
            status = when (rc) {
                -1 -> "Could not load this model. It may be corrupt, unsupported, or too large for memory."
                -2 -> "Could not create a context. Try a smaller context length in Settings."
                else -> "Could not load the model (code $rc)."
            }
        } else {
            modelName = file.name.removeSuffix(".gguf")
            activeBackend = used
            status = if (used == s.backend) "Ready" else "Ready (${s.backend.name} unavailable, using ${used.name})"
            applySampling(s)
            settings = settings.copy(lastModel = file.absolutePath)
            store.saveSettings(settings)
        }
        loading = false
    }

    fun unload() {
        if (generating || loading) return
        worker.execute { Llm.unload(); activeBackend = null; modelName = null; status = "No model loaded" }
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
            var ok = 0
            val problems = ArrayList<String>()
            for (u in uris) {
                var name = "document"
                appCtx.contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) c.getString(0)?.let { name = it }
                }
                docsStatus = "Reading $name…"
                try {
                    docs.add(name, Extract.fromUri(appCtx, u, name))
                    ok++
                } catch (e: Throwable) {
                    problems.add("$name: ${e.message ?: "could not be read"}")
                }
                docsVersion++
            }
            docsStatus = (if (ok > 0) "Added $ok document${if (ok == 1) "" else "s"}. " else "") + problems.joinToString(" ")
            docsVersion++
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

    fun send(text: String) {
        if (generating || !ready || text.isBlank()) return
        val question = text.trim()
        messages.add(Msg("user", question))
        messages.add(Msg("assistant", ""))
        generating = true
        cancelled = false
        statsLine = ""
        val history = messages.dropLast(1).toList()
        val s = settings
        worker.execute {
            val answer = StringBuilder()
            var extra = ""
            try {
                applySampling(s)
                val retrieval = if (s.webOn || s.docsOn) retrieve(question, history, s) else null
                if (cancelled) { answer.append("Stopped."); return@execute }
                phase = "Reading your message…"

                var maxChars = (Llm.contextSize() * 0.45 * 3.2).toInt().coerceAtLeast(1200)
                var prompt: String? = null
                var used: List<Source> = emptyList()
                for (attempt in 0..6) {
                    val (ctxText, usedNow) = if (retrieval != null && retrieval.ranked.isNotEmpty())
                        Rag.buildContext(retrieval.ranked, retrieval.sources, maxChars) else ("" to emptyList())
                    val lastText = if (ctxText.isBlank()) question else augment(question, ctxText)
                    val bp = buildPrompt(history, s, lastText)
                    prompt = bp.text
                    used = usedNow
                    if (bp.text == null || bp.fits || ctxText.isBlank() || maxChars <= 600) break
                    maxChars = maxChars * 3 / 4
                }
                if (retrieval != null) {
                    extra = buildString {
                        if (retrieval.notes.isNotBlank()) append(retrieval.notes)
                        if (used.isNotEmpty()) {
                            if (isNotEmpty()) append("\n")
                            append("Sources\n")
                            append(used.mapIndexed { i, src -> "[${i + 1}] ${src.label}" + if (src.url.isNotEmpty()) " — ${src.url}" else "" }.joinToString("\n"))
                        }
                    }
                }
                if (prompt == null) {
                    answer.append("This model does not include a usable chat template.")
                    return@execute
                }
                phase = "Thinking…"
                val stream = Utf8Stream { piece ->
                    answer.append(piece)
                    messages[messages.lastIndex] = Msg("assistant", answer.toString())
                }
                val rc = Llm.generate(prompt, s.maxTokens, stream)
                stream.flush()
                if (rc < 0) {
                    if (answer.isNotEmpty()) answer.append("\n\n")
                    answer.append(errorText(rc))
                } else {
                    val st = Llm.stats()
                    statsLine = "%.1f tok/s · prompt %.0f tok/s · %d tokens · %s".format(
                        st.generatedTps, st.promptTps, st.generatedTokens, activeBackend?.name ?: "")
                }
            } catch (t: Throwable) {
                answer.append("Something went wrong while generating.")
            } finally {
                phase = ""
                messages[messages.lastIndex] = Msg("assistant", answer.toString(), extra)
                store.saveChat(chatId, messages.toList())
                generating = false
            }
        }
    }

    private fun errorText(rc: Int) = when (rc) {
        -5 -> "The conversation no longer fits in the context window. Raise the context length in Settings or start a new chat."
        -6 -> "Stopped."
        -7 -> "The model failed while decoding. Try the CPU backend or a smaller batch size."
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
            phase = "Searching the web…"
            val prev = history.dropLast(1).lastOrNull { it.role == "user" }?.content
            val query = (if (question.split(' ').size < 5 && prev != null) "$prev $question" else question).take(200)
            val out = Search.search(query, s.searchProviders, s.webResults) { cancelled }
            if (out.hits.isEmpty()) {
                notes.add("Web search failed" + if (out.notes.isNotEmpty()) " (" + out.notes.joinToString("; ") + ")" else "")
            } else {
                notes.add("Web search via ${out.provider}" + if (out.notes.isNotEmpty()) " after: " + out.notes.joinToString("; ") else "")
                phase = "Reading pages…"
                val top = out.hits.take(s.webPages)
                val pages = fetchPages(top)
                top.forEachIndexed { i, hit ->
                    val idx = sources.size
                    sources.add(Source(hit.title.ifBlank { hit.url }, hit.url))
                    Rag.chunk(pages[i] ?: hit.snippet).forEach { passages.add(Passage(idx, it)) }
                }
                for (hit in out.hits.drop(s.webPages)) {
                    if (hit.snippet.isBlank()) continue
                    val idx = sources.size
                    sources.add(Source(hit.title.ifBlank { hit.url }, hit.url))
                    passages.add(Passage(idx, hit.snippet))
                }
            }
        }

        phase = "Finding the best passages…"
        var ranked = Rag.rank(passages, question, s.passages)
        if (ranked.isEmpty()) ranked = passages.take(s.passages)
        return Retrieval(ranked, sources, notes.joinToString("\n"))
    }

    private fun fetchPages(hits: List<Hit>): List<String?> {
        val res = arrayOfNulls<String>(hits.size)
        val threads = hits.mapIndexed { i, h ->
            thread { res[i] = try { Reader.read(appCtx, h.url) } catch (_: Throwable) { null } }
        }
        threads.forEach { it.join(20_000) }
        return res.toList()
    }

    private fun augment(question: String, context: String) =
        "Use the context below to answer the question. Cite sources like [1] when you use them. " +
            "If the context does not contain the answer, say so instead of guessing.\n\nContext:\n$context\n\nQuestion: $question"

    private class BuiltPrompt(val text: String?, val fits: Boolean)

    /** Formats the chat with the model's template, dropping the oldest exchanges until it fits the context. */
    private fun buildPrompt(history: List<Msg>, s: Settings, lastText: String): BuiltPrompt {
        val reserve = if (s.maxTokens > 0) s.maxTokens else Llm.contextSize() / 4
        val budget = Llm.contextSize() - reserve
        val turns = history.dropLast(1).map { it.role to it.content } + (history.last().role to lastText)
        var start = 0
        while (true) {
            val msgs = buildList {
                if (s.systemPrompt.isNotBlank()) add("system" to s.systemPrompt)
                addAll(turns.drop(start))
            }
            val p = Llm.applyTemplate(msgs, s.thinking) ?: return BuiltPrompt(null, false)
            val fits = Llm.countTokens(p) <= budget
            if (fits || turns.size - start <= 1) return BuiltPrompt(p, fits)
            start = minOf(start + 2, turns.size - 1)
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
