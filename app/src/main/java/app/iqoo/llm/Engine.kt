package app.iqoo.llm

import android.content.Context
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors

/** App-wide state plus the single worker thread that owns every native call. Nothing here logs. */
object Engine {
    lateinit var store: AppStore
        private set
    private var started = false
    private val worker = Executors.newSingleThreadExecutor()

    var settings by mutableStateOf(Settings())
    var status by mutableStateOf("No model loaded")
    var loading by mutableStateOf(false)
    var modelName by mutableStateOf<String?>(null)
    var activeBackend by mutableStateOf<Backend?>(null)
    var generating by mutableStateOf(false)
    var statsLine by mutableStateOf("")
    var devices by mutableStateOf<List<String>>(emptyList())
    var nativeError by mutableStateOf<String?>(null)
    var chatId by mutableStateOf(newId())
    val messages = mutableStateListOf<Msg>()

    val ready: Boolean get() = activeBackend != null && !loading

    private fun newId() = UUID.randomUUID().toString()

    fun init(context: Context) {
        if (started) return
        started = true
        store = AppStore(context.applicationContext)
        settings = store.loadSettings()
        val libDir = context.applicationInfo.nativeLibraryDir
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

    // ---- chat ----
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

    fun stop() { Llm.stop() }

    fun send(text: String) {
        if (generating || !ready || text.isBlank()) return
        messages.add(Msg("user", text.trim()))
        messages.add(Msg("assistant", ""))
        generating = true
        statsLine = ""
        val history = messages.dropLast(1).toList()
        val s = settings
        worker.execute {
            val answer = StringBuilder()
            try {
                applySampling(s)
                val prompt = buildPrompt(history, s)
                if (prompt == null) {
                    answer.append("This model does not include a usable chat template.")
                    return@execute
                }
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
                messages[messages.lastIndex] = Msg("assistant", answer.toString())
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

    /** Formats the chat with the model's template, dropping the oldest exchanges until it fits the context. */
    private fun buildPrompt(history: List<Msg>, s: Settings): String? {
        val reserve = if (s.maxTokens > 0) s.maxTokens else Llm.contextSize() / 4
        val budget = Llm.contextSize() - reserve
        var start = 0
        while (true) {
            val msgs = buildList {
                if (s.systemPrompt.isNotBlank()) add("system" to s.systemPrompt)
                history.drop(start).forEach { add(it.role to it.content) }
            }
            val p = Llm.applyTemplate(msgs, s.thinking) ?: return null
            if (Llm.countTokens(p) <= budget || history.size - start <= 1) return p
            start = minOf(start + 2, history.size - 1)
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
