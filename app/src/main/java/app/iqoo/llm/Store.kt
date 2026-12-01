package app.iqoo.llm

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class Msg(val role: String, val content: String)
data class ChatMeta(val id: String, val title: String, val updated: Long)

data class Settings(
    val backend: Backend = Backend.CPU,
    val threads: Int = 6,
    val contextLength: Int = 4096,
    val batch: Int = 512,
    val flashAttn: Boolean = true,
    val q8Kv: Boolean = false,
    val mmap: Boolean = true,
    val temperature: Float = 0.7f,
    val topK: Int = 40,
    val topP: Float = 0.95f,
    val minP: Float = 0.05f,
    val repeatPenalty: Float = 1.1f,
    val repeatLastN: Int = 64,
    val maxTokens: Int = 1024,
    val systemPrompt: String = "You are a helpful assistant.",
    val thinking: Boolean = false,
    val lastModel: String = "",
)

/** Everything the app stores lives under filesDir: models/, chats/ and settings.json. */
class AppStore(private val ctx: Context) {
    private val root: File = ctx.filesDir
    val modelsDir = File(root, "models").apply { mkdirs() }
    private val chatsDir = File(root, "chats").apply { mkdirs() }
    private val settingsFile = File(root, "settings.json")

    // ---- settings ----
    fun loadSettings(): Settings {
        val d = Settings()
        return try {
            val j = JSONObject(settingsFile.readText())
            Settings(
                backend = Backend.entries.firstOrNull { it.name == j.optString("backend") } ?: d.backend,
                threads = j.optInt("threads", d.threads),
                contextLength = j.optInt("contextLength", d.contextLength),
                batch = j.optInt("batch", d.batch),
                flashAttn = j.optBoolean("flashAttn", d.flashAttn),
                q8Kv = j.optBoolean("q8Kv", d.q8Kv),
                mmap = j.optBoolean("mmap", d.mmap),
                temperature = j.optDouble("temperature", d.temperature.toDouble()).toFloat(),
                topK = j.optInt("topK", d.topK),
                topP = j.optDouble("topP", d.topP.toDouble()).toFloat(),
                minP = j.optDouble("minP", d.minP.toDouble()).toFloat(),
                repeatPenalty = j.optDouble("repeatPenalty", d.repeatPenalty.toDouble()).toFloat(),
                repeatLastN = j.optInt("repeatLastN", d.repeatLastN),
                maxTokens = j.optInt("maxTokens", d.maxTokens),
                systemPrompt = j.optString("systemPrompt", d.systemPrompt),
                thinking = j.optBoolean("thinking", d.thinking),
                lastModel = j.optString("lastModel", d.lastModel),
            )
        } catch (_: Exception) { d }
    }

    fun saveSettings(s: Settings) {
        val j = JSONObject()
            .put("backend", s.backend.name).put("threads", s.threads).put("contextLength", s.contextLength)
            .put("batch", s.batch).put("flashAttn", s.flashAttn).put("q8Kv", s.q8Kv).put("mmap", s.mmap)
            .put("temperature", s.temperature.toDouble()).put("topK", s.topK).put("topP", s.topP.toDouble())
            .put("minP", s.minP.toDouble()).put("repeatPenalty", s.repeatPenalty.toDouble())
            .put("repeatLastN", s.repeatLastN).put("maxTokens", s.maxTokens)
            .put("systemPrompt", s.systemPrompt).put("thinking", s.thinking).put("lastModel", s.lastModel)
        try { settingsFile.writeText(j.toString()) } catch (_: Exception) {}
    }

    // ---- models ----
    fun listModels(): List<File> =
        modelsDir.listFiles { f -> f.isFile && f.name.endsWith(".gguf", ignoreCase = true) }
            ?.sortedBy { it.name.lowercase() } ?: emptyList()

    /** Copies a picked GGUF into the app's models folder. Throws if it is not a GGUF file. */
    fun importModel(uri: Uri, onProgress: (Long) -> Unit): File {
        var name = "model.gguf"
        ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0)?.let { name = it }
        }
        name = name.replace(Regex("[^A-Za-z0-9._-]"), "_")
        if (!name.endsWith(".gguf", ignoreCase = true)) name += ".gguf"
        val dest = File(modelsDir, name)
        val tmp = File(modelsDir, "$name.part")
        try {
            val input = ctx.contentResolver.openInputStream(uri) ?: error("Cannot open the selected file.")
            input.use { i ->
                tmp.outputStream().use { o ->
                    val buf = ByteArray(1 shl 20)
                    var total = 0L
                    while (true) {
                        val n = i.read(buf)
                        if (n < 0) break
                        if (total == 0L && (n < 4 || String(buf, 0, 4, Charsets.ISO_8859_1) != "GGUF"))
                            error("That file is not a GGUF model.")
                        o.write(buf, 0, n)
                        total += n
                        onProgress(total)
                    }
                }
            }
            dest.delete()
            if (!tmp.renameTo(dest)) error("Could not save the model.")
        } finally {
            tmp.delete()
        }
        return dest
    }

    // ---- chats ----
    fun listChats(): List<ChatMeta> =
        (chatsDir.listFiles { f -> f.name.endsWith(".json") } ?: emptyArray()).mapNotNull {
            try {
                val j = JSONObject(it.readText())
                ChatMeta(j.getString("id"), j.optString("title", "Chat"), j.optLong("updated", it.lastModified()))
            } catch (_: Exception) { null }
        }.sortedByDescending { it.updated }

    fun loadChat(id: String): List<Msg> = try {
        val a = JSONObject(File(chatsDir, "$id.json").readText()).getJSONArray("messages")
        List(a.length()) { Msg(a.getJSONObject(it).getString("r"), a.getJSONObject(it).getString("c")) }
    } catch (_: Exception) { emptyList() }

    fun saveChat(id: String, messages: List<Msg>) {
        if (messages.isEmpty()) return
        val title = messages.firstOrNull { it.role == "user" }?.content?.trim()?.lineSequence()?.firstOrNull()?.take(48) ?: "Chat"
        val arr = JSONArray()
        messages.forEach { arr.put(JSONObject().put("r", it.role).put("c", it.content)) }
        val j = JSONObject().put("id", id).put("title", title).put("updated", System.currentTimeMillis()).put("messages", arr)
        try { File(chatsDir, "$id.json").writeText(j.toString()) } catch (_: Exception) {}
    }

    fun deleteChat(id: String) { File(chatsDir, "$id.json").delete() }
    fun deleteModel(f: File) { f.delete() }
}
