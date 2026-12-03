package app.iqoo.llm

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.util.AtomicFile
import android.util.JsonReader
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** [extra] is display-only (sources, search notes) and is never fed back to the model. */
data class Msg(val role: String, val content: String, val extra: String = "", val reasoning: String = "",
               val thinking: Boolean = false, val image: String = "")
data class ChatMeta(val id: String, val title: String, val updated: Long)

data class Settings(
    val backend: Backend = Backend.AUTO,
    val npuSessions: Int = 0,
    val npuPowerProfile: NpuPowerProfile = NpuPowerProfile.SUSTAINED_HIGH,
    val threads: Int = 6,
    val contextLength: Int = 0,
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
    val maxTokens: Int = DEFAULT_REPLY_TOKENS,
    val reasoningTokens: Int = DEFAULT_REASONING_TOKENS,
    val systemPrompt: String = "You are a helpful assistant.",
    val thinking: Boolean = false,
    val autoScroll: Boolean = true,
    val lastModel: String = "",
    val webOn: Boolean = false,
    val docsOn: Boolean = false,
    val searchProviders: List<SearchProvider> = Search.defaults(),
    val webResults: Int = 6,
    val webPages: Int = 3,
    val passages: Int = 5,
    val enabledDocs: Set<String> = emptySet(),
    val projectors: Map<String, String> = emptyMap(),
)

/** Everything the app stores lives under filesDir: models/, chats/ and settings.json. */
class AppStore(private val ctx: Context) {
    private val root: File = ctx.filesDir
    val modelsDir = File(root, "models").apply { mkdirs() }
    private val chatsDir = File(root, "chats").apply { mkdirs() }
    private val settingsFile = AtomicFile(File(root, "settings.json"))

    // ---- settings ----
    fun loadSettings(): Settings {
        val d = Settings()
        return try {
            val j = JSONObject(settingsFile.readFully().toString(Charsets.UTF_8))
            Settings(
                backend = Backend.entries.firstOrNull { it.name == j.optString("backend") } ?: d.backend,
                npuSessions = j.optInt("npuSessions", d.npuSessions).coerceIn(0, 3),
                npuPowerProfile = NpuPowerProfile.entries.firstOrNull { it.name == j.optString("npuPowerProfile") }
                    ?: d.npuPowerProfile,
                threads = j.optInt("threads", d.threads),
                contextLength = j.optInt("contextLength", d.contextLength).coerceIn(0, MAX_CONTEXT_TOKENS),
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
                maxTokens = j.optInt("maxTokens", d.maxTokens).coerceIn(replyChoices.first(), replyChoices.last()),
                reasoningTokens = j.optInt("reasoningTokens", d.reasoningTokens)
                    .coerceIn(reasoningChoices.first(), reasoningChoices.last()),
                systemPrompt = j.optString("systemPrompt", d.systemPrompt),
                thinking = j.optBoolean("thinking", d.thinking),
                autoScroll = j.optBoolean("autoScroll", d.autoScroll),
                lastModel = j.optString("lastModel", d.lastModel),
                webOn = j.optBoolean("webOn", d.webOn),
                docsOn = j.optBoolean("docsOn", d.docsOn),
                searchProviders = j.optJSONArray("searchProviders")?.let { a ->
                    List(a.length()) { i ->
                        val o = a.getJSONObject(i)
                        SearchProvider(
                            SearchKind.entries.firstOrNull { it.name == o.optString("kind") } ?: SearchKind.DDG,
                            o.optString("key"), o.optBoolean("enabled", true), o.optString("url"), o.optString("header"))
                    }
                } ?: d.searchProviders,
                webResults = j.optInt("webResults", d.webResults),
                webPages = j.optInt("webPages", d.webPages),
                passages = j.optInt("passages", d.passages),
                enabledDocs = j.optJSONArray("enabledDocs")?.let { a -> List(a.length()) { a.getString(it) }.toSet() } ?: d.enabledDocs,
                projectors = j.optJSONObject("projectors")?.let { map ->
                    map.keys().asSequence().associateWith { map.getString(it) }
                } ?: d.projectors,
            )
        } catch (_: Exception) { d }
    }

    @Synchronized
    fun saveSettings(s: Settings) {
        val j = JSONObject()
            .put("backend", s.backend.name).put("npuSessions", s.npuSessions)
            .put("npuPowerProfile", s.npuPowerProfile.name)
            .put("threads", s.threads).put("contextLength", s.contextLength)
            .put("batch", s.batch).put("flashAttn", s.flashAttn).put("q8Kv", s.q8Kv).put("mmap", s.mmap)
            .put("temperature", s.temperature.toDouble()).put("topK", s.topK).put("topP", s.topP.toDouble())
            .put("minP", s.minP.toDouble()).put("repeatPenalty", s.repeatPenalty.toDouble())
            .put("repeatLastN", s.repeatLastN).put("maxTokens", s.maxTokens).put("reasoningTokens", s.reasoningTokens)
            .put("systemPrompt", s.systemPrompt).put("thinking", s.thinking).put("lastModel", s.lastModel)
            .put("autoScroll", s.autoScroll).put("projectors", JSONObject(s.projectors))
            .put("webOn", s.webOn).put("docsOn", s.docsOn).put("webResults", s.webResults)
            .put("webPages", s.webPages).put("passages", s.passages)
        val provs = JSONArray()
        s.searchProviders.forEach {
            provs.put(JSONObject().put("kind", it.kind.name).put("key", it.key).put("enabled", it.enabled)
                .put("url", it.url).put("header", it.header))
        }
        j.put("searchProviders", provs)
        val docs = JSONArray()
        s.enabledDocs.forEach { docs.put(it) }
        j.put("enabledDocs", docs)
        val stream = try { settingsFile.startWrite() } catch (_: Exception) { return }
        try {
            stream.write(j.toString().toByteArray())
            settingsFile.finishWrite(stream)
        } catch (_: Exception) {
            settingsFile.failWrite(stream)
        }
    }

    // ---- models ----
    private val shard = Regex("(.*)-(\\d{5})-of-(\\d{5})\\.gguf", RegexOption.IGNORE_CASE)

    fun listModels(): List<File> {
        val files = modelsDir.listFiles { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) }.orEmpty()
        val matches = files.mapNotNull { file -> shard.matchEntire(file.name)?.let { file to it } }.toMap()
        val groups = matches.values.groupBy { it.groupValues[1] to it.groupValues[3] }
        val complete = groups.filterValues { parts ->
            val count = parts.first().groupValues[3].toInt()
            val indices = parts.map { it.groupValues[2].toInt() }.toSet()
            indices.size == count && indices.all { it in 1..count }
        }.keys
        return files.filter { file ->
            val (_, prefix, index, total) = matches[file]?.groupValues ?: return@filter true
            index == "00001" && (prefix to total) in complete
        }.sortedBy { it.name.lowercase() }
    }

    fun modelParts(file: File): List<File> {
        val match = shard.matchEntire(file.name) ?: return listOf(file)
        val (prefix, _, total) = match.destructured
        return file.parentFile?.listFiles { part ->
            part.isFile && shard.matchEntire(part.name)?.groupValues?.let {
                it[1] == prefix && it[3] == total
            } == true
        }?.toList().orEmpty()
    }

    /** Copies a picked GGUF into the app's models folder. Throws if it is not a GGUF file. */
    fun importModel(uri: Uri, onProgress: (Long) -> Unit): File = copyGguf(uri, modelsDir, onProgress)

    fun importProjector(model: File, uri: Uri, onProgress: (Long) -> Unit): File =
        copyGguf(uri, File(root, "projectors/${model.name}").apply { mkdirs() }, onProgress)

    private fun copyGguf(uri: Uri, dir: File, onProgress: (Long) -> Unit): File {
        var name = "model.gguf"
        ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0)?.let { name = it }
        }
        name = name.replace(Regex("[^A-Za-z0-9._-]"), "_")
        if (!name.endsWith(".gguf", ignoreCase = true)) name += ".gguf"
        val dest = File(dir, name)
        val tmp = File.createTempFile("gguf-", ".part", dir)
        try {
            val input = ctx.contentResolver.openInputStream(uri) ?: error("Cannot open the selected file.")
            input.use { i ->
                tmp.outputStream().use { o ->
                    val buf = ByteArray(1 shl 20)
                    val magic = i.readNBytes(4)
                    if (magic.toString(Charsets.US_ASCII) != "GGUF")
                        error("That file is not a GGUF file.")
                    o.write(magic)
                    var total = 4L
                    while (true) {
                        val n = i.read(buf)
                        if (n < 0) break
                        o.write(buf, 0, n)
                        total += n
                        onProgress(total)
                    }
                }
            }
            if (!tmp.renameTo(dest)) error("Could not save the model.")
        } finally {
            tmp.delete()
        }
        return dest
    }

    // ---- chats ----
    fun listChats(): List<ChatMeta> =
        (chatsDir.listFiles { f -> f.name.endsWith(".json") } ?: emptyArray()).mapNotNull { file ->
            try {
                JsonReader(file.reader(Charsets.UTF_8)).use { reader ->
                    reader.beginObject()
                    var id: String? = null
                    var title: String? = null
                    var updated: Long? = null
                    while (reader.hasNext() && (id == null || title == null || updated == null)) {
                        when (reader.nextName()) {
                            "id" -> id = reader.nextString()
                            "title" -> title = reader.nextString()
                            "updated" -> updated = reader.nextLong()
                            else -> reader.skipValue()
                        }
                    }
                    id?.let { ChatMeta(it, title ?: "Chat", updated ?: file.lastModified()) }
                }
            } catch (_: Exception) { null }
        }.sortedByDescending { it.updated }

    fun loadChat(id: String): List<Msg> = try {
        val a = JSONObject(AtomicFile(File(chatsDir, "$id.json")).readFully().toString(Charsets.UTF_8))
            .getJSONArray("messages")
        List(a.length()) { i ->
            val m = a.getJSONObject(i)
            val role = m.getString("r")
            val content = m.getString("c")
            val extra = m.optString("x", "")
            if (role == "assistant" && !m.has("t")) {
                ReplyStream().apply { add(content); finish() }.message(extra)
            } else Msg(role, content, extra, m.optString("t", ""), image = m.optString("i", ""))
        }
    } catch (_: Exception) { emptyList() }

    fun saveChat(id: String, messages: List<Msg>) {
        if (messages.isEmpty()) return
        val title = messages.firstOrNull { it.role == "user" }?.content?.trim()?.lineSequence()?.firstOrNull()?.take(48) ?: "Chat"
        val arr = JSONArray()
        messages.forEach { arr.put(JSONObject().put("r", it.role).put("c", it.content).put("x", it.extra)
            .put("t", it.reasoning).put("i", it.image)) }
        val j = JSONObject().put("id", id).put("title", title).put("updated", System.currentTimeMillis()).put("messages", arr)
        val file = AtomicFile(File(chatsDir, "$id.json"))
        val output = try { file.startWrite() } catch (_: Exception) { return }
        try {
            output.write(j.toString().toByteArray(Charsets.UTF_8))
            file.finishWrite(output)
        } catch (_: Exception) {
            file.failWrite(output)
        }
    }

    fun deleteChat(id: String) { AtomicFile(File(chatsDir, "$id.json")).delete() }
    fun deleteModel(f: File) { modelParts(f).forEach { it.delete() } }
}
