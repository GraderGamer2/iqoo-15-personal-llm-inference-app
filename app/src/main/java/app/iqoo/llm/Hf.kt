package app.iqoo.llm

import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicBoolean

data class HfModel(val id: String, val downloads: Long, val likes: Int)
data class HfFile(val path: String, val size: Long)

/** One downloadable choice: a single GGUF, or all shards of a split model. */
class HfEntry(val label: String, val files: List<HfFile>) {
    val size: Long = files.sumOf { it.size }
    val quant: String = Regex("(?i)(IQ\\d(?:_[A-Z]+)?|Q\\d(?:_K)?(?:_[A-Z0-9]+)?|BF16|F16|F32|MXFP4)")
        .findAll(label).lastOrNull()?.value?.uppercase() ?: ""
}

/** Hugging Face public API: no account, no token, no tracking parameters. */
object Hf {
    private val json = mapOf("Accept" to "application/json")
    private val split = Regex("^(.*)-(\\d{5})-of-(\\d{5})\\.gguf$", RegexOption.IGNORE_CASE)

    /** sort: downloads, likes, trendingScore, lastModified */
    fun search(query: String, sort: String): List<HfModel> {
        val url = "https://huggingface.co/api/models?filter=gguf&limit=30&sort=$sort&direction=-1" +
            if (query.isNotBlank()) "&search=${Net.enc(query.trim())}" else ""
        val a = JSONArray(Net.request(url, headers = json).text)
        return List(a.length()) {
            val o = a.getJSONObject(it)
            HfModel(o.getString("id"), o.optLong("downloads"), o.optInt("likes"))
        }
    }

    fun entries(repo: String): List<HfEntry> {
        val a = JSONArray(Net.request("https://huggingface.co/api/models/$repo/tree/main?recursive=true", headers = json).text)
        val files = ArrayList<HfFile>()
        for (i in 0 until a.length()) {
            val o = a.getJSONObject(i)
            val path = o.optString("path")
            if (o.optString("type") != "file" || !path.endsWith(".gguf", true)) continue
            if (path.contains("mmproj", true)) continue   // vision projectors are not supported yet
            val size = o.optJSONObject("lfs")?.optLong("size", 0L)?.takeIf { it > 0 } ?: o.optLong("size")
            files.add(HfFile(path, size))
        }
        val out = ArrayList<HfEntry>()
        val groups = LinkedHashMap<String, MutableList<HfFile>>()
        for (f in files) {
            val m = split.matchEntire(f.path)
            if (m != null) groups.getOrPut(m.groupValues[1]) { ArrayList() }.add(f)
            else out.add(HfEntry(f.path.substringAfterLast('/').removeSuffix(".gguf"), listOf(f)))
        }
        for ((prefix, list) in groups) out.add(HfEntry(prefix.substringAfterLast('/') + " (${list.size} parts)", list.sortedBy { it.path }))
        return out.sortedBy { it.size }
    }

    /** Downloads one file with resume support. Partial data is kept in "<name>.part". */
    fun download(repo: String, path: String, dir: File, cancel: AtomicBoolean, onBytes: (done: Long) -> Unit): File {
        dir.mkdirs()
        val name = path.substringAfterLast('/').replace(Regex("[^A-Za-z0-9._-]"), "_")
        val dest = File(dir, name)
        if (dest.exists()) return dest
        val part = File(dir, "$name.part")
        var have = if (part.exists()) part.length() else 0L
        var url = "https://huggingface.co/$repo/resolve/main/" + path.split('/').joinToString("/") { Net.enc(it).replace("+", "%20") }

        var conn: HttpURLConnection? = null
        for (hop in 0..6) {
            val c = URL(url).openConnection() as HttpURLConnection
            c.instanceFollowRedirects = false
            c.connectTimeout = 20_000
            c.readTimeout = 30_000
            c.setRequestProperty("User-Agent", Net.APP_UA)
            if (have > 0) c.setRequestProperty("Range", "bytes=$have-")
            val code = c.responseCode
            if (code in 301..308) {
                val loc = c.getHeaderField("Location") ?: throw IOException("Bad redirect")
                url = URL(URL(url), loc).toString()
                c.disconnect()
                continue
            }
            if (code == 416 && have > 0) { c.disconnect(); part.renameTo(dest); return dest }
            if (code >= 400) { c.disconnect(); throw HttpError(code) }
            conn = c
            break
        }
        val c = conn ?: throw IOException("Too many redirects")
        try {
            val append = c.responseCode == 206
            if (!append) have = 0
            val total = if (append) (c.getHeaderField("Content-Range")?.substringAfter('/')?.toLongOrNull() ?: -1L)
                        else c.contentLengthLong
            FileOutputStream(part, append).use { out ->
                c.inputStream.use { input ->
                    val buf = ByteArray(256 * 1024)
                    var done = have
                    var last = 0L
                    while (true) {
                        if (cancel.get()) throw CancellationException()
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        val now = System.nanoTime()
                        if (now - last > 200_000_000L) { last = now; onBytes(done) }
                    }
                    onBytes(done)
                    if (total > 0 && done != total) throw IOException("Download incomplete")
                }
            }
        } finally {
            c.disconnect()
        }
        if (!part.renameTo(dest)) throw IOException("Could not save the model.")
        return dest
    }
}
