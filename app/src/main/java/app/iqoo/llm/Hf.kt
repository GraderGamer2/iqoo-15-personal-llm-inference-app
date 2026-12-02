package app.iqoo.llm

import org.json.JSONArray
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.HexFormat
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicBoolean

data class HfModel(val id: String, val downloads: Long, val likes: Int)
private val unsafeFileName = Regex("[^A-Za-z0-9._-]")

data class HfFile(val path: String, val size: Long) {
    val localName = path.substringAfterLast('/').replace(unsafeFileName, "_")

    fun target(dir: File) = File(dir, localName)

    fun onDisk(dir: File): Boolean = target(dir).let { it.isFile && (size <= 0 || it.length() == size) }

    internal fun legacyPart(dir: File) = File(dir, "$localName.part")

    internal fun partial(repo: String, dir: File): File {
        val digest = MessageDigest.getInstance("SHA-256").digest("$repo/$path".toByteArray())
        return File(dir, ".hf-${HexFormat.of().formatHex(digest, 0, 12)}.part")
    }
}

/** One downloadable choice: a single GGUF, or all shards of a split model. */
class HfEntry(val label: String, val files: List<HfFile>) {
    val size: Long = files.sumOf { it.size }
    val quant: String = Regex("(?i)(IQ\\d(?:_[A-Z]+)?|Q\\d(?:_K)?(?:_[A-Z0-9]+)?|BF16|F16|F32|MXFP4)")
        .findAll(label).lastOrNull()?.value?.uppercase() ?: ""

    fun onDisk(dir: File): Boolean = files.all { it.onDisk(dir) }
    fun canResume(repo: String, dir: File): Boolean = !onDisk(dir) && files.any { file ->
        file.onDisk(dir) || file.partial(repo, dir).isFile || file.legacyPart(dir).isFile
    }
}

/** Hugging Face public API: no account, no token, no tracking parameters. */
object Hf {
    private val json = mapOf("Accept" to "application/json")
    private val split = Regex("^(.*)-(\\d{5})-of-(\\d{5})\\.gguf$", RegexOption.IGNORE_CASE)
    private val contentRange = Regex("bytes (\\d+)-(\\d+)/(\\d+|\\*)")
    private val gguf = "GGUF".toByteArray(Charsets.US_ASCII)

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
        val groups = LinkedHashMap<Pair<String, Int>, MutableList<HfFile>>()
        for (f in files) {
            val m = split.matchEntire(f.path)
            if (m != null) groups.getOrPut(m.groupValues[1] to m.groupValues[3].toInt()) { ArrayList() }.add(f)
            else out.add(HfEntry(f.path.substringAfterLast('/').removeSuffix(".gguf"), listOf(f)))
        }
        for ((group, list) in groups) {
            val (prefix, count) = group
            val sorted = list.sortedBy { it.path }
            if (sorted.size == count && sorted.withIndex().all { (index, file) ->
                split.matchEntire(file.path)?.groupValues?.get(2)?.toInt() == index + 1
            }) {
                out.add(HfEntry(prefix.substringAfterLast('/') + " ($count parts)", sorted))
            }
        }
        return out.sortedBy { it.size }
    }

    /** Resumes a partial GGUF for this repository and path. Final model names retain the library layout. */
    fun download(repo: String, file: HfFile, dir: File, cancel: AtomicBoolean, onBytes: (done: Long) -> Unit): File {
        dir.mkdirs()
        val dest = file.target(dir)
        if (file.onDisk(dir)) return dest
        if (dest.exists()) throw IOException("A different-sized file named ${file.localName} is already in Models.")
        val part = file.partial(repo, dir)
        val legacy = file.legacyPart(dir)
        if (!part.exists() && legacy.isFile) Files.move(legacy.toPath(), part.toPath())
        val have = part.length()
        val path = file.path.split('/').joinToString("/") { Net.enc(it).replace("+", "%20") }
        val url = "https://huggingface.co/$repo/resolve/main/$path"

        if (cancel.get()) throw CancellationException()
        val c = getDownload(url, have)
        try {
            val code = c.responseCode
            val range = c.getHeaderField("Content-Range").orEmpty()
            when (code) {
                200 -> receive(c, part, 0, c.contentLengthLong, cancel, onBytes)
                206 -> {
                    val match = contentRange.matchEntire(range) ?: throw IOException("Invalid download range.")
                    if (match.groupValues[1].toLongOrNull() != have) throw IOException("The server returned the wrong download range.")
                    val end = match.groupValues[2].toLongOrNull() ?: throw IOException("Invalid download range.")
                    val total = match.groupValues[3].toLongOrNull() ?: file.size
                    if (end < have || end == Long.MAX_VALUE || (total > 0 && end >= total)) {
                        throw IOException("Invalid download range.")
                    }
                    receive(c, part, have, end + 1, cancel, onBytes)
                    if (total > end + 1) throw IOException("Download incomplete.")
                }
                416 -> {
                    val length = range.takeIf { it.startsWith("bytes */") }?.substringAfter('/')?.toLongOrNull()
                    if (length == null || length != have || have == 0L) throw HttpError(code)
                    onBytes(have)
                }
                else -> throw HttpError(code)
            }
        } finally {
            c.disconnect()
        }
        if (cancel.get()) throw CancellationException()
        if (file.size > 0 && part.length() != file.size) throw IOException("The GGUF size differs from the repository listing.")
        if (part.inputStream().use { !it.readNBytes(4).contentEquals(gguf) }) {
            Files.deleteIfExists(part.toPath())
            onBytes(0)
            throw IOException("The file is not a GGUF model.")
        }
        Files.move(part.toPath(), dest.toPath())
        return dest
    }

    private fun getDownload(initial: String, offset: Long): HttpURLConnection {
        var url = URL(initial)
        repeat(7) {
            if (url.protocol != "https") throw IOException("The model download redirected away from HTTPS.")
            val c = url.openConnection() as HttpURLConnection
            c.instanceFollowRedirects = false
            c.connectTimeout = 20_000
            c.readTimeout = 30_000
            c.setRequestProperty("User-Agent", Net.APP_UA)
            c.setRequestProperty("Accept-Encoding", "identity")
            if (offset > 0) c.setRequestProperty("Range", "bytes=$offset-")
            try {
                if (c.responseCode !in listOf(301, 302, 303, 307, 308)) return c
                val location = c.getHeaderField("Location") ?: throw IOException("Bad redirect.")
                url = URL(url, location)
            } catch (e: Exception) {
                c.disconnect()
                throw e
            }
            c.disconnect()
        }
        throw IOException("Too many redirects.")
    }

    private fun receive(c: HttpURLConnection, part: File, offset: Long, total: Long,
                        cancel: AtomicBoolean, onBytes: (Long) -> Unit) {
        var done = offset
        onBytes(done)
        c.inputStream.use { input ->
            FileOutputStream(part, offset > 0).use { out ->
                val buf = ByteArray(256 * 1024)
                var last = System.nanoTime()
                while (!cancel.get()) {
                    val count = input.read(buf)
                    if (count < 0) break
                    out.write(buf, 0, count)
                    done += count
                    val now = System.nanoTime()
                    if (now - last >= 200_000_000L) {
                        last = now
                        onBytes(done)
                    }
                }
            }
        }
        onBytes(done)
        if (cancel.get()) throw CancellationException()
        if (total > 0 && done != total) throw IOException("Download incomplete.")
    }
}
