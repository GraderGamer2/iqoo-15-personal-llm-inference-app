package app.iqoo.llm

import android.content.Context
import android.net.Uri
import android.util.Xml
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.io.MemoryUsageSetting
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import org.json.JSONArray
import org.json.JSONObject
import org.xmlpull.v1.XmlPullParser
import java.io.ByteArrayInputStream
import java.io.File
import java.util.UUID
import java.util.zip.ZipInputStream

data class DocMeta(val id: String, val name: String, val chars: Int, val chunks: Int, val added: Long)

/** Imported documents live in filesDir/docs as pre-chunked text. */
class DocStore(root: File) {
    private val dir = File(root, "docs").apply { mkdirs() }
    private data class IndexedDocument(val chunks: List<String>, val terms: List<Rag.Terms>, val chars: Long)
    private val index = LinkedHashMap<String, IndexedDocument>(8, 0.75f, true)
    private var indexChars = 0L
    private val indexLimit = 300_000L

    private var catalog: List<DocMeta>? = null

    @Synchronized
    fun list(): List<DocMeta> = catalog ?:
        (dir.listFiles { f -> f.name.endsWith(".meta") } ?: emptyArray()).mapNotNull { f ->
            try {
                val j = JSONObject(f.readText())
                DocMeta(f.name.removeSuffix(".meta"), j.getString("name"), j.optInt("chars"), j.optInt("chunks"), j.optLong("added"))
            } catch (_: Exception) { null }
        }.sortedByDescending { it.added }.also { catalog = it }

    fun add(name: String, text: String): DocMeta {
        val id = UUID.randomUUID().toString()
        val chunks = Rag.chunk(text)
        val arr = JSONArray()
        chunks.forEach { arr.put(it) }
        File(dir, "$id.chunks").writeText(arr.toString())
        val meta = DocMeta(id, name, text.length, chunks.size, System.currentTimeMillis())
        File(dir, "$id.meta").writeText(
            JSONObject().put("name", name).put("chars", meta.chars).put("chunks", meta.chunks).put("added", meta.added).toString())
        synchronized(this) { catalog = null }
        return meta
    }

    private fun chunks(id: String): List<String> = try {
        val a = JSONArray(File(dir, "$id.chunks").readText())
        List(a.length()) { a.getString(it) }
    } catch (_: Exception) { emptyList() }

    @Synchronized
    internal fun passages(id: String, source: Int): List<Passage> {
        index[id]?.let { saved ->
            return saved.chunks.mapIndexed { i, text -> Passage(source, text, saved.terms[i]) }
        }
        val texts = chunks(id)
        val chars = texts.sumOf { it.length.toLong() }
        if (chars == 0L || chars > indexLimit) return texts.map { Passage(source, it) }
        while (indexChars + chars > indexLimit) {
            val oldest = index.entries.iterator()
            indexChars -= oldest.next().value.chars
            oldest.remove()
        }
        val terms = texts.map { Rag.index(it) }
        index[id] = IndexedDocument(texts, terms, chars)
        indexChars += chars
        return texts.mapIndexed { i, text -> Passage(source, text, terms[i]) }
    }

    @Synchronized
    fun delete(id: String) {
        catalog = null
        indexChars -= index.remove(id)?.chars ?: 0L
        File(dir, "$id.meta").delete()
        File(dir, "$id.chunks").delete()
    }
}

/** Turns files into plain text. Supported: pdf, docx, pptx, xlsx, html, and any plain-text format. */
object Extract {
    private const val MAX_BYTES = 40_000_000
    private var pdfReady = false

    @Synchronized
    private fun initPdf(ctx: Context) {
        if (!pdfReady) { PDFBoxResourceLoader.init(ctx.applicationContext); pdfReady = true }
    }

    fun fromUri(ctx: Context, uri: Uri, name: String): String {
        val ext = name.substringAfterLast('.', "").lowercase()
        if (ext == "pdf") {
            val tmp = File.createTempFile("import-", ".pdf", ctx.cacheDir)
            try {
                val input = ctx.contentResolver.openInputStream(uri) ?: error("Cannot open the file.")
                input.use { i -> tmp.outputStream().use { o -> i.copyTo(o) } }
                return pdfFile(ctx, tmp)
            } finally { tmp.delete() }
        }
        val bytes = ctx.contentResolver.openInputStream(uri)?.use { Net.readLimited(it, MAX_BYTES) } ?: error("Cannot open the file.")
        return fromBytes(ext, bytes)
    }

    fun pdfBytes(ctx: Context, bytes: ByteArray): String {
        val tmp = File.createTempFile("web-", ".pdf", ctx.cacheDir)
        try { tmp.writeBytes(bytes); return pdfFile(ctx, tmp) } finally { tmp.delete() }
    }

    private fun pdfFile(ctx: Context, f: File): String {
        initPdf(ctx)
        val buffers = MemoryUsageSetting.setupMixed(16L * 1024 * 1024).setTempDir(ctx.cacheDir)
        val doc = PDDocument.load(f, buffers)
        try {
            val t = PDFTextStripper().getText(doc).trim()
            if (t.isEmpty()) error("This PDF has no selectable text. Attach a page image to chat with a vision model.")
            return t
        } finally { doc.close() }
    }

    fun fromBytes(ext: String, bytes: ByteArray): String {
        val text = when (ext) {
            "docx" -> docx(bytes)
            "pptx" -> pptx(bytes)
            "xlsx" -> xlsx(bytes)
            "html", "htm", "xhtml" -> Html.toText(decodeText(bytes))
            else -> decodeText(bytes).also { if (looksBinary(it)) error("Unsupported file type.") }
        }
        if (text.isBlank()) error("No text found in this file.")
        return text
    }

    private fun decodeText(b: ByteArray): String = String(b, Charsets.UTF_8).removePrefix("\uFEFF")

    private fun looksBinary(s: String): Boolean {
        val sample = s.take(4000)
        if (sample.isEmpty()) return false
        val bad = sample.count { (it.code < 32 && it != '\n' && it != '\r' && it != '\t') || it == '\uFFFD' }
        return bad * 10 > sample.length
    }

    private fun entries(bytes: ByteArray, want: (String) -> Boolean): Map<String, ByteArray> {
        val m = LinkedHashMap<String, ByteArray>()
        ZipInputStream(ByteArrayInputStream(bytes)).use { z ->
            var e = z.nextEntry
            while (e != null) {
                if (!e.isDirectory && want(e.name)) m[e.name] = Net.readLimited(z, 60_000_000)
                e = z.nextEntry
            }
        }
        return m
    }

    private fun parser(xml: ByteArray): XmlPullParser =
        Xml.newPullParser().also { it.setInput(ByteArrayInputStream(xml), "UTF-8") }

    private fun runs(xml: ByteArray, paraTag: String): String {
        val p = parser(xml)
        val sb = StringBuilder()
        var inT = false
        var ev = p.eventType
        while (ev != XmlPullParser.END_DOCUMENT) {
            when (ev) {
                XmlPullParser.START_TAG -> when (p.name.substringAfter(':')) {
                    "t" -> inT = true
                    "tab" -> sb.append('\t')
                    "br" -> sb.append('\n')
                }
                XmlPullParser.TEXT -> if (inT) sb.append(p.text)
                XmlPullParser.END_TAG -> when (p.name.substringAfter(':')) {
                    "t" -> inT = false
                    paraTag -> sb.append('\n')
                }
            }
            ev = p.next()
        }
        return sb.toString()
    }

    private fun docx(bytes: ByteArray): String {
        val e = entries(bytes) { it == "word/document.xml" }
        return runs(e["word/document.xml"] ?: error("This is not a valid Word file."), "p")
    }

    private fun pptx(bytes: ByteArray): String {
        val re = Regex("ppt/slides/slide(\\d+)\\.xml")
        val e = entries(bytes) { re.matches(it) }
        if (e.isEmpty()) error("This is not a valid PowerPoint file.")
        return e.entries.sortedBy { re.matchEntire(it.key)!!.groupValues[1].toInt() }
            .joinToString("\n\n") { "Slide ${re.matchEntire(it.key)!!.groupValues[1]}\n" + runs(it.value, "p") }
    }

    private fun xlsx(bytes: ByteArray): String {
        val sheetRe = Regex("xl/worksheets/sheet(\\d+)\\.xml")
        val e = entries(bytes) { it == "xl/sharedStrings.xml" || sheetRe.matches(it) }
        val shared = e["xl/sharedStrings.xml"]?.let { sharedStrings(it) } ?: emptyList()
        val sheets = e.entries.filter { sheetRe.matches(it.key) }.sortedBy { sheetRe.matchEntire(it.key)!!.groupValues[1].toInt() }
        if (sheets.isEmpty()) error("This is not a valid Excel file.")
        return sheets.joinToString("\n\n") { "Sheet ${sheetRe.matchEntire(it.key)!!.groupValues[1]}\n" + sheetText(it.value, shared) }
    }

    private fun sharedStrings(xml: ByteArray): List<String> {
        val p = parser(xml)
        val out = ArrayList<String>()
        var cur: StringBuilder? = null
        var inT = false
        var ev = p.eventType
        while (ev != XmlPullParser.END_DOCUMENT) {
            when (ev) {
                XmlPullParser.START_TAG -> when (p.name.substringAfter(':')) { "si" -> cur = StringBuilder(); "t" -> inT = true }
                XmlPullParser.TEXT -> if (inT) cur?.append(p.text)
                XmlPullParser.END_TAG -> when (p.name.substringAfter(':')) {
                    "t" -> inT = false
                    "si" -> { out.add(cur?.toString() ?: ""); cur = null }
                }
            }
            ev = p.next()
        }
        return out
    }

    private fun sheetText(xml: ByteArray, shared: List<String>): String {
        val p = parser(xml)
        val sb = StringBuilder()
        val row = ArrayList<String>()
        val cell = StringBuilder()
        var type = ""
        var inVal = false
        var ev = p.eventType
        while (ev != XmlPullParser.END_DOCUMENT) {
            when (ev) {
                XmlPullParser.START_TAG -> when (p.name.substringAfter(':')) {
                    "c" -> { type = p.getAttributeValue(null, "t") ?: ""; cell.setLength(0) }
                    "v", "t" -> inVal = true
                }
                XmlPullParser.TEXT -> if (inVal) cell.append(p.text)
                XmlPullParser.END_TAG -> when (p.name.substringAfter(':')) {
                    "v", "t" -> inVal = false
                    "c" -> {
                        val v = cell.toString()
                        row.add(if (type == "s") shared.getOrNull(v.trim().toIntOrNull() ?: -1) ?: "" else v)
                    }
                    "row" -> {
                        if (row.any { it.isNotBlank() }) sb.append(row.joinToString(" | ")).append('\n')
                        row.clear()
                    }
                }
            }
            ev = p.next()
        }
        return sb.toString()
    }
}

/** Downloads a web page and reduces it to readable text. */
object Reader {
    fun read(ctx: Context, url: String): String? {
        val r = Net.request(
            url,
            headers = mapOf("User-Agent" to Net.BROWSER_UA, "Accept" to "text/html,application/xhtml+xml,text/plain,application/pdf;q=0.8"),
            checkHosts = true, maxBytes = 3_000_000, timeoutMs = 12_000,
        )
        val ct = r.contentType.lowercase()
        val text = when {
            "pdf" in ct -> Extract.pdfBytes(ctx, r.body)
            "html" in ct || "xml" in ct -> Html.toText(r.text)
            ct.startsWith("text/") -> r.text
            else -> return null
        }
        return text.trim().take(60_000).ifBlank { null }
    }
}
