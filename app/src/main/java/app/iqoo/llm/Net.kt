package app.iqoo.llm

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.InterruptedIOException
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.URL
import java.net.URLEncoder

class HttpError(val code: Int, val retryAfterSec: Int = 0) : IOException("HTTP $code")

class Response(val code: Int, val finalUrl: String, val contentType: String, val body: ByteArray, val retryAfterSec: Int) {
    val text: String get() = String(body, Charsets.UTF_8)
}

/** Plain HttpURLConnection networking: no libraries, no logging, no cookies kept. */
object Net {
    const val BROWSER_UA =
        "Mozilla/5.0 (Linux; Android 16; Mobile) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Mobile Safari/537.36"
    const val APP_UA = "nkz-inference/1.0"

    fun enc(s: String): String = URLEncoder.encode(s, "UTF-8")

    /** Refuses loopback, private-network, and link-local targets so web pages cannot reach into your LAN. */
    fun isSafeHost(host: String): Boolean = try {
        InetAddress.getAllByName(host).none {
            it.isAnyLocalAddress || it.isLoopbackAddress || it.isLinkLocalAddress ||
                it.isSiteLocalAddress || it.isMulticastAddress ||
                (it.address.size == 16 && (it.address[0].toInt() and 0xFE) == 0xFC)
        }
    } catch (_: Exception) { false }

    fun readLimited(input: InputStream, maxBytes: Int): ByteArray {
        val out = ByteArrayOutputStream()
        val buf = ByteArray(16 * 1024)
        while (out.size() < maxBytes) {
            checkInterrupted()
            val n = input.read(buf, 0, minOf(buf.size, maxBytes - out.size()))
            if (n < 0) break
            out.write(buf, 0, n)
        }
        return out.toByteArray()
    }

    private fun checkInterrupted() {
        if (Thread.currentThread().isInterrupted) throw InterruptedIOException("Request canceled")
    }

    /** One request with manual redirect handling. Throws [HttpError] for 4xx/5xx. */
    fun request(
        url: String,
        method: String = "GET",
        headers: Map<String, String> = emptyMap(),
        body: ByteArray? = null,
        timeoutMs: Int = 15_000,
        maxBytes: Int = 4_000_000,
        checkHosts: Boolean = false,
    ): Response {
        var current = url
        var m = method
        var b = body
        var requestHeaders = headers
        for (hop in 0..5) {
            checkInterrupted()
            val u = URL(current)
            if (u.protocol != "https") throw IOException("Only HTTPS pages are supported")
            if (checkHosts && !isSafeHost(u.host)) throw IOException("Blocked address")
            val c = u.openConnection() as HttpURLConnection
            try {
                c.instanceFollowRedirects = false
                c.connectTimeout = timeoutMs
                c.readTimeout = timeoutMs
                c.requestMethod = m
                c.setRequestProperty("User-Agent", APP_UA)
                requestHeaders.forEach { (k, v) -> c.setRequestProperty(k, v) }
                b?.let { data ->
                    c.doOutput = true
                    c.outputStream.use { it.write(data) }
                }
                val code = c.responseCode
                if (code in 301..308 && code != 304) {
                    val loc = c.getHeaderField("Location") ?: throw IOException("Bad redirect")
                    val target = URL(u, loc)
                    if (target.host != u.host || target.port != u.port || target.protocol != u.protocol) {
                        // API credentials and POST bodies are scoped to the configured provider.
                        requestHeaders = requestHeaders.filterKeys { it.equals("Accept", ignoreCase = true) }
                        m = "GET"
                        b = null
                    }
                    current = target.toString()
                    if (code == 301 || code == 302 || code == 303) { m = "GET"; b = null }
                    continue
                }
                val retry = c.getHeaderField("Retry-After")?.trim()?.toIntOrNull() ?: 0
                if (code >= 400) throw HttpError(code, retry)
                val data = c.inputStream.use { readLimited(it, maxBytes) }
                return Response(code, current, c.contentType ?: "", data, retry)
            } finally {
                c.disconnect()
            }
        }
        throw IOException("Too many redirects")
    }
}

/** Minimal HTML to readable text. */
object Html {
    private val drop = Regex("(?is)<(script|style|noscript|svg|head|nav|footer|form|iframe|aside)\\b.*?</\\1\\s*>")
    private val comments = Regex("(?s)<!--.*?-->")
    private val blocks = Regex("(?i)</?(p|div|br|li|tr|h[1-6]|section|article|ul|ol|table|blockquote|pre|header)\\b[^>]*>")
    private val tags = Regex("<[^>]+>")
    private val titleRe = Regex("(?is)<title[^>]*>(.*?)</title>")
    private val whitespace = Regex("\\s+")
    private val inlineSpace = Regex("[ \\t\\u00A0]+")
    private val entity = Regex("&(#x?[0-9a-fA-F]+|[a-zA-Z]+);")

    fun title(html: String): String =
        titleRe.find(html)?.groupValues?.get(1)?.let { decode(it).trim().replace(whitespace, " ") } ?: ""

    fun toText(html: String): String {
        var s = drop.replace(html, " ")
        s = comments.replace(s, " ")
        s = blocks.replace(s, "\n")
        s = tags.replace(s, " ")
        s = decode(s)
        val out = StringBuilder()
        var blank = 0
        for (line in s.lineSequence()) {
            val t = line.replace(inlineSpace, " ").trim()
            if (t.isEmpty()) { blank++; if (blank == 1 && out.isNotEmpty()) out.append('\n') } else { blank = 0; out.append(t).append('\n') }
        }
        return out.toString().trim()
    }

    fun decode(s: String): String {
        if (!s.contains('&')) return s
        return entity.replace(s) { m ->
            val e = m.groupValues[1]
            when {
                e.startsWith("#x", ignoreCase = true) -> decodePoint(e.substring(2).toIntOrNull(16)) ?: m.value
                e.startsWith("#") -> decodePoint(e.substring(1).toIntOrNull()) ?: m.value
                else -> when (e) {
                    "amp" -> "&"; "lt" -> "<"; "gt" -> ">"; "quot" -> "\""; "apos" -> "'"; "nbsp" -> " "
                    "ndash" -> "–"; "mdash" -> "—"; "hellip" -> "…"; "rsquo" -> "’"; "lsquo" -> "‘"
                    "ldquo" -> "“"; "rdquo" -> "”"; "copy" -> "©"
                    else -> m.value
                }
            }
        }
    }

    private fun decodePoint(point: Int?): String? = point?.takeIf { Character.isValidCodePoint(it) &&
        it !in 0xD800..0xDFFF }?.let { String(Character.toChars(it)) }
}
