package app.iqoo.llm

import org.json.JSONArray
import org.json.JSONObject
import java.net.URI

data class Hit(val title: String, val url: String, val snippet: String)

/** A fragment selects part of a page and does not change its HTTP response. */
internal fun pageIdentity(url: String): String = url.substringBefore('#')

enum class SearchKind(val label: String) {
    KEENABLE("Keenable"), DDG("DuckDuckGo"), TAVILY("Tavily"), EXA("Exa"),
    SERPER("Serper"), BRAVE("Brave Search"), CUSTOM("Custom endpoint"),
}

/** [key] is an API key (for CUSTOM: the full header value). [url] is only used by CUSTOM and contains {query}. */
data class SearchProvider(
    val kind: SearchKind,
    val key: String = "",
    val enabled: Boolean = true,
    val url: String = "",
    val header: String = "",
)

class SearchOutcome(val hits: List<Hit>, val provider: String, val notes: List<String>)

object Search {
    fun defaults() = listOf(SearchProvider(SearchKind.DDG), SearchProvider(SearchKind.KEENABLE))

    private val uuid = Regex("^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
    private val hex40 = Regex("^[0-9a-fA-F]{40}$")

    /** Guesses the provider from what was pasted. Null when the format is not recognizable. */
    fun detect(pasted: String): SearchProvider? {
        val k = pasted.trim().removePrefix("Bearer ").trim()
        return when {
            k.isEmpty() -> null
            k.startsWith("https://") -> detectUrl(k)
            k.startsWith("keen_") || k.startsWith("keen-") -> SearchProvider(SearchKind.KEENABLE, key = k)
            k.startsWith("tvly-") -> SearchProvider(SearchKind.TAVILY, key = k)
            k.startsWith("BSA") -> SearchProvider(SearchKind.BRAVE, key = k)
            uuid.matches(k) -> SearchProvider(SearchKind.EXA, key = k)
            hex40.matches(k) -> SearchProvider(SearchKind.SERPER, key = k)
            else -> null
        }
    }

    private fun detectUrl(url: String): SearchProvider? {
        val address = runCatching { URI(url.replace("{query}", "term")) }.getOrNull() ?: return null
        return when (address.host?.lowercase()) {
            "duckduckgo.com", "html.duckduckgo.com", "lite.duckduckgo.com" -> SearchProvider(SearchKind.DDG)
            "api.keenable.ai" -> SearchProvider(SearchKind.KEENABLE)
            "api.tavily.com" -> SearchProvider(SearchKind.TAVILY)
            "api.exa.ai" -> SearchProvider(SearchKind.EXA)
            "google.serper.dev" -> SearchProvider(SearchKind.SERPER)
            "api.search.brave.com" -> SearchProvider(SearchKind.BRAVE)
            else -> if (address.host != null && url.contains("{query}")) SearchProvider(SearchKind.CUSTOM, url = url) else null
        }
    }

    // In-memory only: nothing about searches or failures is ever written down.
    private val cooldownUntil = HashMap<SearchProvider, Long>()
    fun label(p: SearchProvider) =
        if (p.kind == SearchKind.KEENABLE) (if (p.key.isBlank()) "Keenable (free)" else "Keenable (key)") else p.kind.label

    @Synchronized
    fun search(query: String, providers: List<SearchProvider>, max: Int, cancelled: () -> Boolean): SearchOutcome {
        val notes = ArrayList<String>()
        for (p in providers) {
            if (!p.enabled) continue
            if (cancelled()) break
            val now = System.currentTimeMillis()
            val until = cooldownUntil[p] ?: 0L
            if (until > now) { notes.add("${label(p)}: paused for ${(until - now) / 1000}s"); continue }
            try {
                val hits = run(p, query, max).filter { it.url.startsWith("https://") }
                    .distinctBy { pageIdentity(it.url) }.take(max)
                if (hits.isNotEmpty()) return SearchOutcome(hits, label(p), notes)
                notes.add("${label(p)}: no results")
            } catch (e: HttpError) {
                val secs = when (e.code) {
                    429 -> if (e.retryAfterSec > 0) minOf(e.retryAfterSec, 3600) else 60
                    401, 402, 403 -> 3600
                    else -> 30
                }
                cooldownUntil[p] = now + secs * 1000L
                notes.add("${label(p)}: " + when (e.code) {
                    429 -> "rate limited"; 401 -> "key rejected"; 402 -> "out of credits"; 403 -> "access denied"
                    else -> "error ${e.code}"
                })
            } catch (e: Exception) {
                cooldownUntil[p] = now + 30_000L
                notes.add("${label(p)}: unreachable")
            }
        }
        return SearchOutcome(emptyList(), "", notes)
    }

    private fun json(url: String, headers: Map<String, String>, body: JSONObject): JSONObject {
        val h = HashMap(headers)
        h["Content-Type"] = "application/json"
        h["Accept"] = "application/json"
        return JSONObject(Net.request(url, "POST", h, body.toString().toByteArray()).text)
    }

    private fun arr(o: JSONObject, name: String): JSONArray = o.optJSONArray(name) ?: JSONArray()

    private fun run(p: SearchProvider, q: String, max: Int): List<Hit> {
        val hits = ArrayList<Hit>()
        when (p.kind) {
            SearchKind.KEENABLE -> {
                val keyed = p.key.isNotBlank()
                val url = if (keyed) "https://api.keenable.ai/v1/search" else "https://api.keenable.ai/v1/search/public"
                val h = if (keyed) mapOf("X-API-Key" to p.key) else mapOf("X-Keenable-Title" to "nkz Inference")
                val r = arr(json(url, h, JSONObject().put("query", q).put("max_results", max)), "results")
                for (i in 0 until r.length()) {
                    val o = r.getJSONObject(i)
                    hits.add(Hit(o.optString("title"), o.optString("url"),
                        o.optString("snippet").ifBlank { o.optString("description") }))
                }
            }
            SearchKind.DDG -> return duckDuckGo(q)
            SearchKind.TAVILY -> {
                val r = arr(json("https://api.tavily.com/search", mapOf("Authorization" to "Bearer ${p.key}"),
                    JSONObject().put("query", q).put("max_results", max)), "results")
                for (i in 0 until r.length()) {
                    val o = r.getJSONObject(i)
                    hits.add(Hit(o.optString("title"), o.optString("url"), o.optString("content")))
                }
            }
            SearchKind.EXA -> {
                val body = JSONObject().put("query", q).put("numResults", max)
                    .put("contents", JSONObject().put("text", JSONObject().put("maxCharacters", 700)))
                val r = arr(json("https://api.exa.ai/search", mapOf("x-api-key" to p.key), body), "results")
                for (i in 0 until r.length()) {
                    val o = r.getJSONObject(i)
                    hits.add(Hit(o.optString("title"), o.optString("url"), o.optString("text")))
                }
            }
            SearchKind.SERPER -> {
                val r = arr(json("https://google.serper.dev/search", mapOf("X-API-KEY" to p.key),
                    JSONObject().put("q", q).put("num", max)), "organic")
                for (i in 0 until r.length()) {
                    val o = r.getJSONObject(i)
                    hits.add(Hit(o.optString("title"), o.optString("link"), o.optString("snippet")))
                }
            }
            SearchKind.BRAVE -> {
                val resp = Net.request("https://api.search.brave.com/res/v1/web/search?q=${Net.enc(q)}&count=$max", "GET",
                    mapOf("X-Subscription-Token" to p.key, "Accept" to "application/json"))
                val r = arr(JSONObject(resp.text).optJSONObject("web") ?: JSONObject(), "results")
                for (i in 0 until r.length()) {
                    val o = r.getJSONObject(i)
                    hits.add(Hit(o.optString("title"), o.optString("url"), o.optString("description")))
                }
            }
            SearchKind.CUSTOM -> {
                val h = HashMap<String, String>()
                if (p.key.isNotBlank()) h[p.header.ifBlank { "Authorization" }] = p.key
                h["Accept"] = "application/json"
                val resp = Net.request(p.url.replace("{query}", Net.enc(q)), "GET", h)
                val text = resp.text
                val root: Any = try { JSONObject(text) } catch (_: Exception) { JSONArray(text) }
                collect(root, hits)
            }
        }
        return hits.map { Hit(Html.decode(it.title).trim(), it.url.trim(), Html.decode(it.snippet).trim().take(600)) }
    }

    // ---- DuckDuckGo HTML endpoint (no key) ----
    private val anchor = Regex("(?is)<a\\b([^>]*)>(.*?)</a>")
    private val href = Regex("(?i)href=\"([^\"]+)\"")

    private fun duckDuckGo(q: String): List<Hit> {
        val resp = Net.request("https://html.duckduckgo.com/html/", "POST",
            mapOf("User-Agent" to Net.BROWSER_UA, "Content-Type" to "application/x-www-form-urlencoded"),
            "q=${Net.enc(q)}&kl=us-en".toByteArray())
        return parseDdg(resp.text)
    }

    internal fun parseDdg(page: String): List<Hit> {
        if (page.contains("anomaly-modal") || page.contains("g-recaptcha")) throw HttpError(429, 600)
        val titles = ArrayList<Pair<String, String>>()
        val snippets = ArrayList<String>()
        var cur = -1   // index of the result a following snippet belongs to; -1 after an ad
        for (m in anchor.findAll(page)) {
            val attrs = m.groupValues[1]
            if (attrs.contains("result__a")) {
                val link = href.find(attrs)?.groupValues?.get(1)?.let { cleanDdgUrl(Html.decode(it)) }
                if (link == null || link.contains("duckduckgo.com/y.js")) { cur = -1; continue }   // ads and odd entries
                titles.add(Html.toText(m.groupValues[2]) to link)
                snippets.add("")
                cur = titles.lastIndex
            } else if (attrs.contains("result__snippet")) {
                if (cur >= 0 && snippets[cur].isEmpty()) snippets[cur] = Html.toText(m.groupValues[2])
            }
        }
        return titles.mapIndexed { i, t -> Hit(t.first, t.second, snippets[i]) }
    }

    private fun cleanDdgUrl(raw: String): String {
        val u = if (raw.startsWith("//")) "https:$raw" else raw
        val i = u.indexOf("uddg=")
        if (i < 0) return u
        val v = u.substring(i + 5).substringBefore('&')
        return try { java.net.URLDecoder.decode(v, "UTF-8") } catch (_: Exception) { u }
    }

    // ---- generic JSON search result discovery (custom endpoints) ----
    private fun collect(node: Any?, out: MutableList<Hit>) {
        when (node) {
            is JSONObject -> node.keys().forEach { collect(node.opt(it), out) }
            is JSONArray -> {
                var found = false
                for (i in 0 until node.length()) {
                    val o = node.optJSONObject(i) ?: continue
                    val url = listOf("url", "link", "href").map { o.optString(it) }.firstOrNull { it.startsWith("http") }
                    val title = listOf("title", "name").map { o.optString(it) }.firstOrNull { it.isNotBlank() }
                    if (url != null && title != null) {
                        val snip = listOf("snippet", "description", "content", "text", "body")
                            .map { o.optString(it) }.firstOrNull { it.isNotBlank() } ?: ""
                        out.add(Hit(title, url, snip)); found = true
                    }
                }
                if (!found) for (i in 0 until node.length()) collect(node.opt(i), out)
            }
        }
    }
}
