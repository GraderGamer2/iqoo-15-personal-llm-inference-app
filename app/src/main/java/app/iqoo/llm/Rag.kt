package app.iqoo.llm

import kotlin.math.ln

class Source(val label: String, val url: String = "")
class Passage(val src: Int, val text: String)

/** Chunking plus BM25 keyword ranking. Pure Kotlin, no models, no network. */
object Rag {
    private val stop = setOf(
        "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had", "her", "was", "one", "our",
        "out", "has", "have", "that", "this", "with", "from", "they", "will", "what", "when", "which", "who",
        "how", "why", "does", "did", "its", "into", "than", "then", "them", "there", "their", "about", "would",
        "could", "should", "been", "were", "your", "also", "more", "some", "such", "only", "other",
    )

    fun tokens(s: String): List<String> {
        val out = ArrayList<String>()
        val sb = StringBuilder()
        fun flush() {
            if (sb.length >= 2) {
                val w = stem(sb.toString())
                if (w.length >= 2 && w !in stop) out.add(w)
            }
            sb.setLength(0)
        }
        for (ch in s) if (ch.isLetterOrDigit()) sb.append(ch.lowercaseChar()) else flush()
        flush()
        return out
    }

    private fun stem(w: String): String = when {
        w.length > 4 && w.endsWith("ies") -> w.dropLast(3) + "y"
        w.length > 5 && w.endsWith("ing") -> w.dropLast(3)
        w.length > 4 && w.endsWith("ed") -> w.dropLast(2)
        w.length > 4 && w.endsWith("es") -> w.dropLast(2)
        w.length > 3 && w.endsWith("s") && !w.endsWith("ss") -> w.dropLast(1)
        else -> w
    }

    /** Splits text into passages of roughly [size] characters, preferring paragraph boundaries. */
    fun chunk(text: String, size: Int = 900, overlap: Int = 150): List<String> {
        val out = ArrayList<String>()
        val cur = StringBuilder()
        fun flush() { val t = cur.toString().trim(); if (t.isNotEmpty()) out.add(t); cur.setLength(0) }
        for (para in text.split('\n')) {
            val p = para.trim()
            if (p.isEmpty()) continue
            if (p.length > size) {
                flush()
                var i = 0
                while (i < p.length) {
                    val end = minOf(i + size, p.length)
                    out.add(p.substring(i, end))
                    if (end == p.length) break
                    i = end - overlap
                }
                continue
            }
            if (cur.length + p.length + 1 > size) {
                val tail = cur.toString().takeLast(overlap)
                flush()
                cur.append(tail).append('\n')
            }
            cur.append(p).append('\n')
        }
        flush()
        return out
    }

    /** Top [k] passages by BM25, at most [perSource] from any one source. */
    fun rank(passages: List<Passage>, query: String, k: Int, perSource: Int = 3): List<Passage> {
        if (passages.isEmpty()) return emptyList()
        val q = tokens(query).distinct()
        if (q.isEmpty()) return passages.take(k)
        val tf = passages.map { p -> HashMap<String, Int>().also { m -> tokens(p.text).forEach { t -> m[t] = (m[t] ?: 0) + 1 } } }
        val len = tf.map { it.values.sum() }
        val avg = (len.sum().toDouble() / passages.size).coerceAtLeast(1.0)
        val df = HashMap<String, Int>()
        for (m in tf) for (t in m.keys) df[t] = (df[t] ?: 0) + 1
        val n = passages.size
        val k1 = 1.5
        val b = 0.75
        val scored = passages.indices.map { i ->
            var s = 0.0
            for (t in q) {
                val f = tf[i][t] ?: continue
                val d = df[t] ?: 0
                val idf = ln(1.0 + (n - d + 0.5) / (d + 0.5))
                s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * len[i] / avg))
            }
            i to s
        }.filter { it.second > 0 }.sortedByDescending { it.second }
        val used = HashMap<Int, Int>()
        val out = ArrayList<Passage>()
        for ((i, _) in scored) {
            val p = passages[i]
            val c = used[p.src] ?: 0
            if (c >= perSource) continue
            used[p.src] = c + 1
            out.add(p)
            if (out.size >= k) break
        }
        return out
    }

    /** Numbers the sources in order of first use and builds the context block, within [maxChars]. */
    fun buildContext(ranked: List<Passage>, sources: List<Source>, maxChars: Int): Pair<String, List<Source>> {
        val order = ArrayList<Int>()
        val sb = StringBuilder()
        for (p in ranked) {
            if (p.src !in order) order.add(p.src)
            val n = order.indexOf(p.src) + 1
            val block = "[$n] ${sources[p.src].label}\n${p.text.trim()}\n\n"
            if (sb.length + block.length > maxChars) {
                if (sb.isEmpty()) sb.append(block.take(maxChars))
                break
            }
            sb.append(block)
        }
        return sb.toString().trim() to order.map { sources[it] }
    }
}
