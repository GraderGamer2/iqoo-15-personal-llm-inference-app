package app.iqoo.llm

import kotlin.math.ln

internal class Source(val label: String, val url: String = "")
internal class Passage(val src: Int, val text: String, val terms: Rag.Terms? = null)

/** Chunking plus BM25 keyword ranking. Pure Kotlin, no models, no network. */
internal object Rag {
    data class Terms(val length: Int, val counts: Map<String, Int>)
    private val stop = setOf(
        "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had", "her", "was", "one", "our",
        "out", "has", "have", "that", "this", "with", "from", "they", "will", "what", "when", "which", "who",
        "how", "why", "does", "did", "its", "into", "than", "then", "them", "there", "their", "about", "would",
        "could", "should", "been", "were", "your", "also", "more", "some", "such", "only", "other",
    )

    private fun forEachToken(s: String, emit: (String) -> Unit) {
        val sb = StringBuilder()
        fun flush() {
            if (sb.length >= 2) {
                val w = stem(sb.toString())
                if (w.length >= 2 && w !in stop) emit(w)
            }
            sb.setLength(0)
        }
        for (ch in s) if (ch.isLetterOrDigit()) sb.append(ch.lowercaseChar()) else flush()
        flush()
    }

    fun index(s: String, query: Set<String>? = null): Terms {
        var length = 0
        val counts = HashMap<String, Int>()
        forEachToken(s) { token ->
            length++
            if (query == null || token in query) counts[token] = (counts[token] ?: 0) + 1
        }
        return Terms(length, counts)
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
        for (para in text.splitToSequence('\n')) {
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
                val tail = cur.substring((cur.length - overlap).coerceAtLeast(0))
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
        if (passages.isEmpty() || k <= 0 || perSource <= 0) return emptyList()
        val q = LinkedHashSet<String>()
        forEachToken(query) { q.add(it) }
        if (q.isEmpty()) return passages.take(k)

        val words = q.toTypedArray()
        val frequencies = IntArray(words.size)
        // A pasted document can itself be the query. Bound that case by the smaller vocabulary.
        val positions = if (words.size > 32) words.withIndex().associate { it.value to it.index } else null
        var length = 0L
        val terms = passages.map { passage ->
            val profile = passage.terms ?: index(passage.text, q)
            length += profile.length
            // A cached passage can have hundreds of words, but the query usually has only a few.
            if (positions == null || words.size <= profile.counts.size) {
                for (i in words.indices) if (words[i] in profile.counts) frequencies[i]++
            } else {
                for (word in profile.counts.keys) positions[word]?.let { frequencies[it]++ }
            }
            profile
        }
        val n = passages.size
        val avg = (length.toDouble() / n).coerceAtLeast(1.0)
        val idf = words.indices.mapNotNull { i ->
            val d = frequencies[i]
            if (d == 0) null else words[i] to ln(1.0 + (n - d + 0.5) / (d + 0.5))
        }
        if (idf.isEmpty()) return emptyList()

        // k is at most eight in Settings. Keep a stable, bounded ranking, replacing
        // the worst hit from the same source if that source is already at its cap.
        val limit = minOf(k, n)
        val hits = ArrayList<Passage>(limit)
        val scores = DoubleArray(limit)
        for (i in passages.indices) {
            val profile = terms[i]
            val normalization = 1.5 * (0.25 + 0.75 * profile.length / avg)
            var score = 0.0
            for ((token, weight) in idf) {
                val f = profile.counts[token] ?: continue
                score += weight * (f * 2.5) / (f + normalization)
            }
            if (score <= 0 || (hits.size == limit && score <= scores.last())) continue
            val candidate = passages[i]
            var sameSource = 0
            var end = minOf(hits.size, limit - 1)
            for (j in hits.indices) {
                if (hits[j].src == candidate.src && ++sameSource == perSource) {
                    end = j
                    break
                }
            }
            if (end < hits.size && score <= scores[end]) continue
            if (end == hits.size) hits.add(candidate)
            var at = end
            while (at > 0 && scores[at - 1] < score) {
                hits[at] = hits[at - 1]
                scores[at] = scores[at - 1]
                at--
            }
            scores[at] = score
            hits[at] = candidate
        }
        return hits
    }

    /** Numbers the sources in order of first use and builds the context block, within [maxChars]. */
    fun buildContext(ranked: List<Passage>, sources: List<Source>, maxChars: Int): Pair<String, List<Source>> {
        val order = ArrayList<Int>()
        val sb = StringBuilder()
        for (p in ranked) {
            val text = p.text.trim()
            if (text.isEmpty()) continue
            val existing = order.indexOf(p.src)
            val n = if (existing >= 0) existing + 1 else order.size + 1
            val heading = "[$n] ${sources[p.src].label}\n"
            val room = maxChars - sb.length - heading.length - 2
            if (room <= 0 || (text.length > room && sb.isNotEmpty())) break
            if (existing < 0) order.add(p.src)
            sb.append(heading).append(text, 0, minOf(room, text.length)).append("\n\n")
        }
        return sb.toString().trim() to order.map { sources[it] }
    }
}
