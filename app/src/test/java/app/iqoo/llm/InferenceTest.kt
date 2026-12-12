package app.iqoo.llm

import org.junit.Assert.*
import org.junit.Test
import kotlin.random.Random

class InferenceTest {
    private fun prompt(tokens: Int, prefix: String = "") =
        FormattedPrompt(tokens, prefix, "<think>", listOf("</think>"))

    @Test fun closedReasoningPublishesOnlyTransitions() {
        val stream = ReplyStream(prompt(1, "<think>"))
        assertTrue(stream.preview(false)!!.thinking)
        repeat(4096) {
            stream.add("word ")
            assertNull(stream.preview(false))
        }
        val full = stream.preview(true)!!.reasoning
        assertEquals("word ".repeat(4096).trim(), full)
        assertEquals("", stream.preview(false)!!.reasoning)
        stream.add("</thi")
        assertNull(stream.preview(false))
        stream.add("nk>Visible")
        val first = stream.preview(false)!!
        assertFalse(first.thinking)
        assertEquals(full, first.reasoning)
        stream.add(" answer")
        assertSame(first.reasoning, stream.preview(false)!!.reasoning)
        stream.finish()
        assertEquals(Msg("assistant", "Visible answer", "Sources", full), stream.message("Sources"))
    }

    @Test fun preservesRetryAndClosingOnlyResponses() {
        val stream = ReplyStream(prior = "First pass")
        stream.add("abc")
        stream.preview(true)
        stream.add("</think>xyz")
        stream.finish()
        assertEquals("First pass\n\nabc", stream.message().reasoning)
        assertEquals("xyz", stream.message().content)
    }

    @Test fun hiddenOrStoppedThoughtCanBeSaved() {
        val stream = ReplyStream()
        stream.add("<think>part")
        assertTrue(stream.preview(false)!!.thinking)
        stream.add("ial")
        stream.finish()
        assertEquals(Msg("assistant", "", reasoning = "partial"), stream.message())
    }

    @Test fun arbitraryUtf8SplitsPreserveCodeAndReasoning() {
        val answer = "Å 🌏 中文 \u0060</think>\u0060"
        val raw = "<think>🤔</think>$answer".toByteArray()
        for (step in 1..raw.size) {
            val stream = ReplyStream()
            val sink = Utf8Stream(stream::add)
            for (start in raw.indices step step) {
                val length = minOf(raw.size - start, step)
                val buffer = ByteArray(step + 8) { 65 }
                raw.copyInto(buffer, 0, start, start + length)
                sink.onToken(buffer, length)
            }
            sink.flush()
            stream.finish()
            assertEquals(Msg("assistant", answer, reasoning = "🤔"), stream.message())
        }
    }

    @Test fun correctSuffixIsAlwaysTheLastNativeProbe() {
        for (count in 0..128) {
            for (required in 0..count + 1) {
                var last = -1
                var probes = 0
                val result = fitExchanges(count, 500) { skipped ->
                    last = skipped
                    probes++
                    prompt(500 + required - skipped)
                }!!
                assertEquals(minOf(required, count), last)
                assertEquals(required <= count, result.fits)
                assertEquals(500 + required - last, result.value.tokens)
                assertTrue(probes <= 11)
            }
        }
        assertNull(fitExchanges(100, 10) { if (it == 0) prompt(11) else null })
    }

    @Test fun stableRankingMatchesFullSortWithTiesAndSourceLimits() {
        val random = Random(42)
        repeat(100) {
            val passages = List(120) { index ->
                val text = "query ".repeat(random.nextInt(1, 8)) + "fill ".repeat(random.nextInt(5))
                Passage(index % 7, text, if (index % 3 == 0) Rag.index(text) else null)
            }
            val avg = passages.map { Rag.index(it.text).length }.average()
            val ranked = passages.sortedByDescending {
                val terms = Rag.index(it.text)
                val f = terms.counts.getValue("query")
                f * 2.5 / (f + 1.5 * (0.25 + 0.75 * terms.length / avg))
            }
            val cap = random.nextInt(1, 5)
            val limit = random.nextInt(1, 9)
            val used = IntArray(7)
            val expected = ranked.filter { ++used[it.src] <= cap }.take(limit)
            assertEquals(expected, Rag.rank(passages, "query", limit, cap))
            assertTrue(Rag.rank(passages, "missing", limit).isEmpty())
        }
    }

    @Test fun preserveBackendOrderAndRetryPaths() {
        val choices = backendChoices(Backend.AUTO, 3)
        assertEquals(listOf(3, 2, 1, 0, 0), choices.map { it.sessions })
        assertEquals(Backend.GPU, backendChoices(Backend.AUTO, 3, choices[3]).first().backend)
        assertEquals(listOf(Backend.CPU), backendChoices(Backend.CPU, 3, choices[3]).map { it.backend })
    }

    @Test fun markdownSettledBlocksAreReusable() {
        val parser = Markdown.Streaming()
        val start = ("# Heading\n\n" + "Long **formatted** paragraph. ".repeat(50) + "\n\nNext\n\nTail")
        val first = parser.parse(start)
        val grown = parser.parse(start + " extended")
        assertSame(first.first(), grown.first())
        assertEquals(Markdown.parse(start + " extended"), grown)
        assertEquals(Markdown.parse("Replacement"), parser.parse("Replacement"))
    }
}
