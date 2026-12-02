package app.iqoo.llm

/** Splits model output even when a delimiter is broken across several tokens. */
internal class ReplyStream(prompt: FormattedPrompt? = null) {
    private enum class Action { START, END, FINAL, HIDE, FENCE, INLINE }
    private data class Marker(val text: String, val action: Action)

    private val answer = StringBuilder()
    private val reasoning = StringBuilder()
    private val pending = StringBuilder()
    private val fence = Marker("```", Action.FENCE)
    private val fenceOnly = listOf(fence)
    private val tick = Marker("`", Action.INLINE)
    private val tickOnly = listOf(tick)
    private val markers = buildList {
        val analysis = "<|channel|>analysis<|message|>"
        val final = "<|channel|>final<|message|>"
        add(Marker("<|start|>assistant$analysis", Action.START))
        add(Marker("<|start|>assistant$final", Action.FINAL))
        add(Marker(analysis, Action.START))
        add(Marker(final, Action.FINAL))
        add(Marker("<|end|>", Action.HIDE))
        add(fence)
        add(tick)
        (listOf("<think>", "<analysis>") + listOfNotNull(prompt?.thinkingStart))
            .filter { it.isNotEmpty() }.distinct().forEach { add(Marker(it, Action.START)) }
        (listOf("</think>", "</analysis>") + prompt?.thinkingEnds.orEmpty())
            .filter { it.isNotEmpty() }.distinct().forEach { add(Marker(it, Action.END)) }
    }.sortedByDescending { it.text.length }
    private val markersByStart = markers.groupBy { it.text.first() }
    private val reasoningMarkersByStart = markers.filter { it.action != Action.FENCE && it.action != Action.INLINE }
        .groupBy { it.text.first() }
    private var inReasoning = false
    private var sawBoundary = false
    private var inFence = false
    private var inCode = false
    private var finished = false
    val thinking get() = inReasoning && !finished
    val textLength get() = answer.length + reasoning.length

    init {
        val prefix = prompt?.assistantPrefix.orEmpty()
        val lastTransition = markers.filter { it.action in listOf(Action.START, Action.END, Action.FINAL) }
            .maxByOrNull { prefix.lastIndexOf(it.text) }
        sawBoundary = lastTransition != null && prefix.contains(lastTransition.text)
        inReasoning = sawBoundary && lastTransition?.action == Action.START
    }

    fun add(piece: String) {
        pending.append(piece)
        drain(false)
    }

    fun finish() {
        drain(true)
        finished = true
    }

    fun message(extra: String = "") = Msg(
        "assistant", answer.toString().let { if (finished) it.trimEnd() else it },
        extra, reasoning.toString().trim(), thinking = thinking,
    )

    private fun drain(atEnd: Boolean) {
        var pos = 0
        while (pos < pending.length) {
            val char = pending[pos]
            val candidates = when {
                inReasoning -> reasoningMarkersByStart[char]
                inFence -> if (char == '`') fenceOnly else null
                inCode -> if (char == '`') tickOnly else null
                else -> markersByStart[char]
            }
            val remaining = pending.length - pos
            val marker = candidates?.firstOrNull { m -> matches(m.text, pos, minOf(remaining, m.text.length)) }
            if (marker == null) {
                output().append(char)
                pos++
                continue
            }
            if (marker.text.length > remaining) {
                // Keep an incomplete delimiter out of the bubble while streaming.
                if (atEnd && (remaining < 3 || marker.action == Action.FENCE))
                    output().append(pending, pos, pending.length)
                if (atEnd) pos = pending.length
                break
            }
            when (marker.action) {
                Action.FENCE -> {
                    output().append(marker.text)
                    inFence = !inFence
                }
                Action.INLINE -> {
                    output().append(marker.text)
                    inCode = !inCode
                }
                Action.START -> { sawBoundary = true; inReasoning = true }
                Action.END -> {
                    // Older chats may hold only a closing tag because the template opened it.
                    if (!sawBoundary && reasoning.isEmpty()) {
                        reasoning.append(answer)
                        answer.clear()
                    }
                    sawBoundary = true
                    inReasoning = false
                }
                Action.FINAL -> { sawBoundary = true; inReasoning = false }
                Action.HIDE -> Unit
            }
            pos += marker.text.length
        }
        pending.delete(0, pos)
    }

    private fun output() = if (inReasoning) reasoning else answer

    private fun matches(marker: String, start: Int, count: Int): Boolean {
        for (i in 0 until count) if (pending[start + i] != marker[i]) return false
        return true
    }
}
