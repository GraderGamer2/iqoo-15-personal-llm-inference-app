package app.iqoo.llm

/** Splits model output even when a delimiter is broken across several tokens. */
internal class ReplyStream(prompt: FormattedPrompt? = null, private val prior: String = "") {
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
    private var cachedAnswer = ""
    private var cachedReasoning = prior
    private var cachedReasoningLength = 0
    private var previewAnswerSize = -1
    private var previewReasoningSize = -1
    private var previewThinking = false
    val thinking get() = inReasoning && !finished
    val textLength get() = answer.length + reasoning.length

    init {
        val prefix = prompt?.assistantPrefix.orEmpty()
        val lastTransition = markers.filter { it.action == Action.START || it.action == Action.END || it.action == Action.FINAL }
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

    /** A collapsed, growing thought needs just its header. Keep the full buffers for
     * expansion, the transition to the answer, and the final saved message. */
    fun preview(expanded: Boolean): Msg? {
        val visibleThought = if (expanded || !thinking) reasoning.length else -1
        if (previewThinking == thinking && previewReasoningSize == visibleThought &&
            previewAnswerSize == answer.length) return null
        previewThinking = thinking
        previewReasoningSize = visibleThought
        previewAnswerSize = answer.length
        return snapshot("", visibleThought >= 0)
    }

    fun message(extra: String = "") = snapshot(extra, true)

    private fun snapshot(extra: String, showThought: Boolean): Msg {
        if (cachedAnswer.length != answer.length) cachedAnswer = answer.toString()
        if (showThought && cachedReasoningLength != reasoning.length) {
            // Trim before making the snapshot to avoid copying the entire thought twice.
            var first = 0
            var end = reasoning.length
            while (first < end && reasoning[first].isWhitespace()) first++
            while (end > first && reasoning[end - 1].isWhitespace()) end--
            val text = reasoning.substring(first, end)
            cachedReasoning = when {
                prior.isEmpty() -> text
                text.isEmpty() -> prior
                else -> "$prior\n\n$text"
            }
            cachedReasoningLength = reasoning.length
        }
        return Msg("assistant", if (finished) cachedAnswer.trimEnd() else cachedAnswer,
            extra, if (showThought) cachedReasoning else "", thinking = thinking)
    }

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
                        cachedAnswer = ""
                        previewAnswerSize = -1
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
