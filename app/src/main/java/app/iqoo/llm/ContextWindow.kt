package app.iqoo.llm

private const val GIB = 1L shl 30
internal const val MAX_CONTEXT_TOKENS = 65536
internal const val DEFAULT_REPLY_TOKENS = 4096
internal const val DEFAULT_REASONING_TOKENS = 8192
internal val contextChoices = listOf(2048, 4096, 8192, 16384, 32768, MAX_CONTEXT_TOKENS)
internal val replyChoices = listOf(256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
internal val reasoningChoices = listOf(1024, 2048, 4096, DEFAULT_REASONING_TOKENS, 16384)

internal fun kvBytesPerToken(info: ModelInfo?, q8Kv: Boolean): Long {
    val fp16 = info?.kvBytesPerToken?.takeIf { it > 0 } ?: 256L * 1024
    return if (q8Kv) fp16 * 34 / 64 else fp16
}

internal fun autoContext(availableBytes: Long, modelBytes: Long, info: ModelInfo?, q8Kv: Boolean,
                         replyTokens: Int, reasoningTokens: Int): Int {
    val trained = info?.context?.takeIf { it > 0 } ?: 8192
    val bytesPerToken = kvBytesPerToken(info, q8Kv)
    val usable = (availableBytes - modelBytes - 5 * GIB / 2).coerceAtLeast(0)
    val estimate = usable / bytesPerToken.coerceAtLeast(1)
    val ceiling = if (replyTokens + reasoningTokens > 24576) MAX_CONTEXT_TOKENS else 32768
    val target = contextChoices.lastOrNull {
        it <= ceiling && it.toLong() <= minOf(estimate, trained)
    } ?: 2048
    return minOf(target.toLong(), trained).toInt().coerceAtLeast(128)
}

internal data class PromptBudget(val preferred: Int, val maximum: Int)

/** The preferred budget leaves room to think and answer. Long user input can use the rest. */
internal fun promptBudget(context: Int, reply: Int, reasoning: Int, image: Boolean, retrieval: Boolean): PromptBudget {
    val media = if (image) minOf(768, context / 4) else 0
    val usable = context - media - 1
    val minInput = if (retrieval) usable / 3 else usable / 4
    val reserve = minOf(reply + reasoning + 16, usable - minInput)
    val minimumReply = minOf(reply, maxOf(32, usable / 8))
    return PromptBudget(usable - reserve, usable - minimumReply)
}

internal class BuiltPrompt(val value: FormattedPrompt, val fits: Boolean)

/** Encode complete exchanges once, including when retrying a search with shorter excerpts. */
internal class PromptHistory(history: List<Msg>, systemPrompt: String) {
    private val system = systemPrompt.takeIf { it.isNotBlank() }?.toByteArray()
    private val turns = buildList {
        for (i in 0 until history.lastIndex step 2) {
            val user = history[i]
            val reply = history[i + 1]
            if (user.role == "user" && reply.role == "assistant" && reply.content.isNotBlank()) {
                add(user.content.toByteArray())
                add(reply.content.toByteArray())
            }
        }
    }.toTypedArray()

    fun fit(text: String, thinking: Boolean, budget: Int, stopped: () -> Boolean): BuiltPrompt? {
        val last = text.toByteArray()
        return fitExchanges(turns.size / 2, budget) { skip ->
            if (stopped()) null else Llm.prepare(system, turns, skip * 2, last, thinking)
        }
    }
}

/**
 * Most prompts fit immediately or after dropping one exchange. For a long history,
 * search suffixes by whole turns. Each probe replaces the staged native tokens,
 * so the final probe must always be the one that generate will consume.
 */
internal inline fun fitExchanges(count: Int, budget: Int, prepare: (Int) -> FormattedPrompt?): BuiltPrompt? {
    var first = 0
    var last = count
    var skip = 0
    while (true) {
        val prompt = prepare(skip) ?: return null
        val fits = prompt.tokens in 1..budget
        if (fits) last = skip else first = skip + 1
        if (skip == first || first > last) return BuiltPrompt(prompt, fits)
        skip = when {
            skip == 0 -> 1
            skip == 1 && !fits -> last
            else -> (first + last) ushr 1
        }
    }
}
