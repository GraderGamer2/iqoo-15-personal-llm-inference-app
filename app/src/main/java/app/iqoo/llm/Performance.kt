package app.iqoo.llm

enum class NpuPowerProfile(val id: Int, val label: String, val description: String) {
    BURST(0, "Burst", "Highest clock targets for short runs. Uses the most power."),
    SUSTAINED_HIGH(1, "Sustained high", "High performance with dynamic clock scaling for longer runs."),
    BALANCED(2, "Balanced", "Lower clock targets to reduce heat and battery use."),
}

internal data class BackendChoice(val backend: Backend, val sessions: Int = 0) {
    val label get() = if (sessions > 1) "${backend.label} · $sessions sessions" else backend.label
}

internal data class BenchmarkTiming(
    val promptTokens: Int, val promptTps: Float, val decodeTokens: Int, val decodeTps: Float,
) {
    val seconds get() = promptTokens / promptTps + decodeTokens / decodeTps
}

internal data class BenchmarkRow(val choice: BackendChoice, val timing: BenchmarkTiming?, val unavailable: String = "")

/** Leaves room within the DSP mapping window for model buffers, KV, and compute scratch. */
internal fun automaticNpuSessions(modelBytes: Long, context: Int, kvBytesPerToken: Long): Int {
    val window = 3L shl 30
    val size = modelBytes + (kvBytesPerToken.coerceAtLeast(0) * context) + (256L shl 20)
    return (1..2).firstOrNull { size <= window * it } ?: 3
}

internal fun backendChoices(backend: Backend, sessions: Int, measured: BackendChoice? = null): List<BackendChoice> {
    val choices = backend.candidates().flatMap {
        if (it == Backend.NPU) (sessions.coerceIn(1, 3) downTo 1).map { count -> BackendChoice(it, count) }
        else listOf(BackendChoice(it))
    }
    return if (backend == Backend.AUTO && measured in choices) listOfNotNull(measured) + choices.filterNot { it == measured }
    else choices
}
