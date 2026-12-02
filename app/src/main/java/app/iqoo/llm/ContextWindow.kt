package app.iqoo.llm

private const val GIB = 1L shl 30

internal fun autoContext(availableBytes: Long, modelBytes: Long, info: ModelInfo?, q8Kv: Boolean): Int {
    val trained = info?.context?.takeIf { it > 0 } ?: 8192
    val fp16 = info?.kvBytesPerToken?.takeIf { it > 0 } ?: 256L * 1024
    val bytesPerToken = if (q8Kv) fp16 / 2 else fp16
    val usable = (availableBytes - modelBytes - 5 * GIB / 2).coerceAtLeast(0)
    val estimate = usable / bytesPerToken.coerceAtLeast(1)
    val target = listOf(32768, 16384, 8192, 4096, 2048).firstOrNull {
        it.toLong() <= minOf(estimate, trained)
    } ?: 2048
    return minOf(target.toLong(), trained).toInt().coerceAtLeast(128)
}
