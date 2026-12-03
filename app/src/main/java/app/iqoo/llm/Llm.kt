package app.iqoo.llm

/** Read only the stated byte count during the callback. A character may span calls. */
fun interface TokenSink { fun onToken(utf8: ByteArray, length: Int): Boolean }

enum class Backend(val id: Int, val label: String) {
    AUTO(-1, "Auto"), NPU(2, "NPU"), GPU(1, "GPU"), CPU(0, "CPU");

    fun candidates(): List<Backend> = when (this) {
        AUTO, NPU -> listOf(NPU, GPU, CPU)
        GPU -> listOf(GPU, CPU)
        CPU -> listOf(CPU)
    }
}

data class Device(val backend: Backend, val name: String, val description: String)

data class ModelInfo(val name: String, val architecture: String, val context: Long, val kvBytesPerToken: Long,
                     val splitCount: Int)

data class FormattedPrompt(val text: String, val assistantPrefix: String, val thinkingStart: String,
                           val thinkingEnds: List<String>)

data class Stats(
    val promptTokens: Int, val promptTps: Float,
    val generatedTokens: Int, val generatedTps: Float,
    val contextUsed: Int, val reusedTokens: Int,
    val visionOnGpu: Boolean,
)

internal const val REPLY_LIMIT = 1
internal const val CONTEXT_LIMIT = 2

/** Thin, log-free wrapper over the native llama.cpp bridge. Not thread-safe except [stop]. */
object Llm {
    init { System.loadLibrary("iqoo_llm") }

    // ---- native ----
    private external fun nativeInit(libDir: ByteArray): Int
    private external fun nativeDevices(): ByteArray
    private external fun nativeLoad(path: ByteArray, backend: Int, nCtx: Int, nThreads: Int, nBatch: Int,
                                    flashAttn: Boolean, kvType: Int, useMmap: Boolean, sessions: Int,
                                    automaticContext: Boolean, npuPowerProfile: Int): Int
    private external fun nativeUnload()
    private external fun nativeStop(stop: Boolean)
    private external fun nativeContextSize(): Int
    private external fun nativeReset()
    private external fun nativeSetSampling(temp: Float, topK: Int, topP: Float, minP: Float,
                                           repeat: Float, repeatLastN: Int, seed: Int)
    private external fun nativeApplyTemplate(roles: Array<ByteArray>, contents: Array<ByteArray>, thinking: Boolean): Array<ByteArray>?
    private external fun nativeCountTokens(text: ByteArray): Int
    private external fun nativeGgufInfo(path: ByteArray): ByteArray?
    private external fun nativeStats(): FloatArray
    private external fun nativeBenchmark(npuPowerProfile: Int): FloatArray?
    private external fun nativeLoadProjector(path: ByteArray, threads: Int): Boolean
    private external fun nativeGenerate(prompt: ByteArray, maxReply: Int, maxReasoning: Int, sink: TokenSink,
                                        pixels: ByteArray?, width: Int, height: Int, npuPowerProfile: Int): Int

    // ---- API ----
    /** Call once at startup with context.applicationInfo.nativeLibraryDir. */
    fun init(nativeLibDir: String) = nativeInit(nativeLibDir.toByteArray())

    fun devices(): List<Device> = String(nativeDevices()).lineSequence().mapNotNull { line ->
        val fields = line.split('|', limit = 3)
        if (fields.size != 3) return@mapNotNull null
        val backend = Backend.entries.firstOrNull { it.id.toString() == fields[0] } ?: return@mapNotNull null
        Device(backend, fields[1], fields[2])
    }.toList()

    /** 0 = ok; -1 model failed to load; -2 context failed; -3 no GPU device; -4 no NPU device. */
    internal fun load(path: String, choice: BackendChoice, nCtx: Int, options: Settings, automaticContext: Boolean): Int =
        nativeLoad(path.toByteArray(), choice.backend.id, nCtx, options.threads, minOf(options.batch, nCtx),
            options.flashAttn, if (options.q8Kv) 1 else 0, options.mmap, choice.sessions, automaticContext,
            options.npuPowerProfile.id)

    fun unload() = nativeUnload()
    fun stop() = nativeStop(true)
    fun clearStop() = nativeStop(false)
    fun contextSize() = nativeContextSize()
    fun resetContext() = nativeReset()

    fun setSampling(temp: Float, topK: Int, topP: Float, minP: Float, repeat: Float, repeatLastN: Int, seed: Int = -1) =
        nativeSetSampling(temp, topK, topP, minP, repeat, repeatLastN, seed)

    /** Formats chat messages with the model's own template. Null if the model has no usable template. */
    fun applyTemplate(messages: List<Pair<String, String>>, thinking: Boolean): FormattedPrompt? {
        val out = nativeApplyTemplate(
            Array(messages.size) { messages[it].first.toByteArray() },
            Array(messages.size) { messages[it].second.toByteArray() },
            thinking,
        ) ?: return null
        return FormattedPrompt(String(out[0]), String(out[1]), String(out[2]), out.drop(3).map { String(it) })
    }

    fun countTokens(text: String) = nativeCountTokens(text.toByteArray())

    /** Read metadata without mapping model weights. */
    fun ggufInfo(path: String): ModelInfo? {
        val l = String(nativeGgufInfo(path.toByteArray()) ?: return null).split('\n')
        if (l.size != 5) return null
        return ModelInfo(l[0], l[1], l[2].toLongOrNull() ?: 0, l[3].toLongOrNull() ?: 0,
            l[4].toIntOrNull() ?: 0)
    }

    fun stats(): Stats = nativeStats().let {
        Stats(it[0].toInt(), it[1], it[2].toInt(), it[3], it[4].toInt(), it[5].toInt(), it[6] != 0f)
    }
    internal fun benchmark(profile: NpuPowerProfile): BenchmarkTiming? = nativeBenchmark(profile.id)?.let {
        BenchmarkTiming(it[0].toInt(), it[1], it[2].toInt(), it[3])
    }
    fun loadProjector(path: String, threads: Int) = nativeLoadProjector(path.toByteArray(), threads)

    /** Shares KV for matching prefixes. Returns the stop reason, or a negative error. */
    internal fun generate(prompt: String, maxReply: Int, maxReasoning: Int, sink: TokenSink, profile: NpuPowerProfile,
                          image: ChatImage? = null): Int =
        nativeGenerate(prompt.toByteArray(), maxReply, maxReasoning, sink,
            image?.rgb, image?.width ?: 0, image?.height ?: 0, profile.id)
}
