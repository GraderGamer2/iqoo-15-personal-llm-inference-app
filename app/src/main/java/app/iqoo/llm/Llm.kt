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

data class FormattedPrompt(val tokens: Int, val assistantPrefix: String, val thinkingStart: String,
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
    private external fun nativeSetSampling(temp: Float, topK: Int, topP: Float, minP: Float,
                                           repeat: Float, repeatLastN: Int, seed: Int)
    private external fun nativePrepare(system: ByteArray?, turns: Array<ByteArray>, first: Int,
                                       last: ByteArray, thinking: Boolean): Array<ByteArray>?
    private external fun nativeGgufInfo(path: ByteArray): ByteArray?
    private external fun nativeStats(): FloatArray
    private external fun nativeBenchmark(npuPowerProfile: Int): FloatArray?
    private external fun nativeLoadProjector(path: ByteArray, threads: Int): Boolean
    private external fun nativeGenerate(maxReply: Int, maxReasoning: Int, sink: TokenSink,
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

    fun setSampling(temp: Float, topK: Int, topP: Float, minP: Float, repeat: Float, repeatLastN: Int, seed: Int = -1) =
        nativeSetSampling(temp, topK, topP, minP, repeat, repeatLastN, seed)

    /** A successful call stages the exact rendered prompt and tokens for the next generate call. */
    internal fun prepare(system: ByteArray?, turns: Array<ByteArray>, first: Int, last: ByteArray,
                         thinking: Boolean): FormattedPrompt? {
        val fields = nativePrepare(system, turns, first, last, thinking) ?: return null
        return FormattedPrompt(String(fields[0]).toInt(), String(fields[1]), String(fields[2]),
            List(fields.size - 3) { String(fields[it + 3]) })
    }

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
    internal fun generate(maxReply: Int, maxReasoning: Int, sink: TokenSink, profile: NpuPowerProfile,
                          image: ChatImage? = null): Int =
        nativeGenerate(maxReply, maxReasoning, sink,
            image?.rgb, image?.width ?: 0, image?.height ?: 0, profile.id)
}
