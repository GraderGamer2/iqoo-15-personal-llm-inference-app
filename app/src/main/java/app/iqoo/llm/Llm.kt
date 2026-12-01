package app.iqoo.llm

/** Receives generated text as raw UTF-8 bytes (a character can be split across tokens). Return false to stop. */
fun interface TokenSink { fun onToken(utf8: ByteArray): Boolean }

enum class Backend(val id: Int) { CPU(0), GPU(1), NPU(2) }

data class Stats(
    val promptTokens: Int, val promptTps: Float,
    val generatedTokens: Int, val generatedTps: Float,
    val contextUsed: Int,
)

/** Thin, log-free wrapper over the native llama.cpp bridge. Not thread-safe except [stop]. */
object Llm {
    init { System.loadLibrary("iqoo_llm") }

    // ---- native ----
    private external fun nativeInit(libDir: ByteArray): Boolean
    private external fun nativeDevices(): ByteArray
    private external fun nativeLoad(path: ByteArray, backend: Int, nCtx: Int, nThreads: Int, nBatch: Int,
                                    flashAttn: Boolean, kvType: Int, useMmap: Boolean): Int
    private external fun nativeUnload()
    private external fun nativeStop()
    private external fun nativeContextSize(): Int
    private external fun nativeReset()
    private external fun nativeSetSampling(temp: Float, topK: Int, topP: Float, minP: Float,
                                           repeat: Float, repeatLastN: Int, seed: Int)
    private external fun nativeApplyTemplate(roles: Array<ByteArray>, contents: Array<ByteArray>, thinking: Boolean): ByteArray?
    private external fun nativeCountTokens(text: ByteArray): Int
    private external fun nativeGgufInfo(path: ByteArray): ByteArray?
    private external fun nativeStats(): FloatArray
    private external fun nativeGenerate(prompt: ByteArray, maxTokens: Int, sink: TokenSink): Int

    // ---- API ----
    /** Call once at startup with context.applicationInfo.nativeLibraryDir. */
    fun init(nativeLibDir: String) = nativeInit(nativeLibDir.toByteArray())

    /** Accelerators the native build can see, e.g. "HTP0", "GPUOpenCL", "CPU". */
    fun devices(): List<String> = String(nativeDevices()).lines().filter { it.isNotBlank() }

    /** 0 = ok; -1 model failed to load; -2 context failed; -3 no GPU device; -4 no NPU device. */
    fun load(path: String, backend: Backend, nCtx: Int, nThreads: Int, nBatch: Int,
             flashAttn: Boolean, q8KvCache: Boolean, useMmap: Boolean): Int =
        nativeLoad(path.toByteArray(), backend.id, nCtx, nThreads, nBatch, flashAttn, if (q8KvCache) 1 else 0, useMmap)

    fun unload() = nativeUnload()
    fun stop() = nativeStop()
    fun contextSize() = nativeContextSize()
    fun resetContext() = nativeReset()

    fun setSampling(temp: Float, topK: Int, topP: Float, minP: Float, repeat: Float, repeatLastN: Int, seed: Int = -1) =
        nativeSetSampling(temp, topK, topP, minP, repeat, repeatLastN, seed)

    /** Formats chat messages with the model's own template. Null if the model has no usable template. */
    fun applyTemplate(messages: List<Pair<String, String>>, thinking: Boolean = false): String? {
        val out = nativeApplyTemplate(
            Array(messages.size) { messages[it].first.toByteArray() },
            Array(messages.size) { messages[it].second.toByteArray() },
            thinking,
        ) ?: return null
        return String(out)
    }

    fun countTokens(text: String) = nativeCountTokens(text.toByteArray())

    /** Triple(name, architecture, trainedContextLength) read from the GGUF header, no model load. */
    fun ggufInfo(path: String): Triple<String, String, Long>? {
        val l = String(nativeGgufInfo(path.toByteArray()) ?: return null).split('\n')
        return Triple(l.getOrElse(0) { "" }, l.getOrElse(1) { "" }, l.getOrElse(2) { "0" }.toLongOrNull() ?: 0L)
    }

    fun stats(): Stats = nativeStats().let { Stats(it[0].toInt(), it[1], it[2].toInt(), it[3], it[4].toInt()) }

    /** Runs a full templated prompt; reuses the KV cache for any shared prefix. Returns tokens generated, or a negative error. */
    fun generate(prompt: String, maxTokens: Int, sink: TokenSink): Int = nativeGenerate(prompt.toByteArray(), maxTokens, sink)
}
