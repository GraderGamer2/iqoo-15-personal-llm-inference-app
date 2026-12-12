// Lean llama.cpp <-> JNI bridge for the iQOO 15 build.
// No logging, no telemetry, no file or network access of its own.
// All strings cross the JNI boundary as UTF-8 byte arrays (JNI's own string
// encoding cannot carry emoji or other supplementary characters safely).
#include <jni.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "chat.h"
#include "log.h"
#include "reasoning-budget.h"
#include "mtmd.h"
#include "mtmd-helper.h"

namespace {

using VisionContext = std::unique_ptr<mtmd_context, decltype(&mtmd_free)>;

struct State {
    llama_model *            model = nullptr;
    llama_context *          ctx   = nullptr;
    const llama_vocab *      vocab = nullptr;
    llama_batch_ext *        batch = nullptr;
    ggml_threadpool_t        pool = nullptr;
    decltype(&ggml_threadpool_free) freePool = nullptr;
    common_chat_templates_ptr tmpls;
    VisionContext vision{nullptr, mtmd_free};
    std::string projectorPath;
    int projectorThreads = 0;
    bool visionOnGpu = false;
    std::vector<std::string> outputMarkers;
    std::string assistantPrefix;
    std::string thinkingStart;
    std::vector<std::string> thinkingEnds;
    bool harmony = false;
    std::string preparedPrompt;
    llama_tokens preparedTokens;
    std::vector<llama_token> cache;  // tokens currently held in the KV cache (sequence 0)
    int nBatch = 512;
    int nCtx   = 0;
    int ctxUsed = 0;
    int htpSessions = 0;
    int reusedTokens = 0;

    // sampling settings
    float    temp = 0.7f, topP = 0.95f, minP = 0.05f, repeat = 1.1f;
    int      topK = 40, repeatLastN = 64;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // last-run stats
    float promptTokens = 0, promptTps = 0, genTokens = 0, genTps = 0;
};

State g;
std::atomic<bool> g_stop{false};
bool htpReady = false;
ggml_backend_reg_t htpRegistry = nullptr;
bool (*htpSetSessionPower)(ggml_backend_reg_t, int, int) = nullptr;
void (*htpReleaseSessions)(ggml_backend_reg_t) = nullptr;

void noLog(ggml_log_level, const char *, void *) {}
bool abortCb(void *) { return g_stop.load(); }

int deviceBackend(ggml_backend_dev_t dev) {
    const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    if (std::strcmp(reg, "HTP") == 0) return 2;
    if (std::strcmp(reg, "OpenCL") == 0) return 1;
    return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ? 0 : -1;
}

ggml_backend_dev_t findDevice(int backend) {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; i++) {
        auto * dev = ggml_backend_dev_get(i);
        if (deviceBackend(dev) == backend) return dev;
    }
    return nullptr;
}

std::string toStr(JNIEnv * env, jbyteArray a) {
    if (!a) return {};
    jsize n = env->GetArrayLength(a);
    std::string s((size_t) n, '\0');
    if (n > 0) env->GetByteArrayRegion(a, 0, n, reinterpret_cast<jbyte *>(&s[0]));
    return s;
}

jbyteArray toBytes(JNIEnv * env, const std::string & s) {
    jbyteArray a = env->NewByteArray((jsize) s.size());
    if (a && !s.empty()) env->SetByteArrayRegion(a, 0, (jsize) s.size(), reinterpret_cast<const jbyte *>(s.data()));
    return a;
}

int64_t nowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

Sampler textSampler() {
    Sampler chain{llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free};
    if (g.repeat != 1.0f && g.repeatLastN != 0 && g.vocab) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(
            llama_vocab_n_tokens(g.vocab), g.repeatLastN, g.repeat, 0.0f, 0.0f));
    }
    if (g.temp <= 0.0f) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
        return chain;
    }
    if (g.topK > 0)    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(g.topK));
    if (g.topP < 1.0f) llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(g.topP, 1));
    if (g.minP > 0.0f) llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(g.minP, 1));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(g.temp));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(g.seed));
    return chain;
}

// Without an attached pool GGML creates disposable pthreads for each CPU graph,
// including CPU work in otherwise offloaded models. Use the same pool for both
// prefill and decode. Zero polling makes workers sleep as soon as a graph ends.
void attachCpuWorkers(int threads) {
    auto * dev = findDevice(0);
    if (!dev || threads < 1 || threads > GGML_MAX_N_THREADS) return;
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto create = reinterpret_cast<decltype(&ggml_threadpool_new)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new"));
    auto destroy = reinterpret_cast<decltype(&ggml_threadpool_free)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"));
    if (!create || !destroy || !ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool")) return;
    auto params = ggml_threadpool_params_default(threads);
    params.poll = 0;
    params.paused = true;
    if (auto * pool = create(&params)) {
        g.pool = pool;
        g.freePool = destroy;
        llama_attach_threadpool(g.ctx, pool, nullptr);
    }
}

void unloadAll() {
    if (g.batch) { llama_batch_ext_free(g.batch); g.batch = nullptr; }
    g.tmpls.reset();
    g.vision.reset();
    g.projectorPath.clear();
    g.projectorThreads = 0;
    g.visionOnGpu = false;
    g.outputMarkers.clear();
    g.assistantPrefix.clear();
    g.thinkingStart.clear();
    g.thinkingEnds.clear();
    g.harmony = false;
    g.preparedPrompt.clear();
    g.preparedTokens.clear();
    if (g.ctx)   { llama_free(g.ctx);            g.ctx   = nullptr; }
    if (g.pool)  { g.freePool(g.pool); g.pool = nullptr; g.freePool = nullptr; }
    if (g.model) { llama_model_free(g.model);    g.model = nullptr; }
    g.vocab = nullptr;
    g.cache.clear();
    g.nCtx = 0;
    g.ctxUsed = 0;
    g.htpSessions = 0;
    g.reusedTokens = 0;
    g.promptTokens = g.promptTps = g.genTokens = g.genTps = 0;
}

// The NPU's performance votes are scoped to native work, including all error and stop paths.
class HexagonWork {
    bool active_;
public:
    bool resumed;

    HexagonWork(int sessions, int powerProfile) :
        active_(sessions > 0 && htpReady),
        resumed(sessions == 0 || (active_ && htpSetSessionPower(htpRegistry, sessions, powerProfile))) {}

    HexagonWork(const HexagonWork &) = delete;
    HexagonWork & operator=(const HexagonWork &) = delete;

    bool idle() noexcept {
        if (!active_) return true;
        active_ = false;
        try {
            if (g.ctx) llama_synchronize(g.ctx);
            if (htpSetSessionPower(htpRegistry, 0, 0)) return true;
        } catch (const std::exception &) { }
        // A driver that cannot release its votes must not keep a live accelerator context.
        unloadAll();
        htpReleaseSessions(htpRegistry);
        htpReady = false;
        return false;
    }

    ~HexagonWork() { idle(); }
};

VisionContext openProjector(const std::string & path, int threads, ggml_backend_dev_t device) {
    VisionContext vision{nullptr, mtmd_free};
    auto params = mtmd_context_params_default();
    params.use_gpu = device != nullptr;
    params.device = device;
    params.n_threads = threads;
    params.warmup = false;
    try { vision.reset(mtmd_init_from_file(path.c_str(), g.model, params)); }
    catch (const std::exception &) { }
    if (vision && !mtmd_support_vision(vision.get())) vision.reset();
    return vision;
}

bool encodeImage(const mtmd_input_chunk * chunk) {
    if (mtmd_encode_chunk(g.vision.get(), chunk) == 0) return true;
    if (g_stop.load() || !g.visionOnGpu) return false;

    // Free the GPU projector before allocating its CPU fallback. Chunks own their inputs.
    g.vision.reset();
    g.visionOnGpu = false;
    g.vision = openProjector(g.projectorPath, g.projectorThreads, nullptr);
    return g.vision && !g_stop.load() && mtmd_encode_chunk(g.vision.get(), chunk) == 0;
}

int evalImagePrompt(const mtmd_input_chunks * chunks, llama_pos & position) {
    position = 0;
    const size_t count = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < count; ++i) {
        if (g_stop.load()) return -6;
        const auto * chunk = mtmd_input_chunks_get(chunks, i);
        int result;
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            result = mtmd_helper_eval_chunk_single(g.vision.get(), g.ctx, chunk, position, 0, g.nBatch,
                                                    i == count - 1, &position);
        } else {
            if (!encodeImage(chunk)) return g_stop.load() ? -6 : -10;
            if (g_stop.load()) return -6;
            result = mtmd_helper_decode_image_chunk(g.vision.get(), g.ctx, chunk, mtmd_get_output_embd(g.vision.get()),
                                                     position, 0, g.nBatch, &position, nullptr, nullptr);
        }
        if (result != 0) return g_stop.load() ? -6 : -7;
    }
    return 0;
}

void clearContext() {
    if (g.ctx) llama_memory_clear(llama_get_memory(g.ctx), false);
    g.cache.clear();
    g.preparedPrompt.clear();
    g.preparedTokens.clear();
    g.ctxUsed = g.reusedTokens = 0;
}

bool decodeBatch(const llama_token * tokens, size_t count, llama_pos first, bool logits) {
    llama_batch_ext_clear(g.batch);
    for (size_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(g.batch, 0, tokens[i]);
        const llama_pos pos = first + (llama_pos) i;
        llama_batch_ext_set_pos(g.batch, index, &pos);
    }
    if (logits) llama_batch_ext_set_output_logits(g.batch, (int32_t) count - 1, true);
    return llama_process(g.ctx, LLAMA_PROCESS_TYPE_DECODE, g.batch) == 0;
}

jfloatArray floats(JNIEnv * env, const jfloat * values, jsize size) {
    jfloatArray result = env->NewFloatArray(size);
    if (result) env->SetFloatArrayRegion(result, 0, size, values);
    return result;
}

std::vector<llama_token> tokenize(const std::string & text, bool addSpecial) {
    std::vector<llama_token> toks(text.size() + 8);
    int32_t n = llama_tokenize(g.vocab, text.c_str(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), addSpecial, true);
    if (n < 0) {
        toks.resize((size_t) -n);
        n = llama_tokenize(g.vocab, text.c_str(), (int32_t) text.size(),
                           toks.data(), (int32_t) toks.size(), addSpecial, true);
    }
    toks.resize(n > 0 ? (size_t) n : 0);
    return toks;
}

bool addPromptBos(const std::string & text) {
    if (!llama_vocab_get_add_bos(g.vocab)) return false;
    const auto bos = llama_vocab_bos(g.vocab);
    const char * tag = bos == LLAMA_TOKEN_NULL ? nullptr : llama_vocab_get_text(g.vocab, bos);
    return !tag || !*tag || text.rfind(tag, 0) != 0;
}

bool hasTagToken(const std::string & tag) {
    const auto ids = tokenize(tag, false);
    return ids.size() == 1 && tag == llama_vocab_get_text(g.vocab, ids.front());
}

void updateReasoningFormat(const common_chat_params & prompt) {
    g.assistantPrefix = prompt.generation_prompt;
    g.thinkingStart = prompt.thinking_start_tag;
    g.thinkingEnds = prompt.thinking_end_tags;
    if (g.harmony) {
        g.thinkingStart = "<|channel|>analysis<|message|>";
        g.thinkingEnds = {"<|channel|>final<|message|>"};
    } else if (g.thinkingStart.empty() || g.thinkingEnds.empty()) {
        for (const auto & tags : {std::pair{"<think>", "</think>"}, std::pair{"<analysis>", "</analysis>"}}) {
            if (g.assistantPrefix.find(tags.first) == std::string::npos &&
                    !(hasTagToken(tags.first) && hasTagToken(tags.second))) continue;
            g.thinkingStart = tags.first;
            g.thinkingEnds = {tags.second};
            break;
        }
    }
    g.outputMarkers = {"<think>", "</think>", "<analysis>", "</analysis>",
        "<|start|>", "<|channel|>", "<|message|>", "<|end|>"};
    g.outputMarkers.push_back(g.thinkingStart);
    g.outputMarkers.insert(g.outputMarkers.end(), g.thinkingEnds.begin(), g.thinkingEnds.end());
}

struct GenerationLimits {
    int reply;
    int total;
    Sampler reasoning{nullptr, llama_sampler_free};
};

GenerationLimits makeLimits(int capacity, int requestedReply, int requestedReasoning) {
    const int reply = requestedReply > 0 ? std::min(capacity, requestedReply) : capacity;
    if (g.thinkingStart.empty() || g.thinkingEnds.empty()) return {reply, reply};

    auto start = tokenize(g.thinkingStart, false);
    std::vector<llama_tokens> ends;
    for (const auto & end : g.thinkingEnds) {
        auto ids = tokenize(end, false);
        if (!ids.empty()) ends.push_back(std::move(ids));
    }
    if (start.empty() || ends.empty()) return {reply, reply};

    const auto forced = g.harmony
        ? tokenize("<|end|><|start|>assistant<|channel|>final<|message|>", false)
        : ends.front();
    if (forced.empty()) return {reply, reply};
    const auto opening = g.assistantPrefix.rfind(g.thinkingStart);
    const bool alreadyThinking = opening != std::string::npos &&
        std::none_of(g.thinkingEnds.begin(), g.thinkingEnds.end(), [&](const auto & end) {
            return g.assistantPrefix.find(end, opening + g.thinkingStart.size()) != std::string::npos;
        });
    // Keep space for the delimiter and a visible reply even when a long prompt squeezes the window.
    const int bridgeTokens = (int) (start.size() + forced.size()) + 8;
    const int reservedReply = std::min(reply, std::max(128, capacity / 2));
    const int reasoning = std::clamp(requestedReasoning, 0, std::max(0, capacity - reservedReply - bridgeTokens));
    const int total = std::min(capacity, reply + reasoning + bridgeTokens);
    return {reply, total, Sampler{common_reasoning_budget_init(g.vocab, {start}, ends, forced, reasoning,
        alreadyThinking ? REASONING_BUDGET_COUNTING : REASONING_BUDGET_IDLE), llama_sampler_free}};
}

bool thinkingState(common_reasoning_budget_state state) {
    return state == REASONING_BUDGET_COUNTING || state == REASONING_BUDGET_WAITING_UTF8 ||
        state == REASONING_BUDGET_FORCING;
}

}  // namespace

extern "C" {

// ---- lifecycle -------------------------------------------------------------

JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeInit(JNIEnv * env, jobject, jbyteArray libDir) {
    const std::string dir = toStr(env, libDir);
    llama_log_set(noLog, nullptr);
    ggml_log_set(noLog, nullptr);
    common_log_set_verbosity_thold(-1);
    mtmd_helper_log_set(noLog, nullptr);

    // Register the CPU first. Optional vendor libraries never prevent the bridge from loading.
    if (!ggml_backend_load((dir + "/libggml-cpu.so").c_str()) || !findDevice(0)) return -1;
    llama_backend_init();
    ggml_backend_load((dir + "/libggml-opencl.so").c_str());

    // The SM8850 APK carries only v81. Some FastRPC versions fail the architecture query,
    // in which case upstream would otherwise try its default v73 skeleton.
    if (access((dir + "/libggml-htp-v81.so").c_str(), R_OK) != 0) return 1;
    setenv("GGML_HEXAGON_ARCH", "81", 1);
    // The pinned registry creates device handles here. FastRPC sessions open lazily on use.
    setenv("GGML_HEXAGON_DEVICES", "HTP0:0,HTP0:1,HTP0:2", 1);
    setenv("GGML_HEXAGON_LIBHTP_DIR", dir.c_str(), 1);
    setenv("ADSP_LIBRARY_PATH", dir.c_str(), 1);
    setenv("CDSP_LIBRARY_PATH", dir.c_str(), 1);

    // This uses the public library granted by Android's manifest/firmware.
    void * rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!rpc) return 2;
    htpRegistry = ggml_backend_load((dir + "/libggml-hexagon.so").c_str());
    dlclose(rpc);
    if (!htpRegistry || !findDevice(2)) return 3;
    htpSetSessionPower = reinterpret_cast<decltype(htpSetSessionPower)>(
        ggml_backend_reg_get_proc_address(htpRegistry, "ggml_backend_hexagon_set_session_power"));
    htpReleaseSessions = reinterpret_cast<decltype(htpReleaseSessions)>(
        ggml_backend_reg_get_proc_address(htpRegistry, "ggml_backend_hexagon_release_sessions"));
    if (!htpSetSessionPower || !htpReleaseSessions) return 4;
    htpReady = true;
    return 0;
}

// Lines of "backend id|name|description". Hexagon reports a GGML GPU type, so use its registry.
JNIEXPORT jbyteArray JNICALL Java_app_iqoo_llm_Llm_nativeDevices(JNIEnv * env, jobject) {
    std::string out;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const int backend = deviceBackend(d);
        if (backend < 0 || (backend == 2 && (!htpReady || d != findDevice(2)))) continue;
        out += std::to_string(backend);
        out += '|';
        out += ggml_backend_dev_name(d);
        out += '|';
        out += ggml_backend_dev_description(d);
        out += '\n';
    }
    return toBytes(env, out);
}

// backend: 0 = CPU, 1 = Adreno GPU (OpenCL), 2 = Hexagon NPU (HTP)
// -1 model failed, -2 context failed, -3 no GPU, -4 no NPU, -9 no weights offloaded.
JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeLoad(
        JNIEnv * env, jobject, jbyteArray path, jint backend, jint nCtx, jint nThreads,
        jint nBatch, jboolean flashAttn, jint kvType, jboolean useMmap, jint sessions,
        jboolean automaticContext, jint powerProfile) try {
    unloadAll();
    const std::string p = toStr(env, path);
    const int wanted = backend == 2 ? std::clamp((int) sessions, 1, 3) : 0;
    HexagonWork work(wanted, powerProfile);
    if (!work.resumed) return htpReady ? -11 : -4;

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = useMmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    std::vector<ggml_backend_dev_t> devs;
    if (backend == 2) {
        for (size_t i = 0; i < ggml_backend_dev_count() && (int) devs.size() < wanted; ++i) {
            auto * device = ggml_backend_dev_get(i);
            if (deviceBackend(device) != 2) continue;
            // Open sessions on demand, before reading weights, so driver rejection is cheap.
            try {
                auto * probe = ggml_backend_dev_init(device, nullptr);
                if (!probe) return -11;
                ggml_backend_free(probe);
            } catch (const std::exception &) { return -11; }
            devs.push_back(device);
        }
        if ((int) devs.size() != wanted) return -11;
    } else if (backend == 1) {
        auto * device = findDevice(1);
        if (!device) return -3;
        devs.push_back(device);
    }
    const bool accelerating = !devs.empty();
    devs.push_back(nullptr);
    mp.devices = devs.data();
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.n_gpu_layers = accelerating ? -1 : 0;
    mp.progress_callback = [](float, void *) { return !g_stop.load(); };

    g.model = llama_model_load_from_file(p.c_str(), mp);
    if (!g.model) return -1;
    if (accelerating) {
        const auto & tensors = llama_internal_get_tensor_map(g.model);
        const bool offloaded = std::all_of(devs.begin(), devs.end() - 1, [&](auto * device) {
            const auto buft = ggml_backend_dev_buffer_type(device);
            return std::any_of(tensors.begin(), tensors.end(), [buft](const auto & entry) {
                const auto * tensor = entry.second;
                return tensor->buffer && ggml_n_dims(tensor) > 1 &&
                    ggml_backend_buffer_get_type(tensor->buffer) == buft;
            });
        });
        if (!offloaded) { unloadAll(); return -9; }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) nCtx;
    cp.n_batch         = (uint32_t) nBatch;
    cp.n_ubatch        = (uint32_t) nBatch;
    cp.n_threads       = nThreads;
    cp.n_threads_batch = nThreads;
    cp.flash_attn_type = kvType == 1 ? LLAMA_FLASH_ATTN_TYPE_ENABLED
        : flashAttn ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = accelerating;
    cp.op_offload = accelerating;
    if (kvType == 1) { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }

    g.ctx = llama_init_from_model(g.model, cp);
    if (!g.ctx && automaticContext && cp.n_ubatch > 128 && !g_stop.load()) {
        cp.n_ubatch = std::max(128u, cp.n_ubatch / 2);
        g.ctx = llama_init_from_model(g.model, cp);
    }
    while (!g.ctx && automaticContext && cp.n_ctx > 2048 && !g_stop.load()) {
        cp.n_ctx = std::max(2048u, cp.n_ctx / 2);
        cp.n_batch = std::min(cp.n_ctx, cp.n_batch);
        cp.n_ubatch = std::min(cp.n_batch, cp.n_ubatch);
        g.ctx = llama_init_from_model(g.model, cp);
    }
    if (!g.ctx) { unloadAll(); return -2; }

    g.vocab  = llama_model_get_vocab(g.model);
    g.harmony = hasTagToken("<|channel|>") && hasTagToken("<|return|>") && hasTagToken("<|message|>");
    g.nBatch = (int) llama_n_batch(g.ctx);
    g.nCtx   = (int) llama_n_ctx(g.ctx);
    g.htpSessions = wanted;
    g.batch  = llama_batch_ext_init(g.ctx);
    if (!g.batch) { unloadAll(); return -2; }
    attachCpuWorkers(nThreads);
    llama_set_abort_callback(g.ctx, abortCb, nullptr);
    try { g.tmpls = common_chat_templates_init(g.model, ""); } catch (...) { g.tmpls.reset(); }
    return work.idle() ? 0 : -12;
} catch (const std::exception &) {
    unloadAll();
    return -2;
}

JNIEXPORT void JNICALL Java_app_iqoo_llm_Llm_nativeUnload(JNIEnv *, jobject) { unloadAll(); }
JNIEXPORT void JNICALL Java_app_iqoo_llm_Llm_nativeStop(JNIEnv *, jobject, jboolean stop) { g_stop = stop; }

JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeContextSize(JNIEnv *, jobject) { return g.nCtx; }

JNIEXPORT void JNICALL Java_app_iqoo_llm_Llm_nativeSetSampling(
        JNIEnv *, jobject, jfloat temp, jint topK, jfloat topP, jfloat minP,
        jfloat repeat, jint repeatLastN, jint seed) {
    g.temp = temp; g.topK = topK; g.topP = topP; g.minP = minP;
    g.repeat = repeat; g.repeatLastN = repeatLastN;
    g.seed = seed < 0 ? LLAMA_DEFAULT_SEED : (uint32_t) seed;
}

// ---- helpers for the app ----------------------------------------------------

// The single inference worker prepares and consumes one prompt at a time.
// Keep the formatted UTF-8 and tokens here. Only the count and delimiters cross back.
JNIEXPORT jobjectArray JNICALL Java_app_iqoo_llm_Llm_nativePrepare(
        JNIEnv * env, jobject, jbyteArray system, jobjectArray turns, jint first,
        jbyteArray last, jboolean thinking) {
    g.preparedPrompt.clear();
    g.preparedTokens.clear();
    if (!g.tmpls || !g.vocab) return nullptr;
    try {
        const jsize n = env->GetArrayLength(turns);
        if (first < 0 || first > n || first % 2 || n % 2) return nullptr;
        common_chat_templates_inputs in;
        in.use_jinja = true;
        in.add_generation_prompt = true;
        in.enable_thinking = thinking;
        in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        in.messages.reserve(n - first + 2);
        auto add = [&](const char * role, jbyteArray bytes) {
            auto & msg = in.messages.emplace_back();
            msg.role = role;
            msg.content = toStr(env, bytes);
        };
        if (system) add("system", system);
        for (jsize i = first; i < n; ++i) {
            auto bytes = static_cast<jbyteArray>(env->GetObjectArrayElement(turns, i));
            if (!bytes) return nullptr;
            add(i % 2 == 0 ? "user" : "assistant", bytes);
            env->DeleteLocalRef(bytes);
        }
        add("user", last);
        const auto out = common_chat_templates_apply(g.tmpls.get(), in);
        updateReasoningFormat(out);
        auto prompt = out.prompt.str();
        auto tokens = tokenize(prompt, addPromptBos(prompt));
        std::vector<std::string> fields = {std::to_string(tokens.size()), g.assistantPrefix, g.thinkingStart};
        fields.insert(fields.end(), g.thinkingEnds.begin(), g.thinkingEnds.end());
        jclass bytes = env->FindClass("[B");
        if (!bytes) return nullptr;
        auto result = env->NewObjectArray((jsize) fields.size(), bytes, nullptr);
        env->DeleteLocalRef(bytes);
        if (!result) return nullptr;
        for (size_t i = 0; i < fields.size(); i++) {
            auto field = toBytes(env, fields[i]);
            if (!field) return nullptr;
            env->SetObjectArrayElement(result, (jsize) i, field);
            env->DeleteLocalRef(field);
        }
        g.preparedPrompt = std::move(prompt);
        g.preparedTokens = std::move(tokens);
        return result;
    } catch (const std::exception &) {
        return nullptr;
    }
}

JNIEXPORT jboolean JNICALL Java_app_iqoo_llm_Llm_nativeLoadProjector(
        JNIEnv * env, jobject, jbyteArray path, jint threads) try {
    if (!g.model) return JNI_FALSE;
    const auto file = toStr(env, path);
    if (g.vision && g.projectorPath == file && g.projectorThreads == threads) return JNI_TRUE;
    g.vision.reset();
    if (auto gpu = findDevice(1)) g.vision = openProjector(file, threads, gpu);
    g.visionOnGpu = g.vision != nullptr;
    if (!g.vision) g.vision = openProjector(file, threads, nullptr);
    if (!g.vision) return JNI_FALSE;
    g.projectorPath = file;
    g.projectorThreads = threads;
    return JNI_TRUE;
} catch (const std::exception &) {
    g.vision.reset();
    g.visionOnGpu = false;
    return JNI_FALSE;
}

// Returns name, architecture, trained context, FP16 KV bytes per token, and split count.
JNIEXPORT jbyteArray JNICALL Java_app_iqoo_llm_Llm_nativeGgufInfo(JNIEnv * env, jobject, jbyteArray path) {
    const std::string p = toStr(env, path);
    gguf_init_params ip{ /*no_alloc=*/true, /*ctx=*/nullptr };
    gguf_context * gc = gguf_init_from_file(p.c_str(), ip);
    if (!gc) return nullptr;
    auto str = [&](const char * key) -> std::string {
        const int64_t k = gguf_find_key(gc, key);
        if (k < 0 || gguf_get_kv_type(gc, k) != GGUF_TYPE_STRING) return {};
        return gguf_get_val_str(gc, k);
    };
    const std::string name = str("general.name");
    const std::string arch = str("general.architecture");
    auto number = [&](const std::string & key) -> uint64_t {
        const int64_t k = gguf_find_key(gc, key.c_str());
        if (k < 0) return 0;
        switch (gguf_get_kv_type(gc, k)) {
            case GGUF_TYPE_UINT16: return gguf_get_val_u16(gc, k);
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(gc, k);
            case GGUF_TYPE_UINT64: return gguf_get_val_u64(gc, k);
            default: return 0;
        }
    };
    const uint64_t ctxLen = number(arch + ".context_length");
    const uint64_t layers = number(arch + ".block_count");
    const uint64_t heads = number(arch + ".attention.head_count");
    const uint64_t kvHeads = number(arch + ".attention.head_count_kv");
    const uint64_t embd = number(arch + ".embedding_length");
    const uint64_t headDim = heads ? embd / heads : 0;
    const uint64_t keyDim = number(arch + ".attention.key_length");
    const uint64_t valueDim = number(arch + ".attention.value_length");
    const uint64_t splitCount = number("split.count");
    // Count all layers when metadata describes a mix of attention and recurrent layers.
    const uint64_t bytesPerToken = 2 * layers * (kvHeads ? kvHeads : heads) *
        ((keyDim ? keyDim : headDim) + (valueDim ? valueDim : headDim));
    gguf_free(gc);
    return toBytes(env, name + "\n" + arch + "\n" + std::to_string(ctxLen) + "\n" +
        std::to_string(bytesPerToken) + "\n" + std::to_string(splitCount));
}

JNIEXPORT jfloatArray JNICALL Java_app_iqoo_llm_Llm_nativeStats(JNIEnv * env, jobject) {
    const jfloat values[] = { g.promptTokens, g.promptTps, g.genTokens, g.genTps, (jfloat) g.ctxUsed,
                              (jfloat) g.reusedTokens, g.visionOnGpu ? 1.0f : 0.0f };
    return floats(env, values, 7);
}

// Replay fixed tokens, so prompt and decode timings use the same work on every backend.
JNIEXPORT jfloatArray JNICALL Java_app_iqoo_llm_Llm_nativeBenchmark(JNIEnv * env, jobject, jint powerProfile) try {
    if (!g.ctx || !g.batch || g.nCtx < 128 || g_stop.load()) return nullptr;
    HexagonWork work(g.htpSessions, powerProfile);
    if (!work.resumed) return nullptr;
    struct Cleanup { ~Cleanup() { clearContext(); } } cleanup;
    clearContext();
    const std::string sentence = "The notes describe how the project was built and how each change was verified. ";
    std::string text;
    while (text.size() < 8192) text += sentence;
    const auto tokens = tokenize(text, true);
    const int generated = std::min(64, g.nCtx / 4);
    const int prompt = std::min({512, (int) tokens.size() - generated, g.nCtx - generated - 1});
    if (prompt < 32) return nullptr;

    // Warm up one graph without leaving a cached prefix for the measured pass.
    if (!decodeBatch(tokens.data(), 32, 0, true)) return nullptr;
    llama_synchronize(g.ctx);
    clearContext();
    const int64_t begin = nowUs();
    for (int i = 0; i < prompt; ) {
        const int count = std::min(g.nBatch, prompt - i);
        if (g_stop.load() || !decodeBatch(tokens.data() + i, count, i, i + count == prompt)) return nullptr;
        i += count;
    }
    llama_synchronize(g.ctx);
    const int64_t promptEnd = nowUs();
    for (int i = 0; i < generated; ++i) {
        const int pos = prompt + i;
        if (g_stop.load() || !decodeBatch(tokens.data() + pos, 1, pos, true)) return nullptr;
        llama_synchronize(g.ctx);
    }
    const int64_t end = nowUs();
    const jfloat values[] = { (jfloat) prompt, prompt * 1e6f / std::max<int64_t>(1, promptEnd - begin),
                              (jfloat) generated, generated * 1e6f / std::max<int64_t>(1, end - promptEnd) };
    return floats(env, values, 4);
} catch (const std::exception &) {
    return nullptr;
}

// ---- generation ---------------------------------------------------------------
// Consume the last prepared prompt. The KV cache is reused for any shared prefix.
// sink:   object with `boolean onToken(byte[] utf8, int length)`; return false to stop.
// 0 = model stop, 1 = reply limit, 2 = context limit.
// -1 not loaded, -5 prompt too long, -6 stopped, -7 decode failure, -8 callback failure, -10 image failure.
JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeGenerate(
        JNIEnv * env, jobject, jint maxReply, jint maxReasoning, jobject sink,
        jbyteArray pixels, jint width, jint height, jint powerProfile) try {
    if (!g.ctx || !g.model || !g.batch) return -1;
    g.promptTokens = g.promptTps = g.genTokens = g.genTps = 0;
    g.reusedTokens = 0;
    if (g_stop.load()) return -6;

    std::string prompt;
    llama_tokens toks;
    prompt.swap(g.preparedPrompt);
    toks.swap(g.preparedTokens);
    if (toks.empty()) return -5;
    const bool hasImage = pixels != nullptr;
    int nPrompt = (int) toks.size();
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks{nullptr, mtmd_input_chunks_free};
    if (hasImage) {
        if (!g.vision || width <= 0 || height <= 0 || width > 1024 || height > 1024 ||
                env->GetArrayLength(pixels) != width * height * 3) return -10;
        const auto rgb = toStr(env, pixels);
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap{
            mtmd_bitmap_init(width, height, reinterpret_cast<const unsigned char *>(rgb.data())),
            mtmd_bitmap_free};
        if (!bitmap) return -10;
        chunks.reset(mtmd_input_chunks_init());
        mtmd_input_text input{};
        input.text = prompt.c_str();
        input.text_len = prompt.size();
        input.add_special = addPromptBos(prompt);
        input.parse_special = true;
        const mtmd_bitmap * images[] = {bitmap.get()};
        if (mtmd_tokenize(g.vision.get(), chunks.get(), &input, images, 1) != 0) return -10;
        nPrompt = (int) mtmd_helper_get_n_tokens(chunks.get());
    }
    if (nPrompt < 1 || nPrompt >= g.nCtx - 1) return -5;
    HexagonWork work(g.htpSessions, powerProfile);
    if (!work.resumed) return -7;
    const int capacity = g.nCtx - nPrompt - 1;
    auto limits = makeLimits(capacity, maxReply, maxReasoning);

    // reuse the longest shared prefix with what is already in the KV cache
    size_t common = 0;
    while (!hasImage && common < g.cache.size() && common < toks.size() && g.cache[common] == toks[common]) common++;
    if (!hasImage && common == toks.size()) common--;  // always re-decode the last prompt token to get logits
    llama_memory_t mem = llama_get_memory(g.ctx);
    if (common == 0 || (common < g.cache.size() && !llama_memory_seq_rm(mem, 0, (llama_pos) common, -1))) {
        llama_memory_clear(mem, false);
        common = 0;
    }
    g.reusedTokens = (int) common;
    g.cache.resize(common);
    if (!hasImage) g.cache.reserve(toks.size() + limits.total);

    // ---- prompt processing ----
    const int64_t t0 = nowUs();
    llama_pos nextPos = nPrompt;
    if (hasImage) {
        const int result = evalImagePrompt(chunks.get(), nextPos);
        if (result != 0) {
            llama_memory_clear(mem, false);
            return result;
        }
    }
    for (size_t i = common; !hasImage && i < toks.size(); ) {
        const size_t end = std::min(toks.size(), i + (size_t) g.nBatch);
        if (!decodeBatch(toks.data() + i, end - i, (llama_pos) i, end == toks.size())) {
            g.cache.clear();
            llama_memory_clear(mem, false);
            return g_stop.load() ? -6 : -7;
        }
        g.cache.insert(g.cache.end(), toks.begin() + i, toks.begin() + end);
        i = end;
        if (g_stop.load()) return -6;
    }
    const int64_t t1 = nowUs();
    g.promptTokens = (float) (nPrompt - common);
    g.promptTps    = t1 > t0 ? g.promptTokens * 1e6f / (float) (t1 - t0) : 0.0f;
    g.ctxUsed = nPrompt;

    // ---- generation ----
    jclass    cls = env->GetObjectClass(sink);
    if (!cls) return -8;
    jmethodID mid = env->GetMethodID(cls, "onToken", "([BI)Z");
    env->DeleteLocalRef(cls);
    if (!mid) return -8;

    auto base = textSampler();
    const size_t keep = g.repeatLastN > 0 ? (size_t) g.repeatLastN : 0;
    for (size_t i = toks.size() > keep ? toks.size() - keep : 0; i < toks.size(); i++)
        llama_sampler_accept(base.get(), toks[i]);
    // Prime only the repetition penalties with the historical text. The reasoning
    // sampler starts from the live assistant prefix, independent of earlier turns.
    auto * reasoning = limits.reasoning.get();
    Sampler sampling{llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free};
    if (reasoning) llama_sampler_chain_add(sampling.get(), limits.reasoning.release());
    llama_sampler_chain_add(sampling.get(), base.release());

    std::string pending;
    pending.reserve(1024);
    jbyteArray streamBuffer = nullptr;
    jsize bufferCapacity = 0;
    int64_t lastFlush = 0;
    auto flush = [&]() -> int {
        if (pending.empty()) return 1;
        const auto length = (jsize) pending.size();
        if (length > bufferCapacity) {
            if (streamBuffer) env->DeleteLocalRef(streamBuffer);
            bufferCapacity = std::max<jsize>(1024, length);
            streamBuffer = env->NewByteArray(bufferCapacity);
            if (!streamBuffer) return -8;
        }
        env->SetByteArrayRegion(streamBuffer, 0, length, reinterpret_cast<const jbyte *>(pending.data()));
        if (env->ExceptionCheck()) return -8;
        const bool keepGoing = env->CallBooleanMethod(sink, mid, streamBuffer, length) != JNI_FALSE;
        pending.clear();
        lastFlush = nowUs();
        return env->ExceptionCheck() ? -8 : keepGoing ? 1 : 0;
    };

    int produced = 0;
    int visible = 0;
    int finish = 0;
    bool forcedAfterStop = false;
    const auto harmonyEnd = g.harmony ? tokenize("<|end|>", false) : llama_tokens{};
    char buf[256];
    std::string largePiece;
    const int64_t g0 = nowUs();
    while (produced < limits.total && visible < limits.reply && !g_stop.load()) {
        const auto before = common_reasoning_budget_get_state(reasoning);
        const llama_token tok = llama_sampler_sample(sampling.get(), g.ctx, -1);
        const auto after = common_reasoning_budget_get_state(reasoning);
        const bool endTag = thinkingState(before) && common_reasoning_budget_get_end_match(reasoning);
        const bool betweenChannels = thinkingState(before) && harmonyEnd.size() == 1 && tok == harmonyEnd.front();
        if (llama_vocab_is_eog(g.vocab, tok) && before != REASONING_BUDGET_FORCING && !endTag && !betweenChannels) {
            if (!forcedAfterStop && (after == REASONING_BUDGET_FORCING || common_reasoning_budget_force(reasoning))) {
                forcedAfterStop = true;
                continue;
            }
            break;
        }

        std::string_view piece;
        int32_t n = llama_token_to_piece(g.vocab, tok, buf, (int32_t) sizeof(buf), 0, true);
        if (n >= 0) piece = std::string_view(buf, (size_t) n);
        else {
            largePiece.resize((size_t) -n);
            n = llama_token_to_piece(g.vocab, tok, largePiece.data(), (int32_t) largePiece.size(), 0, true);
            piece = std::string_view(largePiece.data(), n > 0 ? (size_t) n : 0);
        }

        if (!decodeBatch(&tok, 1, nextPos++, true)) {
            g.cache.clear();
            llama_memory_clear(mem, false);
            const int sent = flush();
            return sent < 0 ? sent : g_stop.load() ? -6 : -7;
        }
        if (!hasImage) g.cache.push_back(tok);
        ++g.ctxUsed;
        produced++;
        const bool control = llama_vocab_is_control(g.vocab, tok);
        if (control && !piece.empty() &&
                std::none_of(g.outputMarkers.begin(), g.outputMarkers.end(), [&](const auto & marker) {
                    return marker.find(piece) != std::string::npos;
                })) continue;
        if (!piece.empty()) {
            if (!control && !thinkingState(before) && !thinkingState(after)) visible++;
            pending += piece;
            // Publish the first piece immediately, then batch small JNI callbacks.
            if (pending.size() >= 1024 || control || lastFlush == 0 || nowUs() - lastFlush >= 60000) {
                const int sent = flush();
                if (sent <= 0) return sent == 0 ? -6 : sent;
            }
        }
    }
    const int sent = flush();
    const int64_t g1 = nowUs();
    g.genTokens = (float) produced;
    g.genTps    = g1 > g0 ? (float) produced * 1e6f / (float) (g1 - g0) : 0.0f;
    if (sent <= 0) return sent == 0 ? -6 : sent;
    if (g_stop.load()) return -6;
    if (produced >= capacity) finish = 2;
    else if (visible >= limits.reply || produced >= limits.total) finish = 1;
    return finish;
} catch (const std::exception &) {
    if (g.ctx) llama_memory_clear(llama_get_memory(g.ctx), false);
    g.cache.clear();
    return g_stop.load() ? -6 : -7;
}

}  // extern "C"
