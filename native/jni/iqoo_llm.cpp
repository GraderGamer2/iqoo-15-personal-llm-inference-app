// Lean llama.cpp <-> JNI bridge for the iQOO 15 build.
// No logging, no telemetry, no file or network access of its own.
// All strings cross the JNI boundary as UTF-8 byte arrays (JNI's own string
// encoding cannot carry emoji or other supplementary characters safely).
#include <jni.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "chat.h"

namespace {

struct State {
    llama_model *            model = nullptr;
    llama_context *          ctx   = nullptr;
    llama_sampler *          smpl  = nullptr;
    const llama_vocab *      vocab = nullptr;
    llama_batch_ext *        batch = nullptr;
    common_chat_templates_ptr tmpls;
    std::vector<llama_token> cache;  // tokens currently held in the KV cache (sequence 0)
    int nBatch = 512;
    int nCtx   = 0;

    // sampling settings
    float    temp = 0.7f, topP = 0.95f, minP = 0.05f, repeat = 1.1f;
    int      topK = 40, repeatLastN = 64;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // last-run stats
    float promptTokens = 0, promptTps = 0, genTokens = 0, genTps = 0;
};

State g;
std::atomic<bool> g_stop{false};

void noLog(ggml_log_level, const char *, void *) {}
bool abortCb(void *) { return g_stop.load(); }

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

void rebuildSampler() {
    if (g.smpl) { llama_sampler_free(g.smpl); g.smpl = nullptr; }
    g.smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (g.repeat != 1.0f && g.repeatLastN != 0 && g.vocab) {
        llama_sampler_chain_add(g.smpl, llama_sampler_init_penalties(
            llama_vocab_n_tokens(g.vocab), g.repeatLastN, g.repeat, 0.0f, 0.0f));
    }
    if (g.temp <= 0.0f) {
        llama_sampler_chain_add(g.smpl, llama_sampler_init_greedy());
        return;
    }
    if (g.topK > 0)    llama_sampler_chain_add(g.smpl, llama_sampler_init_top_k(g.topK));
    if (g.topP < 1.0f) llama_sampler_chain_add(g.smpl, llama_sampler_init_top_p(g.topP, 1));
    if (g.minP > 0.0f) llama_sampler_chain_add(g.smpl, llama_sampler_init_min_p(g.minP, 1));
    llama_sampler_chain_add(g.smpl, llama_sampler_init_temp(g.temp));
    llama_sampler_chain_add(g.smpl, llama_sampler_init_dist(g.seed));
}

void unloadAll() {
    if (g.smpl)  { llama_sampler_free(g.smpl);   g.smpl  = nullptr; }
    if (g.batch) { llama_batch_ext_free(g.batch); g.batch = nullptr; }
    g.tmpls.reset();
    if (g.ctx)   { llama_free(g.ctx);            g.ctx   = nullptr; }
    if (g.model) { llama_model_free(g.model);    g.model = nullptr; }
    g.vocab = nullptr;
    g.cache.clear();
    g.nCtx = 0;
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

}  // namespace

extern "C" {

// ---- lifecycle -------------------------------------------------------------

JNIEXPORT jboolean JNICALL Java_app_iqoo_llm_Llm_nativeInit(JNIEnv * env, jobject, jbyteArray libDir) {
    const std::string dir = toStr(env, libDir);
    // FastRPC looks here for the Hexagon (HTP) skeleton libraries.
    setenv("ADSP_LIBRARY_PATH", dir.c_str(), 1);
    llama_log_set(noLog, nullptr);
    ggml_log_set(noLog, nullptr);
    llama_backend_init();
    return JNI_TRUE;
}

// Lines of "name|type|description"; type: 0 cpu, 1 gpu, 2 igpu, 3 accel.
JNIEXPORT jbyteArray JNICALL Java_app_iqoo_llm_Llm_nativeDevices(JNIEnv * env, jobject) {
    std::string out;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        out += ggml_backend_dev_name(d);
        out += '|';
        out += std::to_string((int) ggml_backend_dev_type(d));
        out += '|';
        out += ggml_backend_dev_description(d);
        out += '\n';
    }
    return toBytes(env, out);
}

// backend: 0 = CPU, 1 = Adreno GPU (OpenCL), 2 = Hexagon NPU (HTP)
// returns 0 on success; -1 model failed; -2 context failed; -3 no GPU device; -4 no NPU device
JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeLoad(
        JNIEnv * env, jobject, jbyteArray path, jint backend, jint nCtx, jint nThreads,
        jint nBatch, jboolean flashAttn, jint kvType, jboolean useMmap) {
    unloadAll();
    g_stop = false;
    const std::string p = toStr(env, path);

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = useMmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    if (backend == 0) {
        mp.n_gpu_layers = 0;
        mp.devices      = devs;  // empty list: no accelerator devices at all
    } else {
        ggml_backend_dev_t pick = nullptr;
        const size_t n = ggml_backend_dev_count();
        for (size_t i = 0; i < n && !pick; i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const char * nm = ggml_backend_dev_name(d);
            const auto   ty = ggml_backend_dev_type(d);
            const bool isHtp = std::strncmp(nm, "HTP", 3) == 0;
            if (backend == 2 && isHtp) pick = d;
            if (backend == 1 && !isHtp &&
                (ty == GGML_BACKEND_DEVICE_TYPE_GPU || ty == GGML_BACKEND_DEVICE_TYPE_IGPU)) pick = d;
        }
        if (!pick) return backend == 1 ? -3 : -4;
        devs[0]         = pick;
        mp.devices      = devs;
        mp.n_gpu_layers = 999;
    }

    g.model = llama_model_load_from_file(p.c_str(), mp);
    if (!g.model) return -1;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) nCtx;
    cp.n_batch         = (uint32_t) nBatch;
    cp.n_ubatch        = (uint32_t) nBatch;
    cp.n_threads       = nThreads;
    cp.n_threads_batch = nThreads;
    cp.flash_attn_type = (flashAttn || kvType == 1) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (kvType == 1) { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }

    g.ctx = llama_init_from_model(g.model, cp);
    if (!g.ctx) { unloadAll(); return -2; }

    g.vocab  = llama_model_get_vocab(g.model);
    g.nBatch = nBatch;
    g.nCtx   = (int) llama_n_ctx(g.ctx);
    g.batch  = llama_batch_ext_init(g.ctx);
    llama_set_abort_callback(g.ctx, abortCb, nullptr);
    try { g.tmpls = common_chat_templates_init(g.model, ""); } catch (...) { g.tmpls.reset(); }
    rebuildSampler();
    return 0;
}

JNIEXPORT void JNICALL Java_app_iqoo_llm_Llm_nativeUnload(JNIEnv *, jobject) { unloadAll(); }
JNIEXPORT void JNICALL Java_app_iqoo_llm_Llm_nativeStop(JNIEnv *, jobject) { g_stop = true; }

JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeContextSize(JNIEnv *, jobject) { return g.nCtx; }

JNIEXPORT void JNICALL Java_app_iqoo_llm_Llm_nativeReset(JNIEnv *, jobject) {
    if (g.ctx) llama_memory_clear(llama_get_memory(g.ctx), false);
    g.cache.clear();
}

JNIEXPORT void JNICALL Java_app_iqoo_llm_Llm_nativeSetSampling(
        JNIEnv *, jobject, jfloat temp, jint topK, jfloat topP, jfloat minP,
        jfloat repeat, jint repeatLastN, jint seed) {
    g.temp = temp; g.topK = topK; g.topP = topP; g.minP = minP;
    g.repeat = repeat; g.repeatLastN = repeatLastN;
    g.seed = seed < 0 ? LLAMA_DEFAULT_SEED : (uint32_t) seed;
    rebuildSampler();
}

// ---- helpers for the app ----------------------------------------------------

// roles[i] / contents[i] are UTF-8 byte arrays. Returns the formatted prompt, or null.
JNIEXPORT jbyteArray JNICALL Java_app_iqoo_llm_Llm_nativeApplyTemplate(
        JNIEnv * env, jobject, jobjectArray roles, jobjectArray contents, jboolean thinking) {
    if (!g.tmpls) return nullptr;
    try {
        common_chat_templates_inputs in;
        in.use_jinja = true;
        in.add_generation_prompt = true;
        in.enable_thinking = thinking;
        const jsize n = env->GetArrayLength(roles);
        for (jsize i = 0; i < n; i++) {
            jbyteArray r = (jbyteArray) env->GetObjectArrayElement(roles, i);
            jbyteArray c = (jbyteArray) env->GetObjectArrayElement(contents, i);
            common_chat_msg m;
            m.role    = toStr(env, r);
            m.content = toStr(env, c);
            in.messages.push_back(std::move(m));
            env->DeleteLocalRef(r);
            env->DeleteLocalRef(c);
        }
        const common_chat_params out = common_chat_templates_apply(g.tmpls.get(), in);
        return toBytes(env, out.prompt.str());
    } catch (const std::exception &) {
        return nullptr;
    }
}

JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeCountTokens(JNIEnv * env, jobject, jbyteArray text) {
    if (!g.vocab) return -1;
    return (jint) tokenize(toStr(env, text), false).size();
}

// Returns "name\narch\ncontext_length\n" for a GGUF file without loading it, or null.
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
    uint64_t ctxLen = 0;
    if (!arch.empty()) {
        const int64_t k = gguf_find_key(gc, (arch + ".context_length").c_str());
        if (k >= 0) {
            const gguf_type t = gguf_get_kv_type(gc, k);
            if (t == GGUF_TYPE_UINT32) ctxLen = gguf_get_val_u32(gc, k);
            else if (t == GGUF_TYPE_UINT64) ctxLen = gguf_get_val_u64(gc, k);
        }
    }
    gguf_free(gc);
    return toBytes(env, name + "\n" + arch + "\n" + std::to_string(ctxLen) + "\n");
}

// {promptTokens, promptTokensPerSec, generatedTokens, generatedTokensPerSec, contextUsed}
JNIEXPORT jfloatArray JNICALL Java_app_iqoo_llm_Llm_nativeStats(JNIEnv * env, jobject) {
    jfloat v[5] = { g.promptTokens, g.promptTps, g.genTokens, g.genTps, (jfloat) g.cache.size() };
    jfloatArray a = env->NewFloatArray(5);
    if (a) env->SetFloatArrayRegion(a, 0, 5, v);
    return a;
}

// ---- generation ---------------------------------------------------------------
// prompt: full, already-templated conversation. The KV cache is reused for any shared prefix.
// sink:   object with `boolean onToken(byte[] utf8)`; return false to stop.
// returns generated token count (>= 0) or: -1 not loaded, -5 prompt too long,
//         -6 aborted while reading the prompt, -7 decode failure, -8 callback threw.
JNIEXPORT jint JNICALL Java_app_iqoo_llm_Llm_nativeGenerate(
        JNIEnv * env, jobject, jbyteArray promptBytes, jint maxTokens, jobject sink) {
    if (!g.ctx || !g.model || !g.batch) return -1;
    g_stop = false;
    g.promptTokens = g.promptTps = g.genTokens = g.genTps = 0;

    const std::string prompt = toStr(env, promptBytes);
    bool addSpecial = llama_vocab_get_add_bos(g.vocab);
    const llama_token bos = llama_vocab_bos(g.vocab);
    if (addSpecial && bos != LLAMA_TOKEN_NULL) {
        const char * bt = llama_vocab_get_text(g.vocab, bos);
        if (bt && *bt && prompt.rfind(bt, 0) == 0) addSpecial = false;  // template already starts with BOS
    }
    std::vector<llama_token> toks = tokenize(prompt, addSpecial);
    const int nPrompt = (int) toks.size();
    if (nPrompt < 1 || nPrompt >= g.nCtx - 1) return -5;
    int budget = maxTokens;
    if (budget <= 0 || nPrompt + budget > g.nCtx) budget = g.nCtx - nPrompt - 1;
    if (budget <= 0) return -5;

    // reuse the longest shared prefix with what is already in the KV cache
    size_t common = 0;
    while (common < g.cache.size() && common < toks.size() && g.cache[common] == toks[common]) common++;
    if (common == toks.size()) common--;  // always re-decode the last prompt token to get logits
    llama_memory_t mem = llama_get_memory(g.ctx);
    if (common == 0 || !llama_memory_seq_rm(mem, 0, (llama_pos) common, -1)) {
        llama_memory_clear(mem, false);
        common = 0;
    }
    g.cache.resize(common);

    // ---- prompt processing ----
    const int64_t t0 = nowUs();
    for (size_t i = common; i < toks.size(); ) {
        const size_t end = std::min(toks.size(), i + (size_t) g.nBatch);
        llama_batch_ext_clear(g.batch);
        for (size_t j = i; j < end; j++) {
            const int32_t idx = llama_batch_ext_add_token(g.batch, 0, toks[j]);
            llama_pos pos = (llama_pos) j;
            llama_batch_ext_set_pos(g.batch, idx, &pos);
        }
        if (end == toks.size()) llama_batch_ext_set_output_logits(g.batch, (int32_t) (end - i - 1), true);
        if (llama_process(g.ctx, LLAMA_PROCESS_TYPE_DECODE, g.batch) != 0) {
            g.cache.clear();
            llama_memory_clear(mem, false);
            return g_stop.load() ? -6 : -7;
        }
        for (size_t j = i; j < end; j++) g.cache.push_back(toks[j]);
        i = end;
        if (g_stop.load()) return -6;
    }
    const int64_t t1 = nowUs();
    g.promptTokens = (float) (toks.size() - common);
    g.promptTps    = t1 > t0 ? g.promptTokens * 1e6f / (float) (t1 - t0) : 0.0f;

    // ---- generation ----
    jclass    cls = env->GetObjectClass(sink);
    jmethodID mid = env->GetMethodID(cls, "onToken", "([B)Z");
    if (!mid) return -8;

    llama_sampler_reset(g.smpl);
    const size_t keep = g.repeatLastN > 0 ? (size_t) g.repeatLastN : 0;
    for (size_t i = toks.size() > keep ? toks.size() - keep : 0; i < toks.size(); i++)
        llama_sampler_accept(g.smpl, toks[i]);

    int produced = 0;
    char buf[256];
    const int64_t g0 = nowUs();
    while (produced < budget && !g_stop.load()) {
        llama_token tok = llama_sampler_sample(g.smpl, g.ctx, -1);
        if (llama_vocab_is_eog(g.vocab, tok)) break;

        std::string piece;
        int32_t n = llama_token_to_piece(g.vocab, tok, buf, (int32_t) sizeof(buf), 0, false);
        if (n >= 0) piece.assign(buf, (size_t) n);
        else {
            piece.resize((size_t) -n);
            n = llama_token_to_piece(g.vocab, tok, &piece[0], (int32_t) piece.size(), 0, false);
            piece.resize(n > 0 ? (size_t) n : 0);
        }

        jbyteArray arr = toBytes(env, piece);
        const jboolean keepGoing = env->CallBooleanMethod(sink, mid, arr);
        env->DeleteLocalRef(arr);
        if (env->ExceptionCheck()) return -8;

        llama_batch_ext_clear(g.batch);
        const int32_t idx = llama_batch_ext_add_token(g.batch, 0, tok);
        llama_pos pos = (llama_pos) g.cache.size();
        llama_batch_ext_set_pos(g.batch, idx, &pos);
        llama_batch_ext_set_output_logits(g.batch, idx, true);
        if (llama_process(g.ctx, LLAMA_PROCESS_TYPE_DECODE, g.batch) != 0) {
            g.cache.clear();
            llama_memory_clear(mem, false);
            return g_stop.load() ? produced : -7;
        }
        g.cache.push_back(tok);
        produced++;
        if (!keepGoing) break;
    }
    const int64_t g1 = nowUs();
    g.genTokens = (float) produced;
    g.genTps    = g1 > g0 ? (float) produced * 1e6f / (float) (g1 - g0) : 0.0f;
    return produced;
}

}  // extern "C"
