// Isolate GGML graph scheduling on Linux. Tiny graphs deliberately exclude model work.
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

int main() {
    constexpr int threads = 6, graphs = 66;
    ggml_context * ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
    if (!ctx) return 1;
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 32);
    auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 32);
    ggml_set_f32(a, 1);
    ggml_set_f32(b, 2);
    auto * out = ggml_add(ctx, a, b);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto params = ggml_threadpool_params_default(threads);
    params.poll = 0;
    params.paused = true;
    auto * pool = ggml_threadpool_new(&params);
    if (!pool) return 2;
    auto fresh = ggml_graph_plan(graph, threads, nullptr);
    auto shared = ggml_graph_plan(graph, threads, pool);
    if (fresh.n_threads != threads || shared.n_threads != threads) return 3;
    std::vector<uint8_t> scratch(fresh.work_size + shared.work_size);
    fresh.work_data = shared.work_data = scratch.data();
    std::puts("workers,block,wall_ms,cpu_ms");
    for (int block = -1; block < 8; block++) {
        // Reverse the order within every pair to reduce time-of-run effects.
        for (int i = 0; i < 2; ++i) {
            const bool reuse = (block % 2 == 0) == (i == 1);
            auto & plan = reuse ? shared : fresh;
            auto start = std::chrono::steady_clock::now();
            auto cpu = std::clock();
            for (int j = 0; j < graphs; ++j) {
                if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) return 4;
            }
            const double used = 1000.0 * (std::clock() - cpu) / CLOCKS_PER_SEC;
            const double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            for (int k = 0; k < 1024; ++k) {
                if (ggml_get_f32_1d(out, k) != 3) return 5;
            }
            std::printf("%s,%d,%.3f,%.3f\n", reuse ? "shared" : "fresh", block, elapsed, used);
            std::fflush(stdout);
        }
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
}
