#!/usr/bin/env bash
# Linux x86-64 with AVX2, JDK 21, CMake, g++ and a checkout of llama.cpp v1.1.0.
# Run from the repository root with JAVA_HOME set. All build products stay outside the app.
set -euo pipefail
llama=$(realpath "${1:?Pass the llama.cpp checkout}")
model=$(realpath "${2:?Pass a text GGUF}")
work=$(realpath -m "${3:?Pass a build directory}")
threads=${THREADS:-6}
rounds=${ROUNDS:-3}
idle=${IDLE_SECONDS:-0}
baseline=${BASELINE:-9df25a851cd5086ded83602a390dbec04816f771}
test "$(git -C "$llama" rev-parse HEAD)" = 171527522610996f5f0acf12334e185156ca8f44
mkdir -p "$work"
git show "$baseline:native/jni/iqoo_llm.cpp" >"$work/before.cpp"
cp native/jni/iqoo_llm.cpp "$work/after.cpp"
cmake -S "$llama" -B "$work/host" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG" \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_BACKEND_DL=ON \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_MTMD=ON -DMTMD_VIDEO=OFF -DLLAMA_SUBPROCESS=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF >&2
cmake --build "$work/host" -j"${JOBS:-4}" --target llama-common mtmd ggml-cpu >&2
lib="$work/host/bin"
for version in before after; do
    g++ -O2 -DNDEBUG -std=c++17 -fPIC -shared "$work/$version.cpp" -o "$work/$version.so" \
        -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"$llama/include" -I"$llama/src" \
        -I"$llama/ggml/include" -I"$llama/common" -I"$llama/vendor" -I"$llama/tools/mtmd" \
        -L"$lib" -Wl,-z,defs -lllama -lllama-common -lggml -lggml-base -lmtmd -ldl -pthread
done
"$JAVA_HOME/bin/javac" -d "$work" benchmarks/host/Llm.java
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo 'version,threads,round,prompt_tps,decode_tps,wall_ms,process_cpu_ms'
for version in before after after before; do
    "$JAVA_HOME/bin/java" -Xms64m -Xmx256m -XX:ActiveProcessorCount=2 -XX:+UseSerialGC -Xbatch \
        -cp "$work" app.iqoo.llm.Llm "$version" "$work/$version.so" "$lib" "$model" "$threads" "$rounds" "$idle"
done
