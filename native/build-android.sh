#!/usr/bin/env bash
set -euo pipefail

# Run in the pinned llama.cpp checkout, inside the Snapdragon toolchain image.
ndk_bin="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin"
arm_arch=armv8.7a+fp16+dotprod+i8mm
arm_flags="-march=$arm_arch -fvectorize -ffp-model=precise -flto -ffunction-sections -fdata-sections -D_GNU_SOURCE"
if "$ndk_bin/aarch64-linux-android34-clang" -mtune=oryon-1 -x c -fsyntax-only - </dev/null; then
    arm_flags+=" -mtune=oryon-1"
fi
echo "AArch64 C and C++ flags: $arm_flags"

git -c safe.directory="$PWD" apply -- iqoo_jni/hexagon-idle.patch

# The upstream CMake file builds every supported DSP by default. SM8850 only needs v81.
sed -i -E '/^build_htp_skel\(v[0-9]+\)$/ { /^build_htp_skel\(v81\)$/!d; }' ggml/src/ggml-hexagon/CMakeLists.txt
test "$(grep -c '^build_htp_skel(v' ggml/src/ggml-hexagon/CMakeLists.txt)" = 1

cmake --preset arm64-android-snapdragon-release -B build \
    -DCMAKE_C_FLAGS="$arm_flags" -DCMAKE_CXX_FLAGS="$arm_flags" \
    -DCMAKE_SHARED_LINKER_FLAGS_RELEASE="-Wl,--gc-sections,--icf=safe" \
    -DCMAKE_MODULE_LINKER_FLAGS_RELEASE="-Wl,--gc-sections,--icf=safe" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF \
    -DGGML_OPENCL_PROFILING=OFF -DGGML_OPENMP=OFF \
    -DANDROID_STL=c++_shared -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH="$arm_arch" \
    -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_CPU_KLEIDIAI=ON \
    -DGGML_BACKEND_DL=ON \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_MTMD=ON -DMTMD_VIDEO=OFF -DLLAMA_SUBPROCESS=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build -j"$(nproc)"
cmake --install build --prefix "$PWD/pkg"

out=out/arm64-v8a
mkdir -p "$out"
for lib in libiqoo_llm libllama libllama-common libmtmd libggml libggml-base; do
    cp "pkg/lib/$lib.so" "$out/"
done
for backend in cpu opencl hexagon; do
    cp "pkg/bin/libggml-$backend.so" "$out/"
done
cp "$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$out/"
for lib in "$out"/*.so; do
    "$ndk_bin/llvm-strip" --strip-unneeded "$lib"
done
cp pkg/lib/libggml-htp-v81.so "$out/"

ls -lh "$out"
test "$("$ndk_bin/llvm-nm" -D --defined-only "$out/libiqoo_llm.so" | grep -c 'Java_app_iqoo_llm_Llm_native')" = 13
if "$ndk_bin/llvm-readelf" -d "$out/libiqoo_llm.so" "$out/libggml.so" |
        grep -Eq '\[lib(OpenCL|cdsprpc|log)\.so\]'; then
    echo "The bridge or backend loader depends on an optional driver or liblog." >&2
    exit 1
fi
