# Dropped into the llama.cpp source tree by the workflow,
# so it builds with exactly the same toolchain, flags and backends as llama.cpp itself.
add_library(iqoo_llm SHARED iqoo_llm.cpp)

target_include_directories(iqoo_llm PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/src)

target_compile_features(iqoo_llm PRIVATE cxx_std_17)
target_compile_options(iqoo_llm PRIVATE -fvisibility=hidden -ffunction-sections -fdata-sections)

# Deliberately does NOT link Android's `log` library: the bridge never logs.
target_link_libraries(iqoo_llm PRIVATE llama llama-common ggml mtmd ${CMAKE_DL_LIBS})
target_link_options(iqoo_llm PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)

install(TARGETS iqoo_llm LIBRARY DESTINATION lib)
