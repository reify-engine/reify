# engine/modules/jit/CMakeLists.txt — Selective optional module `ae_jit`
# Sub-microsecond deterministic silicon compiler (Reify-IR v1, Reify-Wavefront, Reify-Slack).
# 100% pure C++23 with ZERO external compiler/JIT dependencies (no LLVM, Cranelift, AsmJit, WASM).

find_package(Threads REQUIRED)

add_library(ae_jit STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verifier.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/interpreter.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/jit_slab.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/emit_x86_64.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/emit_arm64.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler.cpp"
)

ae_apply_det_flags(ae_jit)
if(NOT MSVC)
  target_compile_options(ae_jit PRIVATE -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
endif()

target_include_directories(ae_jit PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ae_jit PUBLIC ae_core Threads::Threads)
target_compile_definitions(ae_jit PUBLIC AE_HAS_JIT=1)
