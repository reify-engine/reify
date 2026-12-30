# engine/modules/consensus/CMakeLists.txt — Selective optional module `ae_consensus`
# Zero-line game code stateless Merkle-Witness consensus arbiter, automatic rollback timeline,
# and CutDescV1 observer visibility security projection.
# 100% pure C++23 with ZERO external crypto/third-party dependencies (links ae_core ONLY).

add_library(ae_consensus STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sha256.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sparse_merkle.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/stateless_arbiter.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/rollback_timeline.cpp"
)

ae_apply_det_flags(ae_consensus)
if(NOT MSVC)
  target_compile_options(ae_consensus PRIVATE -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
endif()

target_include_directories(ae_consensus PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ae_consensus PUBLIC ae_core)
target_compile_definitions(ae_consensus PUBLIC AE_HAS_CONSENSUS=1)
