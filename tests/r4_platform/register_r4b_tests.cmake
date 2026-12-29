# tests/r4_platform/register_r4b_tests.cmake
# Track R4-B Apple Silicon Native Metal T1 Renderer Verification & Benchmark Suite.
# Strictly gated on APPLE + instantiated targets (zero edits to root CMakeLists.txt).

if(NOT APPLE OR NOT AE_BUILD_TESTS)
  return()
endif()

if(TARGET ae_gfx AND TARGET ae_geo AND TARGET ae_anim AND TARGET ae_scene AND TARGET ae_ui
   AND NOT TARGET ae_r4b_metal_t1_test)
  add_executable(ae_r4b_metal_t1_test
    "${CMAKE_SOURCE_DIR}/tests/r4_platform/ae_r4b_metal_t1_test.cpp"
  )
  target_compile_features(ae_r4b_metal_t1_test PRIVATE cxx_std_23)
  target_compile_options(ae_r4b_metal_t1_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_r4b_metal_t1_test PRIVATE
    ae_gfx
    ae_geo
    ae_anim
    ae_scene
    ae_ui
  )
  set_target_properties(ae_r4b_metal_t1_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_r4b_metal_t1_test
    COMMAND ae_r4b_metal_t1_test --out "${CMAKE_BINARY_DIR}/ctest_r4b_out"
  )
  set_tests_properties(ae_r4b_metal_t1_test PROPERTIES LABELS "gpu;metal" RUN_SERIAL TRUE)
endif()

# Wave 2 — C11: Apple M4 Max Metal Async 3-Ring, Single TBDR Memoryless Pass, Indirect Instancing & Real CAMetalLayer WSI
if(TARGET ae_gfx AND NOT TARGET ae_c11_metal_3ring_wsi_test)
  find_library(APPLE_APPKIT_FRAMEWORK AppKit REQUIRED)
  add_executable(ae_c11_metal_3ring_wsi_test
    "${CMAKE_SOURCE_DIR}/tests/r4_platform/ae_c11_metal_3ring_wsi_test.mm"
  )
  set_target_properties(ae_c11_metal_3ring_wsi_test PROPERTIES
    OBJCXX_STANDARD 20
    OBJCXX_STANDARD_REQUIRED ON
    OBJCXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  target_compile_options(ae_c11_metal_3ring_wsi_test PRIVATE
    -fobjc-arc -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter
  )
  target_link_libraries(ae_c11_metal_3ring_wsi_test PRIVATE
    ae_gfx
    ${APPLE_APPKIT_FRAMEWORK}
  )
  add_test(NAME ae_c11_metal_3ring_wsi_test
    COMMAND ae_c11_metal_3ring_wsi_test
  )
  set_tests_properties(ae_c11_metal_3ring_wsi_test PROPERTIES LABELS "gpu;metal;c11" RUN_SERIAL TRUE)
endif()
