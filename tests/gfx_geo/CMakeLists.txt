# tests/gfx_geo/CMakeLists.txt — Track R1-B T1 Non-Mesh-Shader Indexed Raster Test Suite
if(TARGET ae_gfx AND TARGET ae_geo AND TARGET ae_anim AND TARGET ae_scene AND TARGET ae_ui AND NOT TARGET ae_r1b_t1_vulkan_test)
  add_executable(ae_r1b_t1_vulkan_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_r1b_t1_vulkan_test.cpp"
  )
  target_compile_features(ae_r1b_t1_vulkan_test PRIVATE cxx_std_23)
  target_compile_options(ae_r1b_t1_vulkan_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_r1b_t1_vulkan_test PRIVATE
    ae_gfx
    ae_geo
    ae_anim
    ae_scene
    ae_ui
  )
  set_target_properties(ae_r1b_t1_vulkan_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  option(AE_ENABLE_VULKAN_CTEST "Register GPU Vulkan tests (ae_r1b_t1_vulkan_test) in CTest" OFF)
  if(AE_ENABLE_VULKAN_CTEST)
    add_test(NAME ae_r1b_t1_vulkan_test
      COMMAND ae_r1b_t1_vulkan_test --out "${CMAKE_BINARY_DIR}/ctest_r1b_out"
    )
    set_tests_properties(ae_r1b_t1_vulkan_test PROPERTIES LABELS "gpu;vulkan")
  endif()
endif()

# Track R2-B: Unified Scene Table & shade() T1 -> T2 -> T3 Staged Layering Verification & Benchmark Suite
if(TARGET ae_gfx AND TARGET ae_geo AND TARGET ae_anim AND TARGET ae_scene AND TARGET ae_ui AND NOT TARGET ae_r2b_tier_vulkan_test)
  add_executable(ae_r2b_tier_vulkan_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_r2b_tier_vulkan_test.cpp"
  )
  target_compile_features(ae_r2b_tier_vulkan_test PRIVATE cxx_std_23)
  target_compile_options(ae_r2b_tier_vulkan_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_r2b_tier_vulkan_test PRIVATE
    ae_gfx
    ae_geo
    ae_anim
    ae_scene
    ae_ui
  )
  set_target_properties(ae_r2b_tier_vulkan_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
endif()

# Track R3-B: Real-Render 6-Channel Inspect (Depth/Normal/ObjectID/Shadow/Contact/Overdraw) & Causal Reverse Query Suite
if(TARGET ae_gfx AND TARGET ae_geo AND TARGET ae_anim AND TARGET ae_scene AND TARGET ae_ui AND NOT TARGET ae_r3b_inspect_causal_test)
  add_executable(ae_r3b_inspect_causal_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_r3b_inspect_causal_test.cpp"
  )
  target_compile_features(ae_r3b_inspect_causal_test PRIVATE cxx_std_23)
  target_compile_options(ae_r3b_inspect_causal_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_r3b_inspect_causal_test PRIVATE
    ae_gfx
    ae_geo
    ae_anim
    ae_scene
    ae_ui
  )
  set_target_properties(ae_r3b_inspect_causal_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
endif()

# Wave 2 — C09: GPU 64 MiB Slab+TLSF Suballocator, Generational Handle Pool, Async Upload Ring & Bindless 16,384 Suite
if(TARGET ae_gfx AND NOT TARGET ae_c09_gpu_tlsf_async_test)
  add_executable(ae_c09_gpu_tlsf_async_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_c09_gpu_tlsf_async_test.cpp"
  )
  target_compile_features(ae_c09_gpu_tlsf_async_test PRIVATE cxx_std_23)
  target_compile_options(ae_c09_gpu_tlsf_async_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_c09_gpu_tlsf_async_test PRIVATE
    ae_gfx
  )
  set_target_properties(ae_c09_gpu_tlsf_async_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_c09_gpu_tlsf_async_test
    COMMAND ae_c09_gpu_tlsf_async_test
  )
  set_tests_properties(ae_c09_gpu_tlsf_async_test PROPERTIES LABELS "gpu;vulkan;c09")
endif()

# Wave 4 — C19: ae::surf 256B Surface Bytecode, Normal Math, Gabor/Wear/Wetness & Deterministic Fast BC7 Suite
if(TARGET ae_gfx AND TARGET ae_geo AND NOT TARGET ae_c19_surf_bc7_test)
  add_executable(ae_c19_surf_bc7_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_c19_surf_bc7_test.cpp"
  )
  target_compile_features(ae_c19_surf_bc7_test PRIVATE cxx_std_23)
  target_compile_options(ae_c19_surf_bc7_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_c19_surf_bc7_test PRIVATE
    ae_gfx
    ae_geo
  )
  set_target_properties(ae_c19_surf_bc7_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_c19_surf_bc7_test
    COMMAND ae_c19_surf_bc7_test --out "${CMAKE_BINARY_DIR}/ctest_c19_out"
  )
  set_tests_properties(ae_c19_surf_bc7_test PROPERTIES LABELS "gpu;vulkan;c19")
endif()

# Wave 3 — C12: Why-Invisible 2-Stage Reverse Tracker (12+ Causes + Occluder Ranking) & 32-Bit/T3/2D UI Provenance Suite
if(TARGET ae_gfx AND NOT TARGET ae_c12_why_invisible_test)
  add_executable(ae_c12_why_invisible_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_c12_why_invisible_test.cpp"
  )
  target_compile_features(ae_c12_why_invisible_test PRIVATE cxx_std_23)
  target_compile_options(ae_c12_why_invisible_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_c12_why_invisible_test PRIVATE ae_gfx)
  if(TARGET ae_verify)
    target_link_libraries(ae_c12_why_invisible_test PRIVATE ae_verify)
    target_compile_definitions(ae_c12_why_invisible_test PRIVATE AE_C12_HAS_VERIFY=1)
  endif()
  set_target_properties(ae_c12_why_invisible_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  if(TARGET reify AND TARGET game_v3_full)
    add_dependencies(ae_c12_why_invisible_test reify game_v3_full)
    add_test(NAME ae_c12_why_invisible_test
      COMMAND ae_c12_why_invisible_test
        --reify "$<TARGET_FILE:reify>"
        --game "$<TARGET_FILE:game_v3_full>"
        --repo "${CMAKE_SOURCE_DIR}"
    )
  else()
    add_test(NAME ae_c12_why_invisible_test
      COMMAND ae_c12_why_invisible_test --repo "${CMAKE_SOURCE_DIR}"
    )
  endif()
  set_tests_properties(ae_c12_why_invisible_test PROPERTIES LABELS "gpu;vulkan;c12")
endif()

# Wave 3 — C16: Single-Pass 16..64 Candidate Parallel Variant Explorer (`reify sweep`: Fast-Path <0.20s, Full-Path <0.50s)
if(TARGET ae_gfx AND NOT TARGET ae_c16_sweep_test)
  add_executable(ae_c16_sweep_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_c16_sweep_test.cpp"
  )
  target_compile_features(ae_c16_sweep_test PRIVATE cxx_std_23)
  target_compile_options(ae_c16_sweep_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_c16_sweep_test PRIVATE ae_gfx)
  if(TARGET ae_verify)
    target_sources(ae_c16_sweep_test PRIVATE
      "${CMAKE_SOURCE_DIR}/engine/modules/verify/src/cli/scene_manifest_gfx.cpp"
    )
    target_link_libraries(ae_c16_sweep_test PRIVATE ae_verify)
    target_compile_definitions(ae_c16_sweep_test PRIVATE AE_C16_HAS_VERIFY=1)
    if(TARGET ae_geo)
      target_link_libraries(ae_c16_sweep_test PRIVATE ae_geo)
    endif()
    if(TARGET ae_anim)
      target_link_libraries(ae_c16_sweep_test PRIVATE ae_anim)
    endif()
    if(TARGET ae_ui)
      target_link_libraries(ae_c16_sweep_test PRIVATE ae_ui)
    endif()
  endif()
  set_target_properties(ae_c16_sweep_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  if(TARGET reify)
    add_dependencies(ae_c16_sweep_test reify)
    add_test(NAME ae_c16_sweep_test
      COMMAND ae_c16_sweep_test
        --reify "$<TARGET_FILE:reify>"
        --repo "${CMAKE_SOURCE_DIR}"
        --out "${CMAKE_BINARY_DIR}/ctest_c16_out"
    )
  else()
    add_test(NAME ae_c16_sweep_test
      COMMAND ae_c16_sweep_test
        --repo "${CMAKE_SOURCE_DIR}"
        --out "${CMAKE_BINARY_DIR}/ctest_c16_out"
    )
  endif()
  set_tests_properties(ae_c16_sweep_test PROPERTIES LABELS "gpu;vulkan;c16")
endif()

# Renderer & Visual Diagnostic Parity Suite (batched morph slicing, translucent cluster grid, unified ae_rig_pose_v1)
if(TARGET ae_gfx AND TARGET ae_verify AND NOT TARGET ae_renderer_rig_parity_test)
  foreach(_rig_pair "test_rig_pose_base:0" "test_rig_pose_moved:1" "test_rig_pose_ui:2")
    string(REPLACE ":" ";" _parts "${_rig_pair}")
    list(GET _parts 0 _tname)
    list(GET _parts 1 _tvar)
    add_library(${_tname} SHARED
      "${CMAKE_CURRENT_LIST_DIR}/test_rig_sidecar_plugin.cpp"
    )
    target_compile_features(${_tname} PRIVATE cxx_std_23)
    target_compile_definitions(${_tname} PRIVATE TEST_RIG_VARIANT=${_tvar})
    target_compile_options(${_tname} PRIVATE -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror)
    target_link_libraries(${_tname} PRIVATE ae_core)
    set_target_properties(${_tname} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
  endforeach()

  add_executable(ae_renderer_rig_parity_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_renderer_rig_parity_test.cpp"
  )
  target_compile_features(ae_renderer_rig_parity_test PRIVATE cxx_std_23)
  target_compile_options(ae_renderer_rig_parity_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
  )
  target_link_libraries(ae_renderer_rig_parity_test PRIVATE ae_gfx ae_verify)
  set_target_properties(ae_renderer_rig_parity_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  if(TARGET reify)
    add_dependencies(ae_renderer_rig_parity_test reify test_rig_pose_base test_rig_pose_moved test_rig_pose_ui)
    add_test(NAME ae_renderer_rig_parity_test
      COMMAND ae_renderer_rig_parity_test
        --reify "$<TARGET_FILE:reify>"
        --plugin-base "$<TARGET_FILE:test_rig_pose_base>"
        --plugin-rig-moved "$<TARGET_FILE:test_rig_pose_moved>"
        --plugin-ui-changed "$<TARGET_FILE:test_rig_pose_ui>"
        --repo "${CMAKE_SOURCE_DIR}"
    )
  else()
    add_test(NAME ae_renderer_rig_parity_test
      COMMAND ae_renderer_rig_parity_test
    )
  endif()
  set_tests_properties(ae_renderer_rig_parity_test PROPERTIES LABELS "gpu;vulkan;parity")
endif()
