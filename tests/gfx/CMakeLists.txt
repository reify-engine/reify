# tests/gfx/CMakeLists.txt — Reify Graphics Verification Suite
# Cross-platform synthetic verification for:
#   - Zero implicit directional sun when no directional light is submitted
#   - Unified clustered local light shadow atlas (Point + Spot) on Metal & Vulkan T1/T2/T3
#   - Custom MSL material shader slots & full-screen post-process pass (macOS Metal)

if(NOT AE_BUILD_TESTS)
  return()
endif()

if(TARGET ae_gfx AND NOT TARGET ae_v011_gfx_light_shader_test)
  add_executable(ae_v011_gfx_light_shader_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_v011_gfx_light_shader_test.cpp"
  )
  target_compile_features(ae_v011_gfx_light_shader_test PRIVATE cxx_std_23)
  target_compile_options(ae_v011_gfx_light_shader_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter
  )
  target_link_libraries(ae_v011_gfx_light_shader_test PRIVATE
    ae_gfx
  )
  set_target_properties(ae_v011_gfx_light_shader_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_v011_gfx_light_shader_test
    COMMAND ae_v011_gfx_light_shader_test
  )
  if(APPLE)
    set_tests_properties(ae_v011_gfx_light_shader_test PROPERTIES
      LABELS "gpu;metal;v011"
      RUN_SERIAL TRUE
    )
  else()
    set_tests_properties(ae_v011_gfx_light_shader_test PROPERTIES
      LABELS "gpu;vulkan;v011"
    )
  endif()
endif()

if(TARGET ae_gfx AND NOT TARGET ae_v012_gfx_light_bsdf_aa_test)
  add_executable(ae_v012_gfx_light_bsdf_aa_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_v012_gfx_light_bsdf_aa_test.cpp"
  )
  target_compile_features(ae_v012_gfx_light_bsdf_aa_test PRIVATE cxx_std_23)
  target_compile_options(ae_v012_gfx_light_bsdf_aa_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter
  )
  target_link_libraries(ae_v012_gfx_light_bsdf_aa_test PRIVATE
    ae_gfx
  )
  set_target_properties(ae_v012_gfx_light_bsdf_aa_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_v012_gfx_light_bsdf_aa_test
    COMMAND ae_v012_gfx_light_bsdf_aa_test
  )
  if(APPLE)
    set_tests_properties(ae_v012_gfx_light_bsdf_aa_test PROPERTIES
      LABELS "gpu;metal;v012"
      RUN_SERIAL TRUE
    )
  else()
    set_tests_properties(ae_v012_gfx_light_bsdf_aa_test PROPERTIES
      LABELS "gpu;vulkan;v012"
    )
  endif()
endif()

if(TARGET ae_gfx AND TARGET ae_geo AND NOT TARGET ae_v012_skin8_morph_vkcustom_test)
  add_executable(ae_v012_skin8_morph_vkcustom_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_v012_skin8_morph_vkcustom_test.cpp"
  )
  target_compile_features(ae_v012_skin8_morph_vkcustom_test PRIVATE cxx_std_23)
  target_compile_options(ae_v012_skin8_morph_vkcustom_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter
  )
  target_link_libraries(ae_v012_skin8_morph_vkcustom_test PRIVATE
    ae_gfx
    ae_geo
  )
  set_target_properties(ae_v012_skin8_morph_vkcustom_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_v012_skin8_morph_vkcustom_test
    COMMAND ae_v012_skin8_morph_vkcustom_test
  )
  if(APPLE)
    set_tests_properties(ae_v012_skin8_morph_vkcustom_test PROPERTIES
      LABELS "gpu;metal;v012"
      RUN_SERIAL TRUE
    )
  else()
    set_tests_properties(ae_v012_skin8_morph_vkcustom_test PROPERTIES
      LABELS "gpu;vulkan;v012"
    )
  endif()
endif()

if(TARGET ae_gfx AND TARGET ae_geo AND NOT TARGET ae_purity_lane4a_test)
  add_executable(ae_purity_lane4a_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_purity_lane4a_test.cpp"
  )
  target_compile_features(ae_purity_lane4a_test PRIVATE cxx_std_23)
  target_compile_options(ae_purity_lane4a_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter
  )
  target_link_libraries(ae_purity_lane4a_test PRIVATE
    ae_gfx
    ae_geo
  )
  set_target_properties(ae_purity_lane4a_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_purity_lane4a_test
    COMMAND ae_purity_lane4a_test
  )
  if(APPLE)
    set_tests_properties(ae_purity_lane4a_test PROPERTIES
      LABELS "gpu;metal;purity"
      RUN_SERIAL TRUE
    )
  else()
    set_tests_properties(ae_purity_lane4a_test PROPERTIES
      LABELS "gpu;vulkan;purity"
    )
  endif()
endif()
