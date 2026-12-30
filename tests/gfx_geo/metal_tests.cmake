# tests/gfx_geo/metal_tests.cmake — Apple Silicon Metal T1 backend parity tests
if(APPLE AND TARGET ae_gfx AND TARGET ae_verify AND TARGET ae_ui AND NOT TARGET ae_metal_parity_test)
  add_executable(ae_metal_parity_test
    "${CMAKE_CURRENT_LIST_DIR}/ae_metal_parity_test.cpp"
    "${CMAKE_SOURCE_DIR}/engine/modules/verify/src/cli/scene_manifest_gfx.cpp"
  )
  target_compile_features(ae_metal_parity_test PRIVATE cxx_std_23)
  target_compile_options(ae_metal_parity_test PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter
  )
  target_link_libraries(ae_metal_parity_test PRIVATE
    ae_gfx
    ae_verify
    ae_ui
  )
  if(TARGET ae_geo)
    target_link_libraries(ae_metal_parity_test PRIVATE ae_geo)
  endif()
  if(TARGET ae_anim)
    target_link_libraries(ae_metal_parity_test PRIVATE ae_anim)
  endif()
  set_target_properties(ae_metal_parity_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_metal_parity_test
    COMMAND ae_metal_parity_test
  )
  set_tests_properties(ae_metal_parity_test PROPERTIES LABELS "gpu;metal")
endif()
