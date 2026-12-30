# tests/verify/register_watchman_mutant_test.cmake
# Gate 1: Registers `ae_watchman_mutant_suite_test` in CTest (M1..M7 Watchman Killed-Mutant Suite).
if(AE_BUILD_TESTS
   AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR
   AND TARGET reify
   AND TARGET ae_verify
   AND TARGET ae_physics
   AND TARGET ae_core
   AND NOT TARGET ae_watchman_mutant_suite_test)

  add_executable(ae_watchman_mutant_suite_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/ae_watchman_mutant_suite_test.cpp"
  )
  ae_apply_det_flags(ae_watchman_mutant_suite_test)
  if(NOT MSVC)
    target_compile_options(ae_watchman_mutant_suite_test PRIVATE -Wall -Wextra -Werror)
  endif()
  target_link_libraries(ae_watchman_mutant_suite_test PRIVATE ae_verify ae_physics ae_core)
  if(TARGET ae_gfx)
    target_compile_definitions(ae_watchman_mutant_suite_test PRIVATE AE_WATCHMAN_HAS_GFX=1)
  endif()
  add_dependencies(ae_watchman_mutant_suite_test reify ae_plugin_worker)
  set_target_properties(ae_watchman_mutant_suite_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  enable_testing()
  add_test(NAME ae_watchman_mutant_suite_test
    COMMAND ae_watchman_mutant_suite_test
      --reify "$<TARGET_FILE:reify>"
      --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
      --compiler "${CMAKE_CXX_COMPILER}"
  )
endif()
