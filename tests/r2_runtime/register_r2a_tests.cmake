# tests/r2_runtime/register_r2a_tests.cmake
# Registers Track R2-A tests without modifying root CMakeLists.txt (0 merge conflicts with R2-B).
if(AE_BUILD_TESTS
   AND DEFINED AE_REPO_ROOT
   AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND TARGET ae_session
   AND TARGET ae_geo
   AND TARGET ae_verify
   AND NOT TARGET ae_r2a_save_diag_assets_test)

  add_library(game_r2a_migrate MODULE "${AE_REPO_ROOT}/tests/r2_runtime/game_r2a_migrate.cpp")
  ae_apply_det_flags(game_r2a_migrate)
  if(NOT MSVC)
    target_compile_options(game_r2a_migrate PRIVATE -Werror)
  endif()
  target_link_libraries(game_r2a_migrate PRIVATE ae_core)
  set_target_properties(game_r2a_migrate PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_executable(ae_r2a_save_diag_assets_test "${AE_REPO_ROOT}/tests/r2_runtime/ae_r2a_save_diag_assets_test.cpp")
  ae_apply_det_flags(ae_r2a_save_diag_assets_test)
  if(NOT MSVC)
    target_compile_options(ae_r2a_save_diag_assets_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_r2a_save_diag_assets_test PRIVATE ae_session ae_geo ae_verify ae_core)
  add_dependencies(ae_r2a_save_diag_assets_test game_r2a_migrate reify ae_plugin_worker)
  set_target_properties(ae_r2a_save_diag_assets_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  enable_testing()
  add_test(NAME ae_r2a_save_diag_assets_test
    COMMAND ae_r2a_save_diag_assets_test
      --plugin "$<TARGET_FILE:game_r2a_migrate>"
      --reify "$<TARGET_FILE:reify>"
  )
endif()

if(AE_BUILD_TESTS
   AND DEFINED AE_REPO_ROOT
   AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND TARGET ae_physics
   AND TARGET ae_session
   AND TARGET ae_sim
   AND TARGET ae_core
   AND NOT TARGET ae_r2a_physics_session_determinism_test)

  add_library(game_r2a_lifecycle_probe MODULE "${AE_REPO_ROOT}/tests/r2_runtime/game_r2a_lifecycle_probe.cpp")
  ae_apply_det_flags(game_r2a_lifecycle_probe)
  if(NOT MSVC)
    target_compile_options(game_r2a_lifecycle_probe PRIVATE -Werror)
  endif()
  target_link_libraries(game_r2a_lifecycle_probe PRIVATE ae_core)
  set_target_properties(game_r2a_lifecycle_probe PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_executable(ae_r2a_physics_session_determinism_test
    "${AE_REPO_ROOT}/tests/r2_runtime/ae_r2a_physics_session_determinism_test.cpp")
  ae_apply_det_flags(ae_r2a_physics_session_determinism_test)
  if(NOT MSVC)
    target_compile_options(ae_r2a_physics_session_determinism_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_r2a_physics_session_determinism_test PRIVATE ae_physics ae_session ae_sim ae_core)
  add_dependencies(ae_r2a_physics_session_determinism_test game_r2a_lifecycle_probe)
  set_target_properties(ae_r2a_physics_session_determinism_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  enable_testing()
  add_test(NAME ae_r2a_physics_session_determinism_test
    COMMAND ae_r2a_physics_session_determinism_test
      --plugin "$<TARGET_FILE:game_r2a_lifecycle_probe>"
  )
endif()
