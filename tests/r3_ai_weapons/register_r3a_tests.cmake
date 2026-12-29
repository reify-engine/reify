# tests/r3_ai_weapons/register_r3a_tests.cmake
# Registers Track R3-A AI Weapons plugins & tests without touching root CMakeLists.txt (0 conflicts with R3-B).
if(AE_BUILD_TESTS
   AND DEFINED AE_REPO_ROOT
   AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND TARGET ae_verify
   AND TARGET ae_sim
   AND NOT TARGET ae_r3a_ai_weapons_test)

  add_library(game_r3a_ref MODULE "${AE_REPO_ROOT}/tests/r3_ai_weapons/game_r3a_ref.cpp")
  ae_apply_det_flags(game_r3a_ref)
  if(NOT MSVC)
    target_compile_options(game_r3a_ref PRIVATE -Werror)
  endif()
  target_link_libraries(game_r3a_ref PRIVATE ae_core)
  set_target_properties(game_r3a_ref PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_r3a_mutated MODULE "${AE_REPO_ROOT}/tests/r3_ai_weapons/game_r3a_ref.cpp")
  ae_apply_det_flags(game_r3a_mutated)
  target_compile_definitions(game_r3a_mutated PRIVATE R3A_MUTATE_TICK17_ENT42=1)
  if(NOT MSVC)
    target_compile_options(game_r3a_mutated PRIVATE -Werror)
  endif()
  target_link_libraries(game_r3a_mutated PRIVATE ae_core)
  set_target_properties(game_r3a_mutated PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_r3a_buggy_fuzz MODULE "${AE_REPO_ROOT}/tests/r3_ai_weapons/game_r3a_ref.cpp")
  ae_apply_det_flags(game_r3a_buggy_fuzz)
  target_compile_definitions(game_r3a_buggy_fuzz PRIVATE R3A_FUZZ_BUG_COMBO=1)
  if(NOT MSVC)
    target_compile_options(game_r3a_buggy_fuzz PRIVATE -Werror)
  endif()
  target_link_libraries(game_r3a_buggy_fuzz PRIVATE ae_core)
  set_target_properties(game_r3a_buggy_fuzz PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_executable(ae_r3a_ai_weapons_test "${AE_REPO_ROOT}/tests/r3_ai_weapons/ae_r3a_ai_weapons_test.cpp")
  target_include_directories(ae_r3a_ai_weapons_test PRIVATE "${AE_MODULES_ROOT}/scene/include")
  if(NOT MSVC)
    target_compile_options(ae_r3a_ai_weapons_test PRIVATE -Wall -Wextra -Werror -O2)
  endif()
  target_link_libraries(ae_r3a_ai_weapons_test PRIVATE ae_verify ae_sim ae_core)
  add_dependencies(ae_r3a_ai_weapons_test reify ae_plugin_worker game_r3a_ref game_r3a_mutated game_r3a_buggy_fuzz)
  set_target_properties(ae_r3a_ai_weapons_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  enable_testing()
  add_test(NAME ae_r3a_ai_weapons_test
    COMMAND ae_r3a_ai_weapons_test
      --reify "$<TARGET_FILE:reify>"
      --ref-plugin "$<TARGET_FILE:game_r3a_ref>"
      --mut-plugin "$<TARGET_FILE:game_r3a_mutated>"
      --bug-plugin "$<TARGET_FILE:game_r3a_buggy_fuzz>"
  )
endif()
