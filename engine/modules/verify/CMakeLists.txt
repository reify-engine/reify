# engine/modules/verify/CMakeLists.txt — ae_verify + ae_plugin_worker + reify CLI (with 100% ae compat)
include(GNUInstallDirs)
find_package(PNG REQUIRED)
find_package(Threads REQUIRED)
ae_ensure_fastgltf()

add_library(ae_verify STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/formats.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/fuzzer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/diff.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/fuzzer_v3_mt.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/audit_stats.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/plugin_bridge.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/sandbox.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/gate.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/scene_manifest.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/anomaly_scanner.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/scan_sheet_png.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/deadline_analyzer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/obligations_verifier.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/affine_prover.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/spacetime_ledger.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/cli_registry.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/schemas.cpp"
)
target_include_directories(ae_verify
  PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${AE_MODULES_ROOT}/scene/include"
)
target_link_libraries(ae_verify PUBLIC
  ae_core
  ${CMAKE_DL_LIBS}
  PNG::PNG
  ae_fastgltf
  Threads::Threads
)
if(TARGET ae_sim)
  target_link_libraries(ae_verify PUBLIC ae_sim)
  target_compile_definitions(ae_verify PUBLIC AE_VERIFY_HAS_SIM=1)
endif()
target_compile_options(ae_verify PRIVATE -Wall -Wextra -Werror -O2)
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/deadline_analyzer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/obligations_verifier.cpp"
  PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off"
)
target_compile_features(ae_verify PUBLIC cxx_std_23)
target_compile_definitions(ae_verify PUBLIC
  AE_HAS_VERIFY=1
  AE_HAS_LIBPNG=1
  AE_HAS_FASTGLTF=1
  REIFY_VERSION_STRING="${PROJECT_VERSION}"
)

# Isolated child-process plugin worker (P0-11 & P0-12)
add_executable(ae_plugin_worker "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/plugin_worker.cpp")
target_link_libraries(ae_plugin_worker PRIVATE ae_verify)
target_compile_options(ae_plugin_worker PRIVATE -Wall -Wextra -Werror -O2)
target_compile_definitions(ae_plugin_worker PRIVATE
  REIFY_GIT_COMMIT="${REIFY_GIT_COMMIT}"
  REIFY_GIT_COMMIT_FULL="${REIFY_GIT_COMMIT_FULL}"
  REIFY_VERSION_STRING="${PROJECT_VERSION}"
)
set_target_properties(ae_plugin_worker PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Shared CLI objects compiled once for both official `reify` and 100% compatible `ae` executables
add_library(reify_cli_obj OBJECT
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/main.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/scaffolder.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/scene_manifest_gfx.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/vision_sheet.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/why_causal_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/why_invisible.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/fork_patch.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/sdk_build_fingerprint.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/sdk_modules_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/scan_gpu_radar.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/scan_explore_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/sweep_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/deadline_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/obligations_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/jit_multiverse_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/consensus_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/prove_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/query_causal_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/continuum_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/chrono_crowd_cli.cpp"
)
target_include_directories(reify_cli_obj PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${AE_MODULES_ROOT}/core/include"
  "${AE_MODULES_ROOT}/sim/include"
  "${AE_MODULES_ROOT}/scene/include"
)
target_link_libraries(reify_cli_obj PRIVATE PNG::PNG)
target_compile_options(reify_cli_obj PRIVATE -Wall -Wextra -Werror -O2)
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/vision_sheet.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/why_invisible.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/fork_patch.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/scan_gpu_radar.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/scan_explore_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/sweep_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/deadline_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/obligations_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/jit_multiverse_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/consensus_cli.cpp"
  PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off"
)
set(_ae_v02_det_opts
  -fno-fast-math
  -ffp-contract=off
  -fno-associative-math
  -fno-reciprocal-math
  -fno-unsafe-math-optimizations
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  list(APPEND _ae_v02_det_opts -mno-fma)
endif()
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/affine_prover.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/verify/spacetime_ledger.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/prove_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/query_causal_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/continuum_cli.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/chrono_crowd_cli.cpp"
  PROPERTIES COMPILE_OPTIONS "${_ae_v02_det_opts}"
)
target_compile_definitions(reify_cli_obj PRIVATE
  REIFY_GIT_COMMIT="${REIFY_GIT_COMMIT}"
  REIFY_GIT_COMMIT_FULL="${REIFY_GIT_COMMIT_FULL}"
  REIFY_VERSION_STRING="${PROJECT_VERSION}"
)
if(TARGET ae_sim)
  target_compile_definitions(reify_cli_obj PRIVATE AE_VERIFY_HAS_SIM=1)
endif()
target_compile_features(reify_cli_obj PRIVATE cxx_std_23)

# Official Reify v1.0 deterministic headless CLI (`reify`)
add_executable(reify $<TARGET_OBJECTS:reify_cli_obj>)
target_link_libraries(reify PRIVATE ae_verify)
add_dependencies(reify ae_plugin_worker)
set_target_properties(reify PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# 100% backward-compatible `ae` CLI executable
add_executable(ae $<TARGET_OBJECTS:reify_cli_obj>)
target_link_libraries(ae PRIVATE ae_verify)
add_dependencies(ae ae_plugin_worker)
set_target_properties(ae PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

install(TARGETS reify ae ae_plugin_worker
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

# R0-Core permanent ABI v3 roundtrip & CE-1..CE-7 adversarial counterexample tests (in-tree only)
if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT)
  add_library(game_v3_full MODULE "${AE_REPO_ROOT}/tests/e5_verify/plugins/game_v3_full.cpp")
  target_link_libraries(game_v3_full PRIVATE ae_core)
  ae_apply_det_flags(game_v3_full)
  target_compile_options(game_v3_full PRIVATE -Wall -Wextra -Werror -O2)
  set_target_properties(game_v3_full PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_v3_paused_queue MODULE "${AE_REPO_ROOT}/tests/e5_verify/plugins/game_v3_full.cpp")
  target_link_libraries(game_v3_paused_queue PRIVATE ae_core)
  target_compile_definitions(game_v3_paused_queue PRIVATE TEST_V3_NO_PAUSED_CALLBACK=1)
  ae_apply_det_flags(game_v3_paused_queue)
  target_compile_options(game_v3_paused_queue PRIVATE -Wall -Wextra -Werror -O2)
  set_target_properties(game_v3_paused_queue PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_executable(ae_r0_abi_v3_test "${AE_REPO_ROOT}/tests/e5_verify/ae_r0_abi_v3_test.cpp")
  target_link_libraries(ae_r0_abi_v3_test PRIVATE ae_verify)
  target_compile_options(ae_r0_abi_v3_test PRIVATE -Wall -Wextra -Werror -O2)
  add_dependencies(ae_r0_abi_v3_test reify game_v3_full game_v3_paused_queue)
  set_target_properties(ae_r0_abi_v3_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  enable_testing()
  add_test(NAME ae_r0_abi_v3_test
    COMMAND ae_r0_abi_v3_test
      "$<TARGET_FILE:reify>"
      "$<TARGET_FILE:game_v3_full>"
      "$<TARGET_FILE:game_v3_paused_queue>"
  )

  add_executable(ae_r0_counterexample_suite "${AE_REPO_ROOT}/tests/e5_verify/ae_r0_counterexample_suite.cpp")
  target_include_directories(ae_r0_counterexample_suite PRIVATE "${AE_MODULES_ROOT}/scene/include")
  target_link_libraries(ae_r0_counterexample_suite PRIVATE ae_verify)
  target_compile_options(ae_r0_counterexample_suite PRIVATE -Wall -Wextra -Werror -O2)
  add_dependencies(ae_r0_counterexample_suite reify game_v3_full)
  set_target_properties(ae_r0_counterexample_suite PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_r0_counterexample_suite
    COMMAND ae_r0_counterexample_suite
      "$<TARGET_FILE:reify>"
      "$<TARGET_FILE:game_v3_full>"
  )

  # Wave 1 C05: Non-combat genre-neutral plugin + single-entry schema & LSS2+WAL exit-gate suite
  # Deferred registration runs after ae_session is declared without touching root CMakeLists.txt.
  add_library(game_c05_noncombat MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c05_noncombat.cpp")
  target_link_libraries(game_c05_noncombat PRIVATE ae_core)
  target_compile_options(game_c05_noncombat PRIVATE -Wall -Wextra -Werror -O2)
  target_compile_features(game_c05_noncombat PRIVATE cxx_std_23)
  set_target_properties(game_c05_noncombat PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  function(_ae_register_c05_schema_wal_test)
    if(TARGET ae_session AND TARGET ae_verify AND TARGET reify AND TARGET game_v3_full AND TARGET game_c05_noncombat)
      add_executable(ae_c05_schema_wal_test "${AE_REPO_ROOT}/tests/verify/ae_c05_schema_wal_test.cpp")
      target_link_libraries(ae_c05_schema_wal_test PRIVATE ae_verify ae_session)
      target_compile_options(ae_c05_schema_wal_test PRIVATE -Wall -Wextra -Werror -O2)
      target_compile_features(ae_c05_schema_wal_test PRIVATE cxx_std_23)
      add_dependencies(ae_c05_schema_wal_test reify game_v3_full game_c05_noncombat)
      set_target_properties(ae_c05_schema_wal_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c05_schema_wal_test
        COMMAND ae_c05_schema_wal_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_v3_full>"
          "$<TARGET_FILE:game_c05_noncombat>"
          "${AE_REPO_ROOT}"
          "${CMAKE_CXX_COMPILER}"
      )
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c05_schema_wal_test)

  # Wave 3 C13: Why-Silent & Why-Ignored reverse causal audio/input tracer exit-gate suite
  add_library(game_c13_why_causal MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c13_why_causal.cpp")
  target_link_libraries(game_c13_why_causal PRIVATE ae_core)
  target_compile_options(game_c13_why_causal PRIVATE -Wall -Wextra -Werror -O2)
  target_compile_features(game_c13_why_causal PRIVATE cxx_std_23)
  set_target_properties(game_c13_why_causal PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  function(_ae_register_c13_why_silent_ignored_test)
    if(TARGET ae_session AND TARGET ae_audio_device AND TARGET ae_platform AND TARGET ae_ui
       AND TARGET ae_verify AND TARGET reify AND TARGET game_c13_why_causal)
      add_executable(ae_c13_why_silent_ignored_test "${AE_REPO_ROOT}/tests/verify/ae_c13_why_silent_ignored_test.cpp")
      target_link_libraries(ae_c13_why_silent_ignored_test PRIVATE
        ae_verify ae_session ae_audio_device ae_platform ae_ui
      )
      target_compile_options(ae_c13_why_silent_ignored_test PRIVATE -Wall -Wextra -Werror -O2)
      target_compile_features(ae_c13_why_silent_ignored_test PRIVATE cxx_std_23)
      add_dependencies(ae_c13_why_silent_ignored_test reify game_c13_why_causal)
      set_target_properties(ae_c13_why_silent_ignored_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c13_why_silent_ignored_test
        COMMAND ae_c13_why_silent_ignored_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_c13_why_causal>"
      )
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c13_why_silent_ignored_test)

  # Wave 3 C15: Zero-button AI Vision Sheets (--sheet turntable & motion-strip) + Skinned GLB Manifest
  add_library(game_c15_vision_sheet MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c15_vision_sheet.cpp")
  target_link_libraries(game_c15_vision_sheet PRIVATE ae_core)
  target_compile_options(game_c15_vision_sheet PRIVATE -Wall -Wextra -Werror -O2 -fno-fast-math -ffp-contract=off)
  target_compile_features(game_c15_vision_sheet PRIVATE cxx_std_23)
  set_target_properties(game_c15_vision_sheet PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  function(_ae_register_c15_vision_sheet_test)
    if(TARGET ae_verify AND TARGET ae_gfx AND TARGET ae_geo AND TARGET reify AND TARGET game_c15_vision_sheet AND NOT APPLE)
      add_executable(ae_c15_vision_sheet_test "${AE_REPO_ROOT}/tests/verify/ae_c15_vision_sheet_test.cpp")
      target_link_libraries(ae_c15_vision_sheet_test PRIVATE ae_verify ae_gfx ae_geo)
      target_compile_options(ae_c15_vision_sheet_test PRIVATE -Wall -Wextra -Werror -O2 -fno-fast-math -ffp-contract=off)
      target_compile_features(ae_c15_vision_sheet_test PRIVATE cxx_std_23)
      add_dependencies(ae_c15_vision_sheet_test reify game_c15_vision_sheet)
      set_target_properties(ae_c15_vision_sheet_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c15_vision_sheet_test
        COMMAND ae_c15_vision_sheet_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_c15_vision_sheet>"
          "${AE_REPO_ROOT}"
      )
      set_tests_properties(ae_c15_vision_sheet_test PROPERTIES RUN_SERIAL TRUE)
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c15_vision_sheet_test)

  # Wave 3 C17: Parallel Mid-Tick Surgical Diff (`reify fork-patch`), Zero-Copy Hot-Swap,
  #             GLSL Shader Hot-Swap & Single-Source Dual-Binding (`AE_LINK_MODE_MONOLITHIC`)
  add_library(game_c17_surgical_before MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c17_surgical.cpp")
  target_link_libraries(game_c17_surgical_before PRIVATE ae_core)
  ae_apply_det_flags(game_c17_surgical_before)
  target_compile_options(game_c17_surgical_before PRIVATE -Werror -O2)
  set_target_properties(game_c17_surgical_before PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_c17_surgical_after MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c17_surgical.cpp")
  target_link_libraries(game_c17_surgical_after PRIVATE ae_core)
  ae_apply_det_flags(game_c17_surgical_after)
  target_compile_definitions(game_c17_surgical_after PRIVATE TEST_C17_PATCH_VARIANT=1)
  target_compile_options(game_c17_surgical_after PRIVATE -Werror -O2)
  set_target_properties(game_c17_surgical_after PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_c17_surgical_v2 MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c17_surgical.cpp")
  target_link_libraries(game_c17_surgical_v2 PRIVATE ae_core)
  ae_apply_det_flags(game_c17_surgical_v2)
  target_compile_definitions(game_c17_surgical_v2 PRIVATE TEST_C17_SCHEMA_V2=1)
  target_compile_options(game_c17_surgical_v2 PRIVATE -Werror -O2)
  set_target_properties(game_c17_surgical_v2 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  function(_ae_register_c17_fork_patch_monolithic_test)
    if(TARGET ae_verify AND TARGET ae_session AND TARGET reify
       AND TARGET game_c17_surgical_before AND TARGET game_c17_surgical_after AND TARGET game_c17_surgical_v2)
      reify_game_monolithic(
        NAME ae_c17_monolithic_runner
        MODULES core
        GAME_SOURCES "${AE_REPO_ROOT}/tests/verify/plugins/game_c17_surgical.cpp"
        HOST_SOURCES "${AE_REPO_ROOT}/tests/verify/ae_c17_monolithic_runner.cpp"
      )
      target_compile_options(ae_c17_monolithic_runner PRIVATE -Werror -O2)

      add_executable(ae_c17_fork_patch_monolithic_test "${AE_REPO_ROOT}/tests/verify/ae_c17_fork_patch_monolithic_test.cpp")
      target_link_libraries(ae_c17_fork_patch_monolithic_test PRIVATE ae_verify ae_session)
      if(TARGET ae_gfx AND NOT APPLE)
        target_link_libraries(ae_c17_fork_patch_monolithic_test PRIVATE ae_gfx)
        target_compile_definitions(ae_c17_fork_patch_monolithic_test PRIVATE AE_C17_TEST_HAS_VULKAN=1)
      endif()
      ae_apply_det_flags(ae_c17_fork_patch_monolithic_test)
      target_compile_options(ae_c17_fork_patch_monolithic_test PRIVATE -Werror -O2)
      add_dependencies(ae_c17_fork_patch_monolithic_test
        reify
        game_c17_surgical_before
        game_c17_surgical_after
        game_c17_surgical_v2
        ae_c17_monolithic_runner
      )
      set_target_properties(ae_c17_fork_patch_monolithic_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c17_fork_patch_monolithic_test
        COMMAND ae_c17_fork_patch_monolithic_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_c17_surgical_before>"
          "$<TARGET_FILE:game_c17_surgical_after>"
          "$<TARGET_FILE:game_c17_surgical_v2>"
          "$<TARGET_FILE:ae_c17_monolithic_runner>"
          "${AE_REPO_ROOT}"
          "${CMAKE_CXX_COMPILER}"
      )
      set_tests_properties(ae_c17_fork_patch_monolithic_test PROPERTIES RUN_SERIAL TRUE)
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c17_fork_patch_monolithic_test)

  # Wave 4 C23: Modular SDK isolation, accurate incremental fingerprint, 4-proc atomic cache & diff chain hash
  add_library(game_c23_diff_base MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c23_diff_chain.cpp")
  target_link_libraries(game_c23_diff_base PRIVATE ae_core)
  ae_apply_det_flags(game_c23_diff_base)
  target_compile_definitions(game_c23_diff_base PRIVATE TEST_C23_MODE=0)
  target_compile_options(game_c23_diff_base PRIVATE -Werror -O2)
  set_target_properties(game_c23_diff_base PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_c23_diff_init MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c23_diff_chain.cpp")
  target_link_libraries(game_c23_diff_init PRIVATE ae_core)
  ae_apply_det_flags(game_c23_diff_init)
  target_compile_definitions(game_c23_diff_init PRIVATE TEST_C23_MODE=1)
  target_compile_options(game_c23_diff_init PRIVATE -Werror -O2)
  set_target_properties(game_c23_diff_init PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_c23_diff_chain MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c23_diff_chain.cpp")
  target_link_libraries(game_c23_diff_chain PRIVATE ae_core)
  ae_apply_det_flags(game_c23_diff_chain)
  target_compile_definitions(game_c23_diff_chain PRIVATE TEST_C23_MODE=2)
  target_compile_options(game_c23_diff_chain PRIVATE -Werror -O2)
  set_target_properties(game_c23_diff_chain PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  function(_ae_register_c23_modular_sdk_test)
    if(TARGET ae_verify AND TARGET ae_geo AND TARGET reify
       AND TARGET game_c23_diff_base AND TARGET game_c23_diff_init AND TARGET game_c23_diff_chain)
      add_executable(ae_c23_modular_sdk_test "${AE_REPO_ROOT}/tests/verify/ae_c23_modular_sdk_test.cpp")
      target_link_libraries(ae_c23_modular_sdk_test PRIVATE ae_verify ae_geo)
      ae_apply_det_flags(ae_c23_modular_sdk_test)
      target_compile_options(ae_c23_modular_sdk_test PRIVATE -Werror -O2)
      add_dependencies(ae_c23_modular_sdk_test
        reify
        game_c23_diff_base
        game_c23_diff_init
        game_c23_diff_chain
      )
      set_target_properties(ae_c23_modular_sdk_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c23_modular_sdk_test
        COMMAND ae_c23_modular_sdk_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_c23_diff_base>"
          "$<TARGET_FILE:game_c23_diff_init>"
          "$<TARGET_FILE:game_c23_diff_chain>"
          "${CMAKE_BINARY_DIR}"
          "${CMAKE_C_COMPILER}"
          "${CMAKE_CXX_COMPILER}"
      )
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c23_modular_sdk_test)

  # Wave 3 C14: `reify scan` 2-tier temporal physical anomaly radar & `reify explore` CoW+Merkle BFS
  add_library(game_c14_scan_clean MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c14_scan.cpp")
  target_link_libraries(game_c14_scan_clean PRIVATE ae_core)
  ae_apply_det_flags(game_c14_scan_clean)
  target_compile_definitions(game_c14_scan_clean PRIVATE TEST_C14_INJECT_ANOMALIES=0)
  target_compile_options(game_c14_scan_clean PRIVATE -Werror -O2)
  set_target_properties(game_c14_scan_clean PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_c14_scan_injected MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c14_scan.cpp")
  target_link_libraries(game_c14_scan_injected PRIVATE ae_core)
  ae_apply_det_flags(game_c14_scan_injected)
  target_compile_definitions(game_c14_scan_injected PRIVATE TEST_C14_INJECT_ANOMALIES=1)
  target_compile_options(game_c14_scan_injected PRIVATE -Werror -O2)
  set_target_properties(game_c14_scan_injected PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  add_library(game_c14_explore_maze MODULE "${AE_REPO_ROOT}/tests/verify/plugins/game_c14_explore_maze.cpp")
  target_link_libraries(game_c14_explore_maze PRIVATE ae_core)
  ae_apply_det_flags(game_c14_explore_maze)
  target_compile_options(game_c14_explore_maze PRIVATE -Werror -O2)
  set_target_properties(game_c14_explore_maze PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    PREFIX "lib"
  )

  function(_ae_register_c14_scan_explore_test)
    if(TARGET ae_verify AND TARGET ae_sim AND TARGET reify
       AND TARGET game_c14_scan_clean AND TARGET game_c14_scan_injected AND TARGET game_c14_explore_maze)
      add_executable(ae_c14_scan_explore_test "${AE_REPO_ROOT}/tests/verify/ae_c14_scan_explore_test.cpp")
      target_link_libraries(ae_c14_scan_explore_test PRIVATE ae_verify ae_sim)
      if(TARGET ae_gfx AND NOT APPLE)
        target_compile_definitions(ae_c14_scan_explore_test PRIVATE AE_C14_TEST_HAS_GFX=1)
      endif()
      ae_apply_det_flags(ae_c14_scan_explore_test)
      target_compile_options(ae_c14_scan_explore_test PRIVATE -Werror -O2)
      add_dependencies(ae_c14_scan_explore_test
        reify
        game_c14_scan_clean
        game_c14_scan_injected
        game_c14_explore_maze
      )
      set_target_properties(ae_c14_scan_explore_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c14_scan_explore_test
        COMMAND ae_c14_scan_explore_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_c14_scan_clean>"
          "$<TARGET_FILE:game_c14_scan_injected>"
          "$<TARGET_FILE:game_c14_explore_maze>"
          "${AE_REPO_ROOT}"
      )
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c14_scan_explore_test)

  # Wave 5 C24: 3,072-Entity High-Density Composite Endurance & Showcase Suite
  # Runs full CPU+GPU suite on Linux Vulkan, and full 3,072-entity CPU endurance suite on Apple Silicon.
  function(_ae_register_c24_composite_endurance_test)
    if(TARGET ae_verify AND TARGET ae_sim AND TARGET ae_physics AND TARGET ae_geo AND TARGET ae_anim
       AND TARGET ae_audio AND TARGET ae_world AND TARGET ae_session AND TARGET ae_ui AND TARGET ae_vfx
       AND TARGET game_r1a_runtime)
      add_executable(ae_c24_composite_endurance_test "${AE_REPO_ROOT}/tests/verify/ae_c24_composite_endurance_test.cpp")
      target_link_libraries(ae_c24_composite_endurance_test PRIVATE
        ae_verify ae_sim ae_physics ae_geo ae_anim ae_audio ae_world ae_session ae_ui ae_vfx
      )
      if(TARGET ae_gfx AND NOT APPLE)
        target_link_libraries(ae_c24_composite_endurance_test PRIVATE ae_gfx)
      endif()
      ae_apply_det_flags(ae_c24_composite_endurance_test)
      target_compile_options(ae_c24_composite_endurance_test PRIVATE -O3 -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
      add_dependencies(ae_c24_composite_endurance_test game_r1a_runtime)
      set_target_properties(ae_c24_composite_endurance_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c24_composite_endurance_test
        COMMAND ae_c24_composite_endurance_test "$<TARGET_FILE:game_r1a_runtime>"
      )
      set_tests_properties(ae_c24_composite_endurance_test PROPERTIES RUN_SERIAL TRUE)
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c24_composite_endurance_test)

  # CLI & Verification Determinism Regression Suite
  function(_ae_register_purity_lane4b_test)
    if(TARGET ae_verify AND TARGET reify AND TARGET game_v3_full AND TARGET game_c13_why_causal)
      add_executable(ae_purity_lane4b_test "${AE_REPO_ROOT}/tests/verify/ae_purity_lane4b_test.cpp")
      target_link_libraries(ae_purity_lane4b_test PRIVATE ae_verify)
      target_compile_options(ae_purity_lane4b_test PRIVATE -Wall -Wextra -Werror -O2)
      target_compile_features(ae_purity_lane4b_test PRIVATE cxx_std_23)
      add_dependencies(ae_purity_lane4b_test reify game_v3_full game_c13_why_causal)
      set_target_properties(ae_purity_lane4b_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_purity_lane4b_test
        COMMAND ae_purity_lane4b_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_v3_full>"
          "$<TARGET_FILE:game_c13_why_causal>"
          "${AE_REPO_ROOT}"
          "${CMAKE_CXX_COMPILER}"
          "$<TARGET_FILE:ae_core>"
      )
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_purity_lane4b_test)

  # Stage 1 Worker B (v0.2): cut_desc_v1.h + `reify deadline` + `reify obligations` exit-gate suite
  function(_ae_register_v02_cut_deadline_obligations_test)
    if(TARGET ae_verify AND TARGET ae_anim AND TARGET reify AND TARGET game_v3_full)
      add_executable(ae_v02_cut_deadline_obligations_test
        "${AE_REPO_ROOT}/tests/verify/ae_v02_cut_deadline_obligations_test.cpp"
      )
      target_link_libraries(ae_v02_cut_deadline_obligations_test PRIVATE ae_verify ae_anim ae_core)
      ae_apply_det_flags(ae_v02_cut_deadline_obligations_test)
      target_compile_options(ae_v02_cut_deadline_obligations_test PRIVATE -Wall -Wextra -Werror -O2)
      target_compile_features(ae_v02_cut_deadline_obligations_test PRIVATE cxx_std_23)
      add_dependencies(ae_v02_cut_deadline_obligations_test reify game_v3_full)
      set_target_properties(ae_v02_cut_deadline_obligations_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_v02_cut_deadline_obligations_test
        COMMAND ae_v02_cut_deadline_obligations_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_v3_full>"
          "${AE_REPO_ROOT}"
          "${CMAKE_C_COMPILER}"
          "${CMAKE_CXX_COMPILER}"
      )
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_v02_cut_deadline_obligations_test)

  # Stage 1 Worker D (v0.2): ULP Affine Continuous Interval Prover (`reify prove`) &
  # Algebraic Spacetime Columnar Ledger (`reify query-causal`)
  add_executable(ae_v02_prove_ledger_test "${AE_REPO_ROOT}/tests/verify/ae_v02_prove_ledger_test.cpp")
  target_link_libraries(ae_v02_prove_ledger_test PRIVATE ae_verify)
  ae_apply_det_flags(ae_v02_prove_ledger_test)
  target_compile_options(ae_v02_prove_ledger_test PRIVATE -Werror -O2)
  add_dependencies(ae_v02_prove_ledger_test reify)
  set_target_properties(ae_v02_prove_ledger_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_v02_prove_ledger_test
    COMMAND ae_v02_prove_ledger_test "$<TARGET_FILE:reify>"
  )
endif()

if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/tests/r2_runtime/register_r2a_tests.cmake")
  include("${AE_REPO_ROOT}/tests/r2_runtime/register_r2a_tests.cmake")
endif()

if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/tests/r3_ai_weapons/register_r3a_tests.cmake")
  include("${AE_REPO_ROOT}/tests/r3_ai_weapons/register_r3a_tests.cmake")
endif()
