# Unified Agent-Engine (Reify) Root CMakeLists.txt
# Zero-bloat selective module factory (cmake/ae_factory.cmake) + single pinned third-party registry (cmake/ae_third_party.cmake).
# Strict dependency rule: engine/ and root CMakeLists.txt NEVER hardcode or reverse-reference games/.
cmake_minimum_required(VERSION 3.24)
project(Reify VERSION 0.2.0 LANGUAGES C CXX)

if(APPLE)
  enable_language(OBJCXX)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED OFF)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(AE_BUILD_RT_GFX_ONLY "Build only engine/rt_gfx static library and SPIR-V shaders" OFF)
option(AE_ENABLE_RT_GFX "Enable engine/rt_gfx Vulkan 1.4 RTGI core alongside unified modules" OFF)
option(AE_BUILD_TESTS "Build deterministic tests for active/requested modules only" ON)
set(AE_GAME_DIRS "" CACHE STRING "Optional semicolon-separated paths to external game directories")
set(AE_ENABLED_MODULES "" CACHE STRING "Optional explicit list of unified engine modules to enable")
set(AE_MODULES "" CACHE STRING "Alias for AE_ENABLED_MODULES")
option(REIFY_ALLOW_SANITIZED_SDK_INSTALL "Allow installing sanitizer-instrumented SDK (local debug only)" OFF)

# Embed Git commit SHA (12-char short & 40-char full) into CLI, worker, and <SDK>/REIFY_SDK_VERSION.json
# Supports explicit -DREIFY_GIT_COMMIT=... / -DREIFY_GIT_COMMIT_FULL=... cache overrides for .git-less builds.
set(REIFY_GIT_COMMIT "" CACHE STRING "12-char Git commit SHA override for SDK version metadata")
set(REIFY_GIT_COMMIT_FULL "" CACHE STRING "40-char Git commit SHA override for SDK version metadata")
find_package(Git QUIET)
if(Git_FOUND AND ("${REIFY_GIT_COMMIT}" STREQUAL "" OR "${REIFY_GIT_COMMIT}" STREQUAL "unknown"
                  OR "${REIFY_GIT_COMMIT_FULL}" STREQUAL "" OR "${REIFY_GIT_COMMIT_FULL}" STREQUAL "unknown"))
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse --short=12 HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE _reify_git_short
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _reify_git_short_rc
  )
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE _reify_git_full
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _reify_git_full_rc
  )
  if(("${REIFY_GIT_COMMIT}" STREQUAL "" OR "${REIFY_GIT_COMMIT}" STREQUAL "unknown")
     AND _reify_git_short_rc EQUAL 0 AND NOT "${_reify_git_short}" STREQUAL "")
    set(REIFY_GIT_COMMIT "${_reify_git_short}")
  endif()
  if(("${REIFY_GIT_COMMIT_FULL}" STREQUAL "" OR "${REIFY_GIT_COMMIT_FULL}" STREQUAL "unknown")
     AND _reify_git_full_rc EQUAL 0 AND NOT "${_reify_git_full}" STREQUAL "")
    set(REIFY_GIT_COMMIT_FULL "${_reify_git_full}")
  endif()
endif()
if("${REIFY_GIT_COMMIT}" STREQUAL "")
  set(REIFY_GIT_COMMIT "unknown")
endif()
if("${REIFY_GIT_COMMIT_FULL}" STREQUAL "")
  set(REIFY_GIT_COMMIT_FULL "unknown")
endif()
message(STATUS "[reify] Embedded Git commit: ${REIFY_GIT_COMMIT} (${REIFY_GIT_COMMIT_FULL})")

# Astra R0-QA P1-3 guard: placed before any add_subdirectory() so cmake --install aborts with 0 files installed
# on sanitizer-instrumented trees (Clang 18 ASan/UBSan embeds raw host paths in .rodata and requires sanitizer runtimes).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _reify_bt_upper)
  set(_reify_all_flags "${CMAKE_C_FLAGS} ${CMAKE_CXX_FLAGS} ${CMAKE_C_FLAGS_${_reify_bt_upper}} ${CMAKE_CXX_FLAGS_${_reify_bt_upper}}")
  if(_reify_all_flags MATCHES "-fsanitize=" AND NOT REIFY_ALLOW_SANITIZED_SDK_INSTALL)
    install(CODE "message(FATAL_ERROR \"[reify-sdk] Refusing to install sanitizer-instrumented build as a distributable SDK (P1-3 guard: Clang ASan/UBSan embeds raw host paths in .rodata and requires sanitizer runtime). Build a clean Release/RelWithDebInfo tree for SDK distribution, or pass -DREIFY_ALLOW_SANITIZED_SDK_INSTALL=ON.\")")
  endif()
endif()

# Scrub personal/source/build/cache absolute paths from __FILE__ and debug metadata in all static archives
if(NOT MSVC)
  macro(_ae_add_prefix_map_pair _from _to)
    add_compile_options(
      "-ffile-prefix-map=${_from}=${_to}"
      "-fmacro-prefix-map=${_from}=${_to}"
      "-fdebug-prefix-map=${_from}=${_to}"
    )
  endmacro()
  macro(_ae_add_fc_canonical_maps _base)
    _ae_add_prefix_map_pair("${_base}/ae_xatlas_src-src"   "reify_deps/xatlas")
    _ae_add_prefix_map_pair("${_base}/recastnavigation-src" "reify_deps/recastnavigation")
    _ae_add_prefix_map_pair("${_base}/ae_meshopt_src-src"  "reify_deps/meshoptimizer")
    _ae_add_prefix_map_pair("${_base}/ae_fastgltf_src-src" "reify_deps/fastgltf")
    _ae_add_prefix_map_pair("${_base}/joltphysics-src"     "reify_deps/JoltPhysics-5.7.0")
    _ae_add_prefix_map_pair("${_base}/ae_sdl3_src-src"     "reify_deps/SDL3-3.4.22")
    _ae_add_prefix_map_pair("${_base}/sdl3-src"            "reify_deps/SDL3-3.4.22")
  endmacro()

  macro(_ae_resolve_real_path _in_path _out_var)
    if(EXISTS "${_in_path}")
      file(REAL_PATH "${_in_path}" ${_out_var})
    else()
      get_filename_component(_ae_rp_cur "${_in_path}" ABSOLUTE)
      set(_ae_rp_suffix "")
      while(NOT EXISTS "${_ae_rp_cur}")
        get_filename_component(_ae_rp_parent "${_ae_rp_cur}" DIRECTORY)
        if("${_ae_rp_parent}" STREQUAL "${_ae_rp_cur}")
          break()
        endif()
        get_filename_component(_ae_rp_name "${_ae_rp_cur}" NAME)
        if("${_ae_rp_suffix}" STREQUAL "")
          set(_ae_rp_suffix "${_ae_rp_name}")
        else()
          set(_ae_rp_suffix "${_ae_rp_name}/${_ae_rp_suffix}")
        endif()
        set(_ae_rp_cur "${_ae_rp_parent}")
      endwhile()
      if(EXISTS "${_ae_rp_cur}")
        file(REAL_PATH "${_ae_rp_cur}" _ae_rp_base)
        if("${_ae_rp_suffix}" STREQUAL "")
          set(${_out_var} "${_ae_rp_base}")
        else()
          set(${_out_var} "${_ae_rp_base}/${_ae_rp_suffix}")
        endif()
      else()
        set(${_out_var} "${_in_path}")
      endif()
    endif()
  endmacro()

  _ae_resolve_real_path("${CMAKE_SOURCE_DIR}" _ae_src_real)
  _ae_resolve_real_path("${CMAKE_BINARY_DIR}" _ae_bld_real)
  # Both Clang and GCC evaluate -ffile-prefix-map / -fdebug-prefix-map last-match:
  # generic parent prefixes (HOME, source/build roots) MUST precede specific FetchContent child prefixes!
  if(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
    get_filename_component(_ae_home_abs "$ENV{HOME}" ABSOLUTE)
    _ae_resolve_real_path("${_ae_home_abs}" _ae_home_real)
    _ae_add_prefix_map_pair("${_ae_home_abs}"  "reify_home")
    _ae_add_prefix_map_pair("${_ae_home_real}" "reify_home")
  endif()
  _ae_add_prefix_map_pair("${CMAKE_SOURCE_DIR}" "reify_src")
  _ae_add_prefix_map_pair("${_ae_src_real}"     "reify_src")
  _ae_add_prefix_map_pair("${CMAKE_BINARY_DIR}" "reify_bld")
  _ae_add_prefix_map_pair("${_ae_bld_real}"     "reify_bld")
  _ae_add_fc_canonical_maps("${CMAKE_BINARY_DIR}/_deps")
  _ae_add_fc_canonical_maps("${_ae_bld_real}/_deps")
  foreach(_tp_var REIFY_THIRD_PARTY_CACHE AE_DEPS_CACHE AE_THIRD_PARTY_DIR FETCHCONTENT_BASE_DIR)
    if(DEFINED ${_tp_var} AND NOT "${${_tp_var}}" STREQUAL "")
      get_filename_component(_tp_abs "${${_tp_var}}" ABSOLUTE)
      _ae_resolve_real_path("${_tp_abs}" _tp_real)
      _ae_add_prefix_map_pair("${_tp_abs}"  "reify_deps")
      _ae_add_prefix_map_pair("${_tp_real}" "reify_deps")
      _ae_add_fc_canonical_maps("${_tp_abs}")
      _ae_add_fc_canonical_maps("${_tp_real}")
    endif()
    if(DEFINED ENV{${_tp_var}} AND NOT "$ENV{${_tp_var}}" STREQUAL "")
      get_filename_component(_tp_abs "$ENV{${_tp_var}}" ABSOLUTE)
      _ae_resolve_real_path("${_tp_abs}" _tp_real)
      _ae_add_prefix_map_pair("${_tp_abs}"  "reify_deps")
      _ae_add_prefix_map_pair("${_tp_real}" "reify_deps")
      _ae_add_fc_canonical_maps("${_tp_abs}")
      _ae_add_fc_canonical_maps("${_tp_real}")
    endif()
  endforeach()
endif()

if(AE_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  enable_testing()
endif()

if(AE_BUILD_RT_GFX_ONLY)
  add_subdirectory(engine/rt_gfx)
  return()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ae_factory.cmake")

# Unified selective build path
foreach(_gdir IN LISTS AE_GAME_DIRS)
  if(EXISTS "${_gdir}/CMakeLists.txt")
    get_filename_component(_gname "${_gdir}" NAME)
    add_subdirectory("${_gdir}" "${CMAKE_BINARY_DIR}/_ae_games/${_gname}")
  else()
    message(FATAL_ERROR "[agent_engine] AE_GAME_DIRS entry has no CMakeLists.txt: '${_gdir}'")
  endif()
endforeach()

set(_requested_mods ${AE_ENABLED_MODULES} ${AE_MODULES})
list(REMOVE_DUPLICATES _requested_mods)
foreach(_mod IN LISTS _requested_mods)
  ae_require_module("${_mod}")
endforeach()

if(AE_ENABLE_RT_GFX)
  ae_require_module(rt_gfx)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/modules/vfx/CMakeLists.txt" AND TARGET ae_gfx AND NOT TARGET ae_vfx)
  ae_require_module(vfx)
endif()

# Default minimal build when neither games nor explicit modules are supplied: core + sim only (zero bloat)
get_property(_active_mods GLOBAL PROPERTY AE_ACTIVE_MODULES)
if(NOT _active_mods)
  ae_require_module(core)
  ae_require_module(sim)
  get_property(_active_mods GLOBAL PROPERTY AE_ACTIVE_MODULES)
endif()
list(REMOVE_DUPLICATES _active_mods)
message(STATUS "[agent_engine] Active unified modules: ${_active_mods}")

# Wire real-time playable runtime (`reify play`) into CLI when platform/session/audio_device/ui are active
if(TARGET reify AND TARGET reify_cli_obj
   AND TARGET ae_platform AND TARGET ae_session AND TARGET ae_audio_device AND TARGET ae_ui)
  target_compile_definitions(reify_cli_obj PRIVATE AE_CLI_HAS_RUNTIME=1)
  target_include_directories(reify_cli_obj PRIVATE
    "${AE_MODULES_ROOT}/platform/include"
    "${AE_MODULES_ROOT}/session/include"
    "${AE_MODULES_ROOT}/audio/include"
    "${AE_MODULES_ROOT}/ui/include"
  )
  target_link_libraries(reify PRIVATE ae_platform ae_session ae_audio_device ae_ui)
  if(TARGET ae)
    target_link_libraries(ae PRIVATE ae_platform ae_session ae_audio_device ae_ui)
  endif()
endif()

# Wire real-render 6-channel GPU inspect + causal reverse query (`reify inspect --game`) when ae_gfx is active.
# NOTE: Include directories are passed directly without inheriting build-tree AE_SHADER_SPV_DIR into bin/reify
# so the installed CLI remains 100% relocatable with 0 embedded host paths.
if(TARGET reify AND TARGET reify_cli_obj AND TARGET ae_gfx AND NOT APPLE)
  target_compile_definitions(reify_cli_obj PRIVATE AE_CLI_HAS_GFX_INSPECT=1)
  target_include_directories(reify_cli_obj PRIVATE
    "${AE_MODULES_ROOT}/gfx/include"
    ${Vulkan_INCLUDE_DIRS}
  )
  target_link_libraries(reify PRIVATE ae_gfx)
  if(TARGET ae)
    target_link_libraries(ae PRIVATE ae_gfx)
  endif()
  if(TARGET ae_geo)
    target_compile_definitions(reify_cli_obj PRIVATE AE_CLI_HAS_GEO=1)
    target_include_directories(reify_cli_obj PRIVATE
      "${AE_MODULES_ROOT}/geo/include"
    )
    target_link_libraries(reify PRIVATE ae_geo)
    if(TARGET ae)
      target_link_libraries(ae PRIVATE ae_geo)
    endif()
  endif()
  if(TARGET ae_anim)
    target_compile_definitions(reify_cli_obj PRIVATE AE_CLI_HAS_ANIM=1)
    target_include_directories(reify_cli_obj PRIVATE
      "${AE_MODULES_ROOT}/anim/include"
    )
    target_link_libraries(reify PRIVATE ae_anim)
    if(TARGET ae)
      target_link_libraries(ae PRIVATE ae_anim)
    endif()
  endif()
endif()

# Wire deterministic silicon JIT compiler & Reify-Wavefront (`reify multiverse`) into CLI when ae_jit is active
if(TARGET reify AND TARGET reify_cli_obj AND TARGET ae_jit)
  target_compile_definitions(reify_cli_obj PRIVATE AE_CLI_HAS_JIT=1)
  target_include_directories(reify_cli_obj PRIVATE
    "${AE_MODULES_ROOT}/jit/include"
  )
  target_link_libraries(reify PRIVATE ae_jit)
  if(TARGET ae)
    target_link_libraries(ae PRIVATE ae_jit)
  endif()
endif()

# Stage officially bundled OFL-1.1 Hangul font into build tree for relative `../share/reify/fonts/` lookup
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/assets/fonts/NanumGothic.ttf")
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/assets/fonts/NanumGothic.ttf"
    "${CMAKE_BINARY_DIR}/share/reify/fonts/NanumGothic.ttf"
    COPYONLY
  )
endif()

if(AE_BUILD_TESTS)
  # Strictly gated on instantiated targets — NEVER pulls in unrequested modules!
  if(TARGET ae_core)
    add_executable(test_abi_v2 "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_abi_v2.cpp")
    ae_apply_det_flags(test_abi_v2)
    target_link_libraries(test_abi_v2 PRIVATE ae_core ${CMAKE_DL_LIBS})

    add_executable(test_abi_v2_c23 "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_abi_v2_c23.c")
    if(NOT MSVC)
      target_compile_options(test_abi_v2_c23 PRIVATE -std=c2x -Wall -Wextra -Werror -Wpadded)
    endif()
    target_include_directories(test_abi_v2_c23 PRIVATE "${AE_MODULES_ROOT}/core/include")

    add_executable(test_abi_v2_cpp23_layout "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_abi_v2_cpp23_layout.cpp")
    target_compile_features(test_abi_v2_cpp23_layout PRIVATE cxx_std_23)
    if(NOT MSVC)
      target_compile_options(test_abi_v2_cpp23_layout PRIVATE -Wall -Wextra -Werror -Wpadded)
    endif()
    target_include_directories(test_abi_v2_cpp23_layout PRIVATE "${AE_MODULES_ROOT}/core/include")

    # Public tests/toy/toy.cpp built as a shared rules plugin for ABI v2 adapter verification
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/toy/toy.cpp")
      add_library(toy_rules SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/toy/toy.cpp")
      target_include_directories(toy_rules PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine")
      set_target_properties(toy_rules PROPERTIES
        OUTPUT_NAME "toy"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME test_abi_v2 COMMAND test_abi_v2 --toy-so "$<TARGET_FILE:toy_rules>")
    else()
      add_test(NAME test_abi_v2 COMMAND test_abi_v2)
    endif()
    add_test(NAME test_abi_v2_c23 COMMAND test_abi_v2_c23)
    add_test(NAME test_abi_v2_cpp23_layout COMMAND test_abi_v2_cpp23_layout)
  endif()

  if(TARGET ae_sim)
    add_executable(test_core_det "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_core_det.cpp")
    ae_apply_det_flags(test_core_det)
    target_link_libraries(test_core_det PRIVATE ae_sim ae_core ${CMAKE_DL_LIBS})
    add_test(NAME test_core_det COMMAND test_core_det)

    add_executable(test_sim_parallel "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim/test_sim_parallel.cpp")
    ae_apply_det_flags(test_sim_parallel)
    target_link_libraries(test_sim_parallel PRIVATE ae_sim)
    add_test(NAME test_sim_parallel COMMAND test_sim_parallel)
  endif()

  if(TARGET ae_physics)
    add_executable(test_physics_jolt_recast "${CMAKE_CURRENT_SOURCE_DIR}/tests/physics/test_physics_jolt_recast.cpp")
    ae_apply_det_flags(test_physics_jolt_recast)
    target_link_libraries(test_physics_jolt_recast PRIVATE ae_physics ae_sim)
    add_test(NAME test_physics_jolt_recast COMMAND test_physics_jolt_recast)
  endif()

  if(TARGET ae_gfx AND NOT APPLE)
    add_executable(test_gfx_cpu "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/test_gfx_cpu.cpp")
    ae_apply_det_flags(test_gfx_cpu)
    target_link_libraries(test_gfx_cpu PRIVATE ae_e2_core)
    add_test(NAME test_gfx_cpu COMMAND test_gfx_cpu)

    add_executable(ae_gfx_bench "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/bench/main.cpp")
    target_link_libraries(ae_gfx_bench PRIVATE ae_e2_core)
    target_compile_options(ae_gfx_bench PRIVATE -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
  endif()

  if(TARGET ae_geo AND TARGET ae_anim)
    add_executable(ae_e3_compiler "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/main_e3.cpp")
    target_link_libraries(ae_e3_compiler PRIVATE ae_geo_anim)
    target_compile_options(ae_e3_compiler PRIVATE -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)

    add_executable(ae_e3_tests "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/test_e3.cpp")
    target_link_libraries(ae_e3_tests PRIVATE ae_geo_anim)
    target_compile_options(ae_e3_tests PRIVATE -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
    add_test(NAME ae_e3_tests COMMAND ae_e3_tests)
  endif()

  if(TARGET ae_gfx AND TARGET ae_geo AND TARGET ae_anim)
    add_executable(ae_w2_suite
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/bench/w2_suite_main.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/bench/w2_p1_05_06_geo_poses.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/bench/w2_p0_07_skinning.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/gfx_geo/bench/w2_p0_06_p1_03_04_gfx.cpp"
    )
    target_link_libraries(ae_w2_suite PRIVATE ae_e2_core ae_geo_anim)
    target_compile_options(ae_w2_suite PRIVATE -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
  endif()

  if(TARGET ae_scene)
    add_executable(test_scene_abi_c23 "${CMAKE_CURRENT_SOURCE_DIR}/tests/scene/test_scene_abi_c23.c")
    if(NOT MSVC)
      target_compile_options(test_scene_abi_c23 PRIVATE -std=c2x -Wall -Wextra -Werror -Wpadded)
    endif()
    target_include_directories(test_scene_abi_c23 PRIVATE "${AE_MODULES_ROOT}/scene/include")
    add_test(NAME test_scene_abi_c23 COMMAND test_scene_abi_c23)

    add_executable(test_scene_abi_cpp23 "${CMAKE_CURRENT_SOURCE_DIR}/tests/scene/test_scene_abi_cpp23.cpp")
    target_compile_features(test_scene_abi_cpp23 PRIVATE cxx_std_23)
    if(NOT MSVC)
      target_compile_options(test_scene_abi_cpp23 PRIVATE -Wall -Wextra -Werror -Wpadded)
    endif()
    target_include_directories(test_scene_abi_cpp23 PRIVATE
      "${AE_MODULES_ROOT}/scene/include"
      "${AE_MODULES_ROOT}/anim/include"
      "${AE_MODULES_ROOT}/geo/include"
      "${AE_MODULES_ROOT}/core/include"
    )
    add_test(NAME test_scene_abi_cpp23 COMMAND test_scene_abi_cpp23)

    if(TARGET ae_verify)
      add_executable(ae_scene_ground_demo "${CMAKE_CURRENT_SOURCE_DIR}/tests/scene/ae_scene_ground_demo.cpp")
      ae_apply_det_flags(ae_scene_ground_demo)
      target_compile_options(ae_scene_ground_demo PRIVATE -Werror)
      target_link_libraries(ae_scene_ground_demo PRIVATE ae_scene ae_verify)
    endif()
  endif()

  if(TARGET ae_audio AND TARGET ae_world)
    find_package(Threads REQUIRED)
    add_executable(w2_tests "${CMAKE_CURRENT_SOURCE_DIR}/tests/audio_world/test_e4_all.cpp")
    target_link_libraries(w2_tests PRIVATE ae_audio ae_world Threads::Threads)
    target_compile_options(w2_tests PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter)
    add_test(NAME w2_tests COMMAND w2_tests)
    # P2-2: ColdPread <1.0ms hitch budget requires disk I/O isolation from parallel CTest jobs
    set_tests_properties(w2_tests PROPERTIES RUN_SERIAL TRUE)

    add_executable(w2_bench "${CMAKE_CURRENT_SOURCE_DIR}/tests/audio_world/main_e4_bench.cpp")
    target_link_libraries(w2_bench PRIVATE ae_audio ae_world Threads::Threads)
    target_compile_options(w2_bench PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter)
  endif()

  if(TARGET ae_verify)
    add_executable(test_abi_c23 "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/abi_c23_test.c")
    target_include_directories(test_abi_c23 PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(test_abi_c23 PRIVATE -std=c2x -Wall -Wextra -Werror -Wpadded -O2)
    add_test(NAME test_abi_c23 COMMAND test_abi_c23)

    add_library(game_action_duel SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/action_duel.cpp")
    target_include_directories(game_action_duel PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(game_action_duel PRIVATE -Wall -Wextra -Werror -O2 -fPIC)

    add_library(game_tactical_board SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/tactical_board.cpp")
    target_include_directories(game_tactical_board PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(game_tactical_board PRIVATE -Wall -Wextra -Werror -O2 -fPIC)

    add_library(game_action_duel_v2 SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/action_duel_v2.cpp")
    target_include_directories(game_action_duel_v2 PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(game_action_duel_v2 PRIVATE -Wall -Wextra -Werror -O2 -fPIC)

    add_library(game_bad_abi SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/bad_abi_plugin.c")
    target_include_directories(game_bad_abi PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(game_bad_abi PRIVATE -Wall -Wextra -Werror -O2 -fPIC)

    add_library(game_crash SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/crash_plugin.cpp")
    target_include_directories(game_crash PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(game_crash PRIVATE -Wall -Wextra -Werror -O2 -fPIC)

    add_library(game_hang SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/hang_plugin.cpp")
    target_include_directories(game_hang PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(game_hang PRIVATE -Wall -Wextra -Werror -O2 -fPIC)

    add_library(game_bad_restore SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/bad_restore_plugin.cpp")
    target_include_directories(game_bad_restore PRIVATE "${AE_MODULES_ROOT}/verify/include" "${AE_MODULES_ROOT}/core/include")
    target_compile_options(game_bad_restore PRIVATE -Wall -Wextra -Werror -O2 -fPIC)

    add_executable(e5_suite "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/e5_suite.cpp")
    target_link_libraries(e5_suite PRIVATE ae_verify)
    target_compile_options(e5_suite PRIVATE -Wall -Wextra -Werror -O2)
    add_dependencies(e5_suite
      reify ae ae_plugin_worker test_abi_c23
      game_action_duel game_tactical_board game_action_duel_v2
      game_bad_abi game_crash game_hang game_bad_restore
    )
    if(TARGET toy_rules)
      add_dependencies(e5_suite toy_rules)
    endif()

    # Wave R5 Hardening Integration Regression Suite (12 blind external customer defects locked in CTest)
    add_library(game_r5_honest SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/r5_hardening_plugin.cpp")
    target_link_libraries(game_r5_honest PRIVATE ae_core)
    target_compile_options(game_r5_honest PRIVATE -Wall -Wextra -Werror -O2 -fPIC)
    set_target_properties(game_r5_honest PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

    add_library(game_r5_mutant_tickloss SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/r5_hardening_plugin.cpp")
    target_link_libraries(game_r5_mutant_tickloss PRIVATE ae_core)
    target_compile_definitions(game_r5_mutant_tickloss PRIVATE R5_MUTANT_TICK_LOSS=1)
    target_compile_options(game_r5_mutant_tickloss PRIVATE -Wall -Wextra -Werror -O2 -fPIC)
    set_target_properties(game_r5_mutant_tickloss PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

    add_library(game_r5_strict_dp SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/r5_hardening_plugin.cpp")
    target_link_libraries(game_r5_strict_dp PRIVATE ae_core)
    target_compile_definitions(game_r5_strict_dp PRIVATE R5_STRICT_DATAPACK=1)
    target_compile_options(game_r5_strict_dp PRIVATE -Wall -Wextra -Werror -O2 -fPIC)
    set_target_properties(game_r5_strict_dp PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

    add_library(game_r5_ddmin_bug SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/r5_hardening_plugin.cpp")
    target_link_libraries(game_r5_ddmin_bug PRIVATE ae_core)
    target_compile_definitions(game_r5_ddmin_bug PRIVATE R5_BUG_INVARIANT=1)
    target_compile_options(game_r5_ddmin_bug PRIVATE -Wall -Wextra -Werror -O2 -fPIC)
    set_target_properties(game_r5_ddmin_bug PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

    add_executable(ae_r5_hardening_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/ae_r5_hardening_test.cpp")
    target_link_libraries(ae_r5_hardening_test PRIVATE ae_verify)
    target_compile_options(ae_r5_hardening_test PRIVATE -Wall -Wextra -Werror -O2)
    if(TARGET ae_gfx AND NOT APPLE)
      target_link_libraries(ae_r5_hardening_test PRIVATE ae_gfx)
      target_compile_definitions(ae_r5_hardening_test PRIVATE AE_R5_TEST_HAS_GFX=1)
    endif()
    if(TARGET ae_session)
      target_link_libraries(ae_r5_hardening_test PRIVATE ae_session)
      target_compile_definitions(ae_r5_hardening_test PRIVATE AE_R5_TEST_HAS_SESSION=1)
    endif()
    if(TARGET ae_platform AND TARGET ae_session AND TARGET ae_audio_device AND TARGET ae_ui)
      target_compile_definitions(ae_r5_hardening_test PRIVATE AE_R5_TEST_HAS_RUNTIME=1)
    endif()
    add_dependencies(ae_r5_hardening_test
      reify ae_plugin_worker
      game_r5_honest game_r5_mutant_tickloss game_r5_strict_dp game_r5_ddmin_bug
    )
    set_target_properties(ae_r5_hardening_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME ae_r5_hardening_test
      COMMAND ae_r5_hardening_test
        "$<TARGET_FILE:reify>"
        "$<TARGET_FILE:ae_plugin_worker>"
        "$<TARGET_FILE:game_r5_honest>"
        "$<TARGET_FILE:game_r5_mutant_tickloss>"
        "$<TARGET_FILE:game_r5_strict_dp>"
        "$<TARGET_FILE:game_r5_ddmin_bug>"
    )

    # Wave 1 C02: `reify.scene_manifest/1` real asset binding, CliCommandRegistry & T1Renderer SubmissionLedger
    add_library(game_c02_manifest SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/game_c02_manifest.cpp")
    target_link_libraries(game_c02_manifest PRIVATE ae_core)
    target_compile_options(game_c02_manifest PRIVATE -Wall -Wextra -Werror -O2 -fPIC)
    set_target_properties(game_c02_manifest PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

    set(_c02_test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/ae_c02_scene_manifest_ledger_test.cpp")
    if(TARGET ae_gfx AND NOT APPLE)
      list(APPEND _c02_test_srcs "${AE_MODULES_ROOT}/verify/src/cli/scene_manifest_gfx.cpp")
    endif()
    add_executable(ae_c02_scene_manifest_ledger_test ${_c02_test_srcs})
    target_link_libraries(ae_c02_scene_manifest_ledger_test PRIVATE ae_verify)
    target_compile_options(ae_c02_scene_manifest_ledger_test PRIVATE -Wall -Wextra -Werror -O2)
    if(TARGET ae_gfx AND NOT APPLE)
      target_link_libraries(ae_c02_scene_manifest_ledger_test PRIVATE ae_gfx)
      target_compile_definitions(ae_c02_scene_manifest_ledger_test PRIVATE AE_C02_TEST_HAS_GFX=1)
    endif()
    if(TARGET ae_geo)
      target_link_libraries(ae_c02_scene_manifest_ledger_test PRIVATE ae_geo)
      target_compile_definitions(ae_c02_scene_manifest_ledger_test PRIVATE AE_C02_TEST_HAS_GEO=1)
    endif()
    if(TARGET ae_ui)
      target_link_libraries(ae_c02_scene_manifest_ledger_test PRIVATE ae_ui)
      target_compile_definitions(ae_c02_scene_manifest_ledger_test PRIVATE AE_C02_TEST_HAS_UI=1)
    endif()
    add_dependencies(ae_c02_scene_manifest_ledger_test reify game_c02_manifest)
    set_target_properties(ae_c02_scene_manifest_ledger_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME ae_c02_scene_manifest_ledger_test
      COMMAND ae_c02_scene_manifest_ledger_test
        "$<TARGET_FILE:reify>"
        "$<TARGET_FILE:game_c02_manifest>"
    )

    if(TARGET ae_gfx AND TARGET ae_ui AND NOT APPLE)
      set(_sdk_doc_6_5_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated_sdk_doc_6_5_compile_test.cpp")
      add_custom_command(
        OUTPUT "${_sdk_doc_6_5_cpp}"
        COMMAND "${CMAKE_COMMAND}"
          "-DINPUT_DOC=${CMAKE_CURRENT_SOURCE_DIR}/docs/REIFY_SDK.md"
          "-DOUTPUT_CPP=${_sdk_doc_6_5_cpp}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/extract_sdk_doc_snippet.cmake"
        DEPENDS
          "${CMAKE_CURRENT_SOURCE_DIR}/docs/REIFY_SDK.md"
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/extract_sdk_doc_snippet.cmake"
        COMMENT "Extracting docs/REIFY_SDK.md Section 6.5 C++ snippet for compile verification"
        VERBATIM
      )
      add_executable(ae_c02_sdk_doc_6_5_compile_test "${_sdk_doc_6_5_cpp}")
      target_link_libraries(ae_c02_sdk_doc_6_5_compile_test PRIVATE ae_gfx ae_ui ae_core)
      target_compile_options(ae_c02_sdk_doc_6_5_compile_test PRIVATE -Wall -Wextra -Werror -O2)
      set_target_properties(ae_c02_sdk_doc_6_5_compile_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
      add_test(NAME ae_c02_sdk_doc_6_5_compile_test COMMAND ae_c02_sdk_doc_6_5_compile_test)
    endif()
  endif()

  if(TARGET ae_jit)
    add_executable(ae_v02_jit_wavefront_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/jit/ae_v02_jit_wavefront_test.cpp")
    ae_apply_det_flags(ae_v02_jit_wavefront_test)
    if(NOT MSVC)
      target_compile_options(ae_v02_jit_wavefront_test PRIVATE -Werror -Wno-unused-parameter)
    endif()
    target_link_libraries(ae_v02_jit_wavefront_test PRIVATE ae_jit ae_core)
    set_target_properties(ae_v02_jit_wavefront_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    if(TARGET reify)
      target_compile_definitions(ae_v02_jit_wavefront_test PRIVATE AE_JIT_TEST_HAS_CLI=1)
      add_dependencies(ae_v02_jit_wavefront_test reify)
      add_test(NAME ae_v02_jit_wavefront_test
        COMMAND ae_v02_jit_wavefront_test "$<TARGET_FILE:reify>"
      )
    else()
      add_test(NAME ae_v02_jit_wavefront_test COMMAND ae_v02_jit_wavefront_test)
    endif()
  endif()

  if(TARGET ae_ui)
    add_executable(ae_ui_tests "${CMAKE_CURRENT_SOURCE_DIR}/tests/ui/test_ui_hangul.cpp")
    ae_apply_det_flags(ae_ui_tests)
    if(NOT MSVC)
      target_compile_options(ae_ui_tests PRIVATE -Werror)
    endif()
    target_link_libraries(ae_ui_tests PRIVATE ae_ui)
    add_test(NAME ae_ui_tests COMMAND ae_ui_tests --out "${CMAKE_BINARY_DIR}/ctest_ui_out")
  endif()

  if(TARGET ae_platform AND TARGET ae_session AND TARGET ae_audio_device AND TARGET ae_ui)
    add_library(game_r1a_runtime MODULE "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/game_r1a_runtime.cpp")
    ae_apply_det_flags(game_r1a_runtime)
    if(NOT MSVC)
      target_compile_options(game_r1a_runtime PRIVATE -Werror)
    endif()
    target_link_libraries(game_r1a_runtime PRIVATE ae_core)
    set_target_properties(game_r1a_runtime PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      PREFIX "lib"
    )

    add_executable(ae_r1a_realtime_replay_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/ae_r1a_realtime_replay_test.cpp")
    ae_apply_det_flags(ae_r1a_realtime_replay_test)
    if(NOT MSVC)
      target_compile_options(ae_r1a_realtime_replay_test PRIVATE -Werror)
    endif()
    target_link_libraries(ae_r1a_realtime_replay_test PRIVATE ae_platform ae_session ae_audio_device ae_ui)
    add_dependencies(ae_r1a_realtime_replay_test game_r1a_runtime)
    if(TARGET reify)
      add_dependencies(ae_r1a_realtime_replay_test reify)
      add_test(NAME ae_r1a_realtime_replay_test
        COMMAND ae_r1a_realtime_replay_test "$<TARGET_FILE:game_r1a_runtime>" "$<TARGET_FILE:reify>"
      )
    else()
      add_test(NAME ae_r1a_realtime_replay_test
        COMMAND ae_r1a_realtime_replay_test "$<TARGET_FILE:game_r1a_runtime>"
      )
    endif()

    add_executable(ae_r1a_audio_10min_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/ae_r1a_audio_10min_test.cpp")
    ae_apply_det_flags(ae_r1a_audio_10min_test)
    if(NOT MSVC)
      target_compile_options(ae_r1a_audio_10min_test PRIVATE -Werror)
    endif()
    target_link_libraries(ae_r1a_audio_10min_test PRIVATE ae_audio_device)
    add_test(NAME ae_r1a_audio_10min_test COMMAND ae_r1a_audio_10min_test)

    if(TARGET ae_verify AND TARGET reify AND TARGET ae_plugin_worker)
      add_library(game_c01_bad_clock MODULE "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/game_c01_bad_clock.cpp")
      ae_apply_det_flags(game_c01_bad_clock)
      if(NOT MSVC)
        target_compile_options(game_c01_bad_clock PRIVATE -Werror)
      endif()
      target_link_libraries(game_c01_bad_clock PRIVATE ae_core)
      set_target_properties(game_c01_bad_clock PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        PREFIX "lib"
      )

      add_executable(ae_c01_canonical_timeline_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/ae_c01_canonical_timeline_test.cpp")
      ae_apply_det_flags(ae_c01_canonical_timeline_test)
      if(NOT MSVC)
        target_compile_options(ae_c01_canonical_timeline_test PRIVATE -Werror)
      endif()
      target_link_libraries(ae_c01_canonical_timeline_test PRIVATE ae_verify ae_session)
      add_dependencies(ae_c01_canonical_timeline_test
        reify ae_plugin_worker game_r1a_runtime game_c01_bad_clock
      )
      set_target_properties(ae_c01_canonical_timeline_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c01_canonical_timeline_test
        COMMAND ae_c01_canonical_timeline_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:ae_plugin_worker>"
          "$<TARGET_FILE:game_r1a_runtime>"
          "$<TARGET_FILE:game_c01_bad_clock>"
      )

      add_library(game_c03_realtime MODULE "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/plugins/game_c03_realtime.cpp")
      ae_apply_det_flags(game_c03_realtime)
      if(NOT MSVC)
        target_compile_options(game_c03_realtime PRIVATE -Werror)
      endif()
      target_link_libraries(game_c03_realtime PRIVATE ae_core)
      set_target_properties(game_c03_realtime PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        PREFIX "lib"
      )

      add_executable(ae_c03_play_realtime_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/ae_c03_play_realtime_test.cpp")
      ae_apply_det_flags(ae_c03_play_realtime_test)
      if(NOT MSVC)
        target_compile_options(ae_c03_play_realtime_test PRIVATE -Werror)
      endif()
      target_link_libraries(ae_c03_play_realtime_test PRIVATE ae_verify ae_session)
      if(TARGET ae_gfx AND NOT APPLE)
        target_compile_definitions(ae_c03_play_realtime_test PRIVATE AE_C03_TEST_HAS_GFX=1)
      endif()
      add_dependencies(ae_c03_play_realtime_test reify game_c03_realtime)
      set_target_properties(ae_c03_play_realtime_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      add_test(NAME ae_c03_play_realtime_test
        COMMAND ae_c03_play_realtime_test
          "$<TARGET_FILE:reify>"
          "$<TARGET_FILE:game_c03_realtime>"
      )

      if(TARGET ae_world)
        add_executable(ae_c04_leak_seal_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify/ae_c04_leak_seal_test.cpp")
        ae_apply_det_flags(ae_c04_leak_seal_test)
        if(NOT MSVC)
          target_compile_options(ae_c04_leak_seal_test PRIVATE -Werror)
        endif()
        target_link_libraries(ae_c04_leak_seal_test PRIVATE ae_session ae_audio_device ae_world ae_core)
        add_dependencies(ae_c04_leak_seal_test game_r1a_runtime)
        set_target_properties(ae_c04_leak_seal_test PROPERTIES
          RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        )
        add_test(NAME ae_c04_leak_seal_test
          COMMAND ae_c04_leak_seal_test
            "$<TARGET_FILE:game_r1a_runtime>"
        )
      endif()
    endif()
  endif()
endif()

# =============================================================================
# Relocatable Precompiled SDK Packaging (`cmake --install <prefix>`)
# Installs prebuilt static archives (.a), public headers, shaders, CLI tools,
# and 100% relative-path ReifyTargets.cmake + ReifyConfig.cmake with ZERO
# source-tree dependency or engine recompilation required by external games.
# =============================================================================
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  function(_reify_sanitize_include_prop tgt prop)
    get_target_property(_dirs "${tgt}" ${prop})
    if(NOT _dirs)
      return()
    endif()
    set(_clean "")
    foreach(_d IN LISTS _dirs)
      if(_d MATCHES "^\\$<")
        list(APPEND _clean "${_d}")
      else()
        list(APPEND _clean "$<BUILD_INTERFACE:${_d}>")
      endif()
    endforeach()
    set_target_properties("${tgt}" PROPERTIES ${prop} "${_clean}")
  endfunction()

  function(_reify_collect_export_targets root_tgt out_var)
    set(_visited "${${out_var}}")
    if(NOT TARGET "${root_tgt}")
      return()
    endif()
    get_target_property(_aliased "${root_tgt}" ALIASED_TARGET)
    if(_aliased)
      set(root_tgt "${_aliased}")
    endif()
    get_target_property(_imported "${root_tgt}" IMPORTED)
    if(_imported)
      return()
    endif()
    if(root_tgt IN_LIST _visited)
      return()
    endif()
    list(APPEND _visited "${root_tgt}")
    set(${out_var} "${_visited}" PARENT_SCOPE)

    foreach(_prop INTERFACE_LINK_LIBRARIES LINK_LIBRARIES)
      get_target_property(_deps "${root_tgt}" ${_prop})
      if(_deps)
        foreach(_raw IN LISTS _deps)
          string(REGEX REPLACE "^\\$<[A-Z_]+:([^>]+)>$" "\\1" _cand "${_raw}")
          if(TARGET "${_cand}")
            _reify_collect_export_targets("${_cand}" _visited)
          endif()
        endforeach()
      endif()
    endforeach()
    set(${out_var} "${_visited}" PARENT_SCOPE)
  endfunction()

  set(_reify_mod_targets "")
  foreach(_mod IN LISTS _active_mods)
    get_property(_tgt GLOBAL PROPERTY "AE_MOD_TARGET_${_mod}")
    if(_tgt AND TARGET "${_tgt}")
      list(APPEND _reify_mod_targets "${_tgt}")
      _reify_sanitize_include_prop("${_tgt}" INTERFACE_INCLUDE_DIRECTORIES)
      _reify_sanitize_include_prop("${_tgt}" INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
      get_target_property(_cur_inc "${_tgt}" INTERFACE_INCLUDE_DIRECTORIES)
      if(NOT _cur_inc MATCHES "INSTALL_INTERFACE:")
        set_property(TARGET "${_tgt}" APPEND PROPERTY
          INTERFACE_INCLUDE_DIRECTORIES "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        )
      endif()
      if(_tgt STREQUAL "ae_geo")
        set_property(TARGET "${_tgt}" APPEND PROPERTY
          INTERFACE_INCLUDE_DIRECTORIES "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/reify_third_party/stb>"
        )
      endif()
      get_property(_srcdir GLOBAL PROPERTY "AE_MOD_SRCDIR_${_mod}")
      if(_srcdir AND EXISTS "${_srcdir}/include")
        install(DIRECTORY "${_srcdir}/include/"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        )
      endif()
    endif()
  endforeach()

  # Also export optional ae_audio_device when built alongside ae_audio
  if(TARGET ae_audio_device AND NOT "ae_audio_device" IN_LIST _reify_mod_targets)
    list(APPEND _reify_mod_targets ae_audio_device)
    _reify_sanitize_include_prop(ae_audio_device INTERFACE_INCLUDE_DIRECTORIES)
    _reify_sanitize_include_prop(ae_audio_device INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
    get_target_property(_ad_inc ae_audio_device INTERFACE_INCLUDE_DIRECTORIES)
    if(NOT _ad_inc MATCHES "INSTALL_INTERFACE:")
      set_property(TARGET ae_audio_device APPEND PROPERTY
        INTERFACE_INCLUDE_DIRECTORIES "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
      )
    endif()
  endif()

  # Recursively collect all transitive non-imported build targets (e.g., ae_meshopt, ae_xatlas, fastgltf, Jolt, Recast*)
  set(_reify_all_export_targets "")
  foreach(_mt IN LISTS _reify_mod_targets)
    _reify_collect_export_targets("${_mt}" _reify_all_export_targets)
  endforeach()

  set(_reify_tp_targets "")
  foreach(_et IN LISTS _reify_all_export_targets)
    if(NOT _et IN_LIST _reify_mod_targets)
      _reify_sanitize_include_prop("${_et}" INTERFACE_INCLUDE_DIRECTORIES)
      _reify_sanitize_include_prop("${_et}" INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
      if(_et STREQUAL "fastgltf")
        set_property(TARGET fastgltf APPEND PROPERTY
          INTERFACE_INCLUDE_DIRECTORIES "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        )
      endif()
      list(APPEND _reify_tp_targets "${_et}")
    endif()
  endforeach()

  if(_reify_mod_targets)
    install(TARGETS ${_reify_mod_targets}
      EXPORT ReifyTargets
      ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
      LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
  endif()
  if(_reify_tp_targets)
    install(TARGETS ${_reify_tp_targets}
      EXPORT ReifyTargets
      ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}/reify_third_party"
      LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/reify_third_party"
    )
  endif()

  # Install public third-party headers required by active modules
  get_property(_meshopt_hdr GLOBAL PROPERTY REIFY_MESHOPT_HEADER)
  if(_meshopt_hdr AND EXISTS "${_meshopt_hdr}")
    install(FILES "${_meshopt_hdr}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/reify_third_party/meshopt")
  endif()
  get_property(_xatlas_hdr GLOBAL PROPERTY REIFY_XATLAS_HEADER)
  if(_xatlas_hdr AND EXISTS "${_xatlas_hdr}")
    install(FILES "${_xatlas_hdr}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/reify_third_party/xatlas")
  endif()
  get_property(_stb_hdr GLOBAL PROPERTY REIFY_STB_HEADER)
  if(_stb_hdr AND EXISTS "${_stb_hdr}")
    install(FILES "${_stb_hdr}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/reify_third_party/stb")
  endif()
  get_property(_fg_inc GLOBAL PROPERTY REIFY_FASTGLTF_INCLUDE_DIR)
  if(_fg_inc AND EXISTS "${_fg_inc}/fastgltf")
    install(DIRECTORY "${_fg_inc}/fastgltf" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  endif()

  # Install GLSL sources & precompiled SPIR-V shaders
  get_property(_gfx_sh_src GLOBAL PROPERTY REIFY_GFX_SHADER_SRC_DIR)
  get_property(_gfx_sh_spv GLOBAL PROPERTY REIFY_GFX_SHADER_SPV_DIR)
  if(_gfx_sh_src AND EXISTS "${_gfx_sh_src}")
    install(DIRECTORY "${_gfx_sh_src}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/reify/shaders/gfx/src")
  endif()
  if(_gfx_sh_spv)
    install(DIRECTORY "${_gfx_sh_spv}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/reify/shaders/gfx/spv"
      FILES_MATCHING PATTERN "*.spv"
    )
  endif()
  get_property(_rt_sh_spv GLOBAL PROPERTY REIFY_RT_GFX_SPIRV_DIR)
  if(_rt_sh_spv)
    install(DIRECTORY "${_rt_sh_spv}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/reify/shaders/rt_gfx/spv"
      FILES_MATCHING PATTERN "*.spv"
    )
  endif()
  get_property(_vfx_sh_spv GLOBAL PROPERTY REIFY_VFX_SHADER_SPV_DIR)
  if(_vfx_sh_spv)
    install(DIRECTORY "${_vfx_sh_spv}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/reify/shaders/vfx/spv"
      FILES_MATCHING PATTERN "*.spv"
    )
  endif()

  # Record exact installed module list & per-component external system dependency flags
  set(REIFY_INSTALLED_MODULES "${_active_mods}")
  if(TARGET ae_audio_device AND NOT "audio_device" IN_LIST REIFY_INSTALLED_MODULES)
    list(APPEND REIFY_INSTALLED_MODULES audio_device)
  endif()
  if(APPLE)
    set(REIFY_GFX_NEEDS_VULKAN OFF)
  else()
    set(REIFY_GFX_NEEDS_VULKAN ON)
  endif()
  if((TARGET ae_gfx AND NOT APPLE) OR TARGET ae_rt_gfx)
    set(REIFY_HAS_VULKAN_DEP ON)
  else()
    set(REIFY_HAS_VULKAN_DEP OFF)
  endif()
  if(TARGET ae_gfx OR TARGET ae_verify)
    set(REIFY_HAS_PNG_DEP ON)
  else()
    set(REIFY_HAS_PNG_DEP OFF)
  endif()
  if(TARGET ae_gfx)
    set(REIFY_HAS_OPENSSL_DEP ON)
  else()
    set(REIFY_HAS_OPENSSL_DEP OFF)
  endif()
  if(TARGET ae_vfx AND TARGET ae_gfx AND NOT APPLE)
    set(REIFY_VFX_HAS_GFX ON)
  else()
    set(REIFY_VFX_HAS_GFX OFF)
  endif()

  install(EXPORT ReifyTargets
    FILE ReifyTargets.cmake
    NAMESPACE Reify::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Reify"
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ReifyConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/ReifyConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Reify"
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ReifyConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
  )
  install(
    FILES
      "${CMAKE_CURRENT_BINARY_DIR}/ReifyConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/ReifyConfigVersion.cmake"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ae_factory.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Reify"
  )

  # Install officially bundled OFL-1.1 Hangul font (`<SDK_PREFIX>/share/reify/fonts/NanumGothic.ttf`)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/assets/fonts/NanumGothic.ttf")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/engine/assets/fonts/NanumGothic.ttf"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/reify/fonts"
    )
  endif()

  # Install self-contained macOS interactive Metal SDK example (`<SDK_PREFIX>/share/reify/examples/macos_metal_minimal`)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/macos_metal_minimal")
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples/macos_metal_minimal"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/reify/examples"
    )
  endif()

  # Generate platform-specific SUPPORTED_MODULES.json & SUPPORTED_MODULES.md (0 host paths)
  set(_all_known_mods core sim physics gfx geo anim scene audio world verify ui platform session audio_device rt_gfx vfx jit)
  set(_sm_entries_json "")
  set(_sm_md_rows "")
  set(_sm_idx 0)
  foreach(_km IN LISTS _all_known_mods)
    if(_km IN_LIST REIFY_INSTALLED_MODULES)
      set(_km_inst "true")
      set(_km_inst_md "yes")
    else()
      set(_km_inst "false")
      set(_km_inst_md "no")
    endif()
    if(_km STREQUAL "audio_device" OR _km STREQUAL "rt_gfx" OR _km STREQUAL "vfx" OR _km STREQUAL "jit")
      set(_km_tier "optional")
    else()
      set(_km_tier "canonical")
    endif()
    set(_km_sdeps "[\"Threads\"]")
    set(_km_sdeps_md "Threads")
    if(_km STREQUAL "gfx")
      if(APPLE)
        set(_km_sdeps "[\"Threads\", \"PNG\", \"OpenSSL\", \"Metal\"]")
        set(_km_sdeps_md "Threads, PNG, OpenSSL, Metal")
      else()
        set(_km_sdeps "[\"Threads\", \"Vulkan\", \"PNG\", \"OpenSSL\"]")
        set(_km_sdeps_md "Threads, Vulkan, PNG, OpenSSL")
      endif()
    elseif(_km STREQUAL "vfx")
      if(REIFY_VFX_HAS_GFX)
        set(_km_sdeps "[\"Threads\", \"Vulkan\", \"PNG\", \"OpenSSL\"]")
        set(_km_sdeps_md "Threads, Vulkan, PNG, OpenSSL")
      endif()
    elseif(_km STREQUAL "rt_gfx")
      set(_km_sdeps "[\"Threads\", \"Vulkan\"]")
      set(_km_sdeps_md "Threads, Vulkan")
    elseif(_km STREQUAL "verify")
      set(_km_sdeps "[\"Threads\", \"PNG\"]")
      set(_km_sdeps_md "Threads, PNG")
    endif()
    if(_sm_idx GREATER 0)
      string(APPEND _sm_entries_json ",\n")
    endif()
    string(APPEND _sm_entries_json
      "    \"${_km}\": {\n"
      "      \"target\": \"Reify::ae_${_km}\",\n"
      "      \"tier\": \"${_km_tier}\",\n"
      "      \"installed\": ${_km_inst},\n"
      "      \"system_deps\": ${_km_sdeps}\n"
      "    }"
    )
    string(APPEND _sm_md_rows "| `${_km}` | `Reify::ae_${_km}` | ${_km_tier} | ${_km_inst_md} | ${_km_sdeps_md} |\n")
    math(EXPR _sm_idx "${_sm_idx} + 1")
  endforeach()

  string(REPLACE ";" "\", \"" _reify_inst_mods_json "${REIFY_INSTALLED_MODULES}")
  if(NOT "${_reify_inst_mods_json}" STREQUAL "")
    set(_reify_inst_mods_json "\"${_reify_inst_mods_json}\"")
  endif()
  if(APPLE)
    set(_reify_gfx_backend "Metal-T1")
  elseif(TARGET ae_gfx)
    set(_reify_gfx_backend "Vulkan-1.4")
  else()
    set(_reify_gfx_backend "none")
  endif()

  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/SUPPORTED_MODULES.json"
"{\n"
"  \"protocol\": \"reify.supported_modules/1\",\n"
"  \"engine\": \"Reify\",\n"
"  \"version\": \"${PROJECT_VERSION}\",\n"
"  \"git_commit\": \"${REIFY_GIT_COMMIT}\",\n"
"  \"platform\": \"${CMAKE_SYSTEM_NAME}\",\n"
"  \"arch\": \"${CMAKE_SYSTEM_PROCESSOR}\",\n"
"  \"gfx_backend\": \"${_reify_gfx_backend}\",\n"
"  \"installed_modules\": [${_reify_inst_mods_json}],\n"
"  \"modules\": {\n"
"${_sm_entries_json}\n"
"  }\n"
"}\n"
  )
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/SUPPORTED_MODULES.md"
"# Reify SDK — Supported Modules Matrix\n\n"
"- **Version**: `${PROJECT_VERSION}` (`${REIFY_GIT_COMMIT}`)\n"
"- **Platform / Arch**: `${CMAKE_SYSTEM_NAME}` / `${CMAKE_SYSTEM_PROCESSOR}`\n"
"- **Graphics Backend**: `${_reify_gfx_backend}`\n"
"- **CMake Usage**: `find_package(Reify CONFIG REQUIRED COMPONENTS core ...)`\n\n"
"| Module | CMake Target | Tier | Installed | External System Deps |\n"
"|---|---|---|---|---|\n"
"${_sm_md_rows}"
  )
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SUPPORTED_MODULES.json"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/reify"
  )
  install(FILES
      "${CMAKE_CURRENT_BINARY_DIR}/SUPPORTED_MODULES.json"
      "${CMAKE_CURRENT_BINARY_DIR}/SUPPORTED_MODULES.md"
    DESTINATION "docs"
  )

  # Install authoritative AI-only SDK docs & unmeasured boundaries (0 host paths)
  foreach(_sdk_doc REIFY_SDK.md REIFY_SCAN_EXPLORE.md REIFY_SWEEP.md REIFY_VFX.md REIFY_WHY_INVISIBLE.md UNMEASURED.md UNMEASURED_v0.2.0.md)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs/${_sdk_doc}")
      install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/docs/${_sdk_doc}"
        DESTINATION "docs"
      )
    endif()
  endforeach()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/CHANGELOG.md")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/CHANGELOG.md"
      DESTINATION "docs"
    )
  endif()

  # Install all authoritative JSON Schemas (`schemas/*.schema.json` + `abi.layout.json`)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/modules/verify/schemas")
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/engine/modules/verify/schemas/"
      DESTINATION "schemas"
      FILES_MATCHING PATTERN "*.json"
    )
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/engine/modules/verify/schemas/"
      DESTINATION "docs/schemas"
      FILES_MATCHING PATTERN "*.json"
    )
  endif()

  # Generate & install <SDK>/REIFY_SDK_VERSION.json with identical Git commit SHA (0 host paths)
  string(REPLACE ";" "\", \"" _reify_mods_json "${REIFY_INSTALLED_MODULES}")
  if(NOT "${_reify_mods_json}" STREQUAL "")
    set(_reify_mods_json "\"${_reify_mods_json}\"")
  endif()
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/REIFY_SDK_VERSION.json"
"{\n"
"  \"engine\": \"Reify\",\n"
"  \"version\": \"${PROJECT_VERSION}\",\n"
"  \"git_commit\": \"${REIFY_GIT_COMMIT}\",\n"
"  \"git_commit_full\": \"${REIFY_GIT_COMMIT_FULL}\",\n"
"  \"abi_v3_version\": 3,\n"
"  \"abi_v3_layout_hash\": \"0x2aef63a7477ad85e\",\n"
"  \"scene_abi_layout_hash\": \"0xdd55abc5503b9d68\",\n"
"  \"build_type\": \"${CMAKE_BUILD_TYPE}\",\n"
"  \"compiler_id\": \"${CMAKE_CXX_COMPILER_ID}\",\n"
"  \"compiler_version\": \"${CMAKE_CXX_COMPILER_VERSION}\",\n"
"  \"active_modules\": [${_reify_mods_json}]\n"
"}\n"
  )
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/REIFY_SDK_VERSION.json"
    DESTINATION "."
  )
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  install(FILES LICENSE-APACHE LICENSE-MIT COPYRIGHT THIRD_PARTY_NOTICES.md PROVENANCE.tsv
          DESTINATION share/reify/licenses)
endif()
