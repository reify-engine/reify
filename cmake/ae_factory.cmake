# cmake/ae_factory.cmake
# Unified Zero-Bloat Selective Module Registry & Link Factory.
#
# Single authoritative registry for all 13 canonical Reify modules (+ optional audio_device, vfx, jit, continuum, consensus & rt_gfx):
#   core     -> ae_core
#   sim      -> ae_sim      (DEPENDS core)
#   physics  -> ae_physics  (DEPENDS core; PRIVATE Jolt Recast Detour DetourCrowd)
#   gfx      -> ae_gfx      (DEPENDS core; ALIAS ae_e2_core)
#   geo      -> ae_geo      (DEPENDS core)
#   anim     -> ae_anim     (DEPENDS core geo; ALIAS ae_geo_anim with transitive ae_geo)
#   scene    -> ae_scene    (DEPENDS core geo anim)
#   audio    -> ae_audio    (DEPENDS core; pure CPU deterministic DSP/mixer)
#   world    -> ae_world    (DEPENDS core)
#   verify   -> ae_verify   (DEPENDS core)
#   ui       -> ae_ui       (DEPENDS core)
#   platform -> ae_platform (DEPENDS core; SDL3 window/input/IME/surface, NO SDL_GPU)
#   session  -> ae_session  (DEPENDS core; ABI v3 fixed-step runtime/WAL/save/replay)
#   rt_gfx   -> ae_rt_gfx   (optional Vulkan 1.4 RTGI static module)
#   audio_device -> ae_audio_device (optional 48kHz ring-buffer + miniaudio/FakeSound device layer)
#   vfx      -> ae_vfx      (optional deterministic SIMD particles/ribbons/decals + Vulkan WBOIT)
#   jit      -> ae_jit      (optional sub-microsecond Reify-IR v1 silicon compiler & Wavefront SIMD)
#
# Supports two seamless modes:
#   1. Installed Precompiled SDK mode (REIFY_PRECOMPILED_SDK=ON via find_package(Reify)):
#      Links directly to prebuilt imported Reify::ae_* static archives with ZERO
#      source-tree dependency and ZERO engine recompilation.
#   2. In-Tree Source mode (REIFY_PRECOMPILED_SDK=OFF):
#      Lazily calls add_subdirectory() ONLY for requested modules (zero bloat).
include_guard(GLOBAL)

if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(NOT REIFY_PRECOMPILED_SDK)
  get_filename_component(AE_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(AE_MODULES_ROOT "${AE_REPO_ROOT}/engine/modules")
  include("${CMAKE_CURRENT_LIST_DIR}/ae_third_party.cmake")
endif()

set(AE_CANONICAL_MODULES core sim physics gfx geo anim scene audio world verify ui platform session)
set(AE_RESERVED_EXTENSION_SLOTS "")

define_property(GLOBAL PROPERTY AE_REGISTERED_MODULES
  BRIEF_DOCS "Registered AE module names"
  FULL_DOCS  "List of registered canonical module names"
)
define_property(GLOBAL PROPERTY AE_ACTIVE_MODULES
  BRIEF_DOCS "Instantiated AE module names"
  FULL_DOCS  "List of modules actually instantiated via ae_require_module"
)

function(ae_apply_det_flags target)
  target_compile_features(${target} PUBLIC cxx_std_23)
  if(MSVC)
    target_compile_options(${target} PRIVATE /fp:precise /W4 /utf-8)
  else()
    target_compile_options(${target} PRIVATE
      -ffp-contract=off
      -fno-fast-math
      -fno-associative-math
      -fno-reciprocal-math
      -fno-unsafe-math-optimizations
      -ffunction-sections
      -fdata-sections
      -Wall -Wextra
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
      target_compile_options(${target} PRIVATE -msse4.2 -mavx2 -mno-fma)
    endif()
  endif()
endfunction()

function(ae_register_module)
  set(oneValueArgs NAME TARGET IMPORTED_TARGET SOURCE_DIR FACTORY_FN)
  set(multiValueArgs DEPENDS ALIASES)
  cmake_parse_arguments(RM "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if(NOT RM_NAME OR NOT RM_TARGET)
    message(FATAL_ERROR "[ae_factory] ae_register_module requires NAME and TARGET")
  endif()

  if(NOT RM_IMPORTED_TARGET)
    set(RM_IMPORTED_TARGET "Reify::${RM_TARGET}")
  endif()

  set_property(GLOBAL APPEND PROPERTY AE_REGISTERED_MODULES "${RM_NAME}")
  set_property(GLOBAL PROPERTY "AE_MOD_TARGET_${RM_NAME}" "${RM_TARGET}")
  set_property(GLOBAL PROPERTY "AE_MOD_IMPORTED_${RM_NAME}" "${RM_IMPORTED_TARGET}")
  if(RM_SOURCE_DIR)
    set_property(GLOBAL PROPERTY "AE_MOD_SRCDIR_${RM_NAME}" "${RM_SOURCE_DIR}")
  endif()
  if(RM_FACTORY_FN)
    set_property(GLOBAL PROPERTY "AE_MOD_FACTORY_${RM_NAME}" "${RM_FACTORY_FN}")
  endif()
  if(RM_DEPENDS)
    set_property(GLOBAL PROPERTY "AE_MOD_DEPENDS_${RM_NAME}" "${RM_DEPENDS}")
  endif()

  set_property(GLOBAL PROPERTY "AE_MOD_ALIAS_${RM_NAME}" "${RM_NAME}")
  set_property(GLOBAL PROPERTY "AE_MOD_ALIAS_${RM_TARGET}" "${RM_NAME}")
  set_property(GLOBAL PROPERTY "AE_MOD_ALIAS_${RM_IMPORTED_TARGET}" "${RM_NAME}")
  foreach(_al IN LISTS RM_ALIASES)
    set_property(GLOBAL PROPERTY "AE_MOD_ALIAS_${_al}" "${RM_NAME}")
  endforeach()
endfunction()

function(reify_register_extension_module)
  ae_register_module(${ARGN})
endfunction()

function(ae_resolve_module_names raw out_var)
  if(raw STREQUAL "ae_geo_anim" OR raw STREQUAL "geo_anim")
    set(${out_var} "geo;anim" PARENT_SCOPE)
    return()
  endif()

  get_property(_mapped GLOBAL PROPERTY "AE_MOD_ALIAS_${raw}")
  if(_mapped)
    set(${out_var} "${_mapped}" PARENT_SCOPE)
    return()
  endif()

  if(raw IN_LIST AE_RESERVED_EXTENSION_SLOTS)
    message(FATAL_ERROR
      "[ae_factory] Extension slot '${raw}' is reserved for Wave R1 (platform/session) and not yet registered in this SDK."
    )
  endif()

  get_property(_all GLOBAL PROPERTY AE_REGISTERED_MODULES)
  list(REMOVE_DUPLICATES _all)
  message(FATAL_ERROR "[ae_factory] Unknown module '${raw}'. Registered modules: ${_all} (reserved slots: ${AE_RESERVED_EXTENSION_SLOTS})")
endfunction()

# Register all 13 canonical modules (+ optional rt_gfx & audio_device) in a single authoritative registry
if(REIFY_PRECOMPILED_SDK)
  ae_register_module(NAME core     TARGET ae_core)
  ae_register_module(NAME sim      TARGET ae_sim      DEPENDS core)
  ae_register_module(NAME physics  TARGET ae_physics  DEPENDS core)
  ae_register_module(NAME gfx      TARGET ae_gfx      DEPENDS core ALIASES ae_e2_core Reify::ae_e2_core)
  ae_register_module(NAME geo      TARGET ae_geo      DEPENDS core)
  ae_register_module(NAME anim     TARGET ae_anim     DEPENDS core geo)
  ae_register_module(NAME scene    TARGET ae_scene    DEPENDS core geo anim)
  ae_register_module(NAME audio    TARGET ae_audio    DEPENDS core)
  ae_register_module(NAME world    TARGET ae_world    DEPENDS core)
  ae_register_module(NAME verify   TARGET ae_verify   DEPENDS core)
  ae_register_module(NAME ui       TARGET ae_ui       DEPENDS core)
  ae_register_module(NAME platform TARGET ae_platform DEPENDS core)
  ae_register_module(NAME session  TARGET ae_session  DEPENDS core)
  ae_register_module(NAME rt_gfx   TARGET ae_rt_gfx)
  if(TARGET Reify::ae_audio_device)
    ae_register_module(NAME audio_device TARGET ae_audio_device DEPENDS core audio)
  endif()
  if(TARGET Reify::ae_vfx)
    ae_register_module(NAME vfx TARGET ae_vfx DEPENDS core)
  endif()
  if(TARGET Reify::ae_jit)
    ae_register_module(NAME jit TARGET ae_jit DEPENDS core)
  endif()
  if(TARGET Reify::ae_continuum)
    ae_register_module(NAME continuum TARGET ae_continuum DEPENDS core)
  endif()
  if(TARGET Reify::ae_consensus)
    ae_register_module(NAME consensus TARGET ae_consensus DEPENDS core)
  endif()
else()
  ae_register_module(NAME core     TARGET ae_core     SOURCE_DIR "${AE_MODULES_ROOT}/core")
  ae_register_module(NAME sim      TARGET ae_sim      SOURCE_DIR "${AE_MODULES_ROOT}/sim"      DEPENDS core)
  ae_register_module(NAME physics  TARGET ae_physics  SOURCE_DIR "${AE_MODULES_ROOT}/physics"  DEPENDS core)
  ae_register_module(NAME gfx      TARGET ae_gfx      SOURCE_DIR "${AE_MODULES_ROOT}/gfx"      DEPENDS core ALIASES ae_e2_core)
  ae_register_module(NAME geo      TARGET ae_geo      SOURCE_DIR "${AE_MODULES_ROOT}/geo"      DEPENDS core)
  ae_register_module(NAME anim     TARGET ae_anim     SOURCE_DIR "${AE_MODULES_ROOT}/anim"     DEPENDS core geo)
  ae_register_module(NAME scene    TARGET ae_scene    SOURCE_DIR "${AE_MODULES_ROOT}/scene"    DEPENDS core geo anim)
  ae_register_module(NAME audio    TARGET ae_audio    SOURCE_DIR "${AE_MODULES_ROOT}/audio"    DEPENDS core)
  ae_register_module(NAME world    TARGET ae_world    SOURCE_DIR "${AE_MODULES_ROOT}/world"    DEPENDS core)
  ae_register_module(NAME verify   TARGET ae_verify   SOURCE_DIR "${AE_MODULES_ROOT}/verify"   DEPENDS core)
  ae_register_module(NAME ui       TARGET ae_ui       SOURCE_DIR "${AE_MODULES_ROOT}/ui"       DEPENDS core)
  ae_register_module(NAME platform TARGET ae_platform SOURCE_DIR "${AE_MODULES_ROOT}/platform" DEPENDS core)
  ae_register_module(NAME session  TARGET ae_session  SOURCE_DIR "${AE_MODULES_ROOT}/session"  DEPENDS core)
  ae_register_module(NAME rt_gfx   TARGET ae_rt_gfx   SOURCE_DIR "${AE_REPO_ROOT}/engine/rt_gfx")
  function(_ae_factory_audio_device)
    ae_require_module(audio)
  endfunction()
  ae_register_module(NAME audio_device TARGET ae_audio_device FACTORY_FN _ae_factory_audio_device DEPENDS core audio)
  ae_register_module(NAME vfx          TARGET ae_vfx          SOURCE_DIR "${AE_MODULES_ROOT}/vfx" DEPENDS core)
  ae_register_module(NAME jit          TARGET ae_jit          SOURCE_DIR "${AE_MODULES_ROOT}/jit" DEPENDS core)
  ae_register_module(NAME continuum    TARGET ae_continuum    SOURCE_DIR "${AE_MODULES_ROOT}/continuum" DEPENDS core)
  ae_register_module(NAME consensus    TARGET ae_consensus    SOURCE_DIR "${AE_MODULES_ROOT}/consensus" DEPENDS core)
endif()

# Register any future extension slots automatically if present
foreach(_ext IN LISTS AE_RESERVED_EXTENSION_SLOTS)
  if(REIFY_PRECOMPILED_SDK)
    if(TARGET "Reify::ae_${_ext}")
      ae_register_module(NAME "${_ext}" TARGET "ae_${_ext}" DEPENDS core)
    endif()
  elseif(EXISTS "${AE_MODULES_ROOT}/${_ext}/CMakeLists.txt")
    ae_register_module(NAME "${_ext}" TARGET "ae_${_ext}" SOURCE_DIR "${AE_MODULES_ROOT}/${_ext}" DEPENDS core)
  endif()
endforeach()

function(_ae_resolved_link_target mod out_var)
  get_property(_tgt GLOBAL PROPERTY "AE_MOD_TARGET_${mod}")
  get_property(_imp GLOBAL PROPERTY "AE_MOD_IMPORTED_${mod}")
  if(REIFY_PRECOMPILED_SDK AND TARGET "${_imp}")
    set(${out_var} "${_imp}" PARENT_SCOPE)
  elseif(TARGET "${_tgt}")
    set(${out_var} "${_tgt}" PARENT_SCOPE)
  elseif(TARGET "${_imp}")
    set(${out_var} "${_imp}" PARENT_SCOPE)
  else()
    set(${out_var} "" PARENT_SCOPE)
  endif()
endfunction()

function(ae_require_module raw_mod)
  ae_resolve_module_names("${raw_mod}" _canon_list)
  foreach(_mod IN LISTS _canon_list)
    get_property(_tgt GLOBAL PROPERTY "AE_MOD_TARGET_${_mod}")
    get_property(_imp GLOBAL PROPERTY "AE_MOD_IMPORTED_${_mod}")
    if(NOT _tgt)
      message(FATAL_ERROR "[ae_factory] Module '${_mod}' has no registered target")
    endif()

    if(REIFY_PRECOMPILED_SDK)
      if(NOT TARGET "${_imp}" AND NOT TARGET "${_tgt}")
        message(FATAL_ERROR
          "[ae_factory] Precompiled Reify SDK at '${REIFY_PREFIX}' does not contain requested module '${_mod}' (expected target '${_imp}'). "
          "Reinstall Reify SDK with '${_mod}' enabled."
        )
      endif()
      # Lazy per-module system dependency resolution when consumer used no-COMPONENTS find_package(Reify)
      if(((_mod STREQUAL "gfx") AND REIFY_GFX_NEEDS_VULKAN) OR (_mod STREQUAL "rt_gfx") OR ((_mod STREQUAL "vfx") AND REIFY_VFX_HAS_GFX))
        if(REIFY_HAS_VULKAN_DEP AND NOT TARGET Vulkan::Vulkan)
          find_package(Vulkan REQUIRED)
        endif()
      endif()
      if((_mod STREQUAL "gfx") OR (_mod STREQUAL "verify") OR ((_mod STREQUAL "vfx") AND REIFY_VFX_HAS_GFX))
        if(REIFY_HAS_PNG_DEP AND NOT TARGET PNG::PNG)
          find_package(PNG REQUIRED)
        endif()
      endif()
      if((_mod STREQUAL "gfx") OR ((_mod STREQUAL "vfx") AND REIFY_VFX_HAS_GFX))
        if(REIFY_HAS_OPENSSL_DEP AND NOT TARGET OpenSSL::Crypto)
          find_package(OpenSSL REQUIRED)
        endif()
      endif()
      get_property(_deps GLOBAL PROPERTY "AE_MOD_DEPENDS_${_mod}")
      foreach(_d IN LISTS _deps)
        ae_require_module("${_d}")
      endforeach()
      get_property(_active GLOBAL PROPERTY AE_ACTIVE_MODULES)
      if(NOT _mod IN_LIST _active)
        set_property(GLOBAL APPEND PROPERTY AE_ACTIVE_MODULES "${_mod}")
      endif()
      continue()
    endif()

    if(TARGET ${_tgt})
      get_property(_active GLOBAL PROPERTY AE_ACTIVE_MODULES)
      if(NOT _mod IN_LIST _active)
        set_property(GLOBAL APPEND PROPERTY AE_ACTIVE_MODULES "${_mod}")
      endif()
      continue()
    endif()

    get_property(_deps GLOBAL PROPERTY "AE_MOD_DEPENDS_${_mod}")
    foreach(_d IN LISTS _deps)
      ae_require_module("${_d}")
    endforeach()

    get_property(_fn GLOBAL PROPERTY "AE_MOD_FACTORY_${_mod}")
    if(_fn)
      cmake_language(CALL "${_fn}")
    else()
      string(TOUPPER "${_mod}" _mod_upper)
      get_property(_srcdir GLOBAL PROPERTY "AE_MOD_SRCDIR_${_mod}")
      if(DEFINED "AE_MODULE_${_mod_upper}_DIR" AND NOT "${AE_MODULE_${_mod_upper}_DIR}" STREQUAL "")
        set(_srcdir "${AE_MODULE_${_mod_upper}_DIR}")
      endif()

      if(_srcdir AND EXISTS "${_srcdir}/CMakeLists.txt")
        message(STATUS "[ae_factory] Lazily adding module '${_mod}' from ${_srcdir}")
        add_subdirectory("${_srcdir}" "${CMAKE_BINARY_DIR}/_ae_modules/${_mod}")
      else()
        message(FATAL_ERROR
          "[ae_factory] Module '${_mod}' (target '${_tgt}') was requested, but '${_srcdir}/CMakeLists.txt' does not exist."
        )
      endif()
    endif()

    if(NOT TARGET ${_tgt})
      message(FATAL_ERROR "[ae_factory] Lazy instantiation of module '${_mod}' did not define expected target '${_tgt}'")
    endif()

    set_property(GLOBAL APPEND PROPERTY AE_ACTIVE_MODULES "${_mod}")
  endforeach()
endfunction()

# Usage:
#   ae_game(NAME my_game MODULES core sim [physics gfx ...] SOURCES main.cpp ...)
function(ae_game)
  set(oneValueArgs NAME)
  set(multiValueArgs MODULES SOURCES)
  cmake_parse_arguments(G "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if(NOT G_NAME)
    list(LENGTH G_UNPARSED_ARGUMENTS _n_unparsed)
    if(_n_unparsed GREATER 0)
      list(GET G_UNPARSED_ARGUMENTS 0 G_NAME)
    else()
      message(FATAL_ERROR "[ae_game] Missing game NAME")
    endif()
  endif()

  if(NOT G_MODULES)
    message(FATAL_ERROR "[ae_game] Game '${G_NAME}' must declare MODULES (e.g. core sim)")
  endif()

  set(_norm_targets "")
  foreach(_m IN LISTS G_MODULES)
    ae_require_module("${_m}")
    ae_resolve_module_names("${_m}" _canon_list)
    foreach(_cm IN LISTS _canon_list)
      _ae_resolved_link_target("${_cm}" _ltgt)
      list(APPEND _norm_targets "${_ltgt}")
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES _norm_targets)

  add_executable(${G_NAME} ${G_SOURCES})
  ae_apply_det_flags(${G_NAME})
  target_link_libraries(${G_NAME} PRIVATE ${_norm_targets})

  if(UNIX AND NOT APPLE)
    target_link_options(${G_NAME} PRIVATE -Wl,--gc-sections)
  elseif(APPLE)
    target_link_options(${G_NAME} PRIVATE -Wl,-dead_strip)
  endif()

  set_target_properties(${G_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  set_property(TARGET ${G_NAME} PROPERTY AE_SELECTED_MODULES "${_norm_targets}")
  message(STATUS "[ae_game] Registered '${G_NAME}' with targets: ${_norm_targets}")
endfunction()

# Reify v1.0 official aliases & out-of-tree C23/C++23 ABI v2 shared game plugin factory
function(reify_require_module raw_mod)
  ae_require_module("${raw_mod}")
endfunction()

function(reify_game)
  ae_game(${ARGN})
endfunction()

# Usage:
#   reify_game_plugin(NAME my_game MODULES core sim [verify ...] SOURCES src/game_v2.cpp ...)
function(reify_game_plugin)
  set(options LINK_VERIFY)
  set(oneValueArgs NAME)
  set(multiValueArgs MODULES SOURCES)
  cmake_parse_arguments(G "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if(NOT G_NAME)
    list(LENGTH G_UNPARSED_ARGUMENTS _n_unparsed)
    if(_n_unparsed GREATER 0)
      list(GET G_UNPARSED_ARGUMENTS 0 G_NAME)
    else()
      message(FATAL_ERROR "[reify_game_plugin] Missing plugin NAME")
    endif()
  endif()

  if(NOT G_MODULES)
    message(FATAL_ERROR "[reify_game_plugin] Plugin '${G_NAME}' must declare MODULES (e.g. core sim)")
  endif()

  set(_norm_targets "")
  set(_link_targets "")
  foreach(_m IN LISTS G_MODULES)
    ae_require_module("${_m}")
    ae_resolve_module_names("${_m}" _canon_list)
    foreach(_cm IN LISTS _canon_list)
      _ae_resolved_link_target("${_cm}" _ltgt)
      list(APPEND _norm_targets "${_ltgt}")
      if(G_LINK_VERIFY OR NOT _cm STREQUAL "verify")
        list(APPEND _link_targets "${_ltgt}")
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES _norm_targets)
  list(REMOVE_DUPLICATES _link_targets)

  ae_require_module(core)
  _ae_resolved_link_target(core _core_tgt)
  if(NOT _core_tgt IN_LIST _link_targets)
    list(PREPEND _link_targets "${_core_tgt}")
  endif()

  add_library(${G_NAME} SHARED ${G_SOURCES})
  ae_apply_det_flags(${G_NAME})
  target_link_libraries(${G_NAME} PRIVATE ${_link_targets})

  if(UNIX AND NOT APPLE)
    target_link_options(${G_NAME} PRIVATE -Wl,--gc-sections)
  elseif(APPLE)
    target_link_options(${G_NAME} PRIVATE -Wl,-dead_strip)
  endif()

  set_target_properties(${G_NAME} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  set_property(TARGET ${G_NAME} PROPERTY AE_SELECTED_MODULES "${_norm_targets}")
  message(STATUS "[reify_game_plugin] Registered '${G_NAME}' linking [${_link_targets}] (active modules: ${_norm_targets})")
endfunction()

# Wave 3 C17: Single-Source Dual-Binding Static Monolithic Executable (`AE_LINK_MODE_MONOLITHIC=1`)
# Compiles the exact same ABI v3 game C++ sources directly into a standalone binary with
# ZERO dlopen/PLT/GOT indirection tax and bit-exact 0-bit parity with `reify_game_plugin` (.so).
#
# Usage:
#   reify_game_monolithic(
#     NAME my_game_mono
#     MODULES core sim [physics gfx ...]
#     GAME_SOURCES src/game_v3.cpp ...
#     [HOST_SOURCES src/main.cpp ...]
#     [SOURCES src/main.cpp ...]
#     [ENABLE_THIN_LTO]
#   )
function(reify_game_monolithic)
  set(options ENABLE_THIN_LTO)
  set(oneValueArgs NAME)
  set(multiValueArgs MODULES GAME_SOURCES HOST_SOURCES SOURCES)
  cmake_parse_arguments(G "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if(NOT G_NAME)
    list(LENGTH G_UNPARSED_ARGUMENTS _n_unparsed)
    if(_n_unparsed GREATER 0)
      list(GET G_UNPARSED_ARGUMENTS 0 G_NAME)
    else()
      message(FATAL_ERROR "[reify_game_monolithic] Missing target NAME")
    endif()
  endif()

  if(NOT G_MODULES)
    message(FATAL_ERROR "[reify_game_monolithic] Target '${G_NAME}' must declare MODULES (e.g. core sim)")
  endif()

  if(NOT G_GAME_SOURCES AND NOT G_HOST_SOURCES AND NOT G_SOURCES)
    message(FATAL_ERROR "[reify_game_monolithic] Target '${G_NAME}' must specify GAME_SOURCES (and optional HOST_SOURCES/SOURCES)")
  endif()

  set(_norm_targets "")
  foreach(_m IN LISTS G_MODULES)
    ae_require_module("${_m}")
    ae_resolve_module_names("${_m}" _canon_list)
    foreach(_cm IN LISTS _canon_list)
      _ae_resolved_link_target("${_cm}" _ltgt)
      list(APPEND _norm_targets "${_ltgt}")
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES _norm_targets)

  ae_require_module(core)
  _ae_resolved_link_target(core _core_tgt)
  if(NOT _core_tgt IN_LIST _norm_targets)
    list(PREPEND _norm_targets "${_core_tgt}")
  endif()

  set(_all_sources ${G_GAME_SOURCES} ${G_HOST_SOURCES} ${G_SOURCES})
  add_executable(${G_NAME} ${_all_sources})
  ae_apply_det_flags(${G_NAME})
  target_compile_definitions(${G_NAME} PRIVATE AE_LINK_MODE_MONOLITHIC=1)
  target_link_libraries(${G_NAME} PRIVATE ${_norm_targets})

  if(NOT MSVC)
    if(G_ENABLE_THIN_LTO)
      if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${G_NAME} PRIVATE -flto=thin)
        target_link_options(${G_NAME} PRIVATE -flto=thin -Wl,-mllvm,-fp-contract=off)
      else()
        target_compile_options(${G_NAME} PRIVATE -flto)
        target_link_options(${G_NAME} PRIVATE -flto -ffp-contract=off)
      endif()
    else()
      # Cut-line default: preserve exact FP evaluation order against `dev_plugin` (.so) -> 0-bit parity.
      target_compile_options(${G_NAME} PRIVATE -fno-lto)
      target_link_options(${G_NAME} PRIVATE -fno-lto)
    endif()
  endif()

  if(UNIX AND NOT APPLE)
    target_link_options(${G_NAME} PRIVATE -Wl,--gc-sections)
  elseif(APPLE)
    target_link_options(${G_NAME} PRIVATE -Wl,-dead_strip)
  endif()

  set_target_properties(${G_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  set_property(TARGET ${G_NAME} PROPERTY AE_SELECTED_MODULES "${_norm_targets}")
  set_property(TARGET ${G_NAME} PROPERTY AE_LINK_MODE "monolithic")
  message(STATUS "[reify_game_monolithic] Registered '${G_NAME}' (AE_LINK_MODE_MONOLITHIC=1, targets: ${_norm_targets})")
endfunction()
