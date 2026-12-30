# cmake/ae_third_party.cmake
# Single authoritative pinned third-party dependency registry.
#
# Every dependency is instantiated LAZILY on demand by the module that requires it:
#   - ae_ensure_meshopt()  -> ae_meshopt  (meshoptimizer v1.3, 67a14bf4845963b35b67f857234ab3baf62260d9, MIT)
#   - ae_ensure_fastgltf() -> ae_fastgltf (fastgltf,           d059308d2c12609486f2d9be9b11a1aa06e15d22, MIT)
#   - ae_ensure_xatlas()   -> ae_xatlas   (xatlas,             f700c7790aaa030e794b52ba7791a05c085faf0c, MIT)
#   - ae_ensure_stb()      -> AE_STB_INCLUDE_DIR (stb_image_write.h, 5c205738..., MIT/Public Domain)
#   - ae_ensure_jolt()     -> Jolt        (JoltPhysics v5.7.0, SHA-256 pinned, MIT)
#   - ae_ensure_recast()   -> Recast/Detour/DetourCrowd (9f4ce64458dfae86e1239c525ddc219c4e9e06f1, zlib)
#   - ae_ensure_sdl3()     -> SDL3::SDL3-static (SDL3 3.4.22, SHA-256 pinned, zlib; SDL_GPU=OFF)
#
# Offline cache resolution uses ONLY standard CMake/environment variables:
#   REIFY_THIRD_PARTY_CACHE / $ENV{REIFY_THIRD_PARTY_CACHE}
#   AE_DEPS_CACHE           / $ENV{AE_DEPS_CACHE}
#   AE_THIRD_PARTY_DIR      / $ENV{AE_THIRD_PARTY_DIR}
#   FETCHCONTENT_BASE_DIR   / $ENV{FETCHCONTENT_BASE_DIR}
# ZERO personal developer paths ($ENV{HOME}/work/...) exist in this registry.
include_guard(GLOBAL)
include(FetchContent)

set(AE_PINNED_MESHOPT_VERSION "1.3" CACHE STRING "Canonical meshoptimizer version across all modules")
set(AE_PINNED_MESHOPT_COMMIT  "67a14bf4845963b35b67f857234ab3baf62260d9" CACHE STRING "Canonical meshoptimizer commit")
set(AE_PINNED_FASTGLTF_COMMIT "d059308d2c12609486f2d9be9b11a1aa06e15d22" CACHE STRING "Canonical fastgltf commit")
set(AE_PINNED_XATLAS_COMMIT   "f700c7790aaa030e794b52ba7791a05c085faf0c" CACHE STRING "Canonical xatlas commit")
set(AE_PINNED_JOLT_VERSION    "5.7.0" CACHE STRING "Canonical JoltPhysics version")
set(AE_PINNED_RECAST_COMMIT   "9f4ce64458dfae86e1239c525ddc219c4e9e06f1" CACHE STRING "Canonical RecastNavigation commit")
set(AE_PINNED_SDL3_VERSION    "3.4.22" CACHE STRING "Canonical SDL3 version")
set(AE_PINNED_SDL3_SHA256     "60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427" CACHE STRING "Canonical SDL3 tarball SHA-256")

option(AE_FETCH_THIRD_PARTY "Allow FetchContent download if third-party sources are not in local cache" ON)
set(REIFY_THIRD_PARTY_CACHE "" CACHE PATH "Standard offline cache root containing pinned third-party sources")
set(AE_DEPS_CACHE "" CACHE PATH "Optional offline cache directory containing pinned third-party sources")
set(AE_THIRD_PARTY_DIR "" CACHE PATH "Optional third_party root containing meshoptimizer/fastgltf/xatlas")

function(_ae_find_cached_dir rel_probe out_var)
  set(_candidates "")
  foreach(_var REIFY_THIRD_PARTY_CACHE AE_DEPS_CACHE AE_THIRD_PARTY_DIR FETCHCONTENT_BASE_DIR)
    if(DEFINED ${_var} AND NOT "${${_var}}" STREQUAL "")
      list(APPEND _candidates "${${_var}}")
    endif()
    if(DEFINED ENV{${_var}} AND NOT "$ENV{${_var}}" STREQUAL "")
      list(APPEND _candidates "$ENV{${_var}}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _candidates)

  foreach(_base IN LISTS _candidates)
    if(EXISTS "${_base}/${rel_probe}")
      set(${out_var} "${_base}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  set(${out_var} "" PARENT_SCOPE)
endfunction()

# Canonicalize resolved third-party source dir into `reify_deps/<canonical_name>` so static archives
# (.a) are 100% byte-identical whether built from `xatlas/` or FetchContent `ae_xatlas_src-src/`!
function(_ae_apply_canonical_prefix_map target_name src_dir canonical_name)
  if(MSVC OR NOT TARGET "${target_name}" OR "${src_dir}" STREQUAL "")
    return()
  endif()
  get_filename_component(_abs "${src_dir}" ABSOLUTE)
  file(REAL_PATH "${_abs}" _real)
  set(_opts
    "-ffile-prefix-map=${_abs}=reify_deps/${canonical_name}"
    "-ffile-prefix-map=${_real}=reify_deps/${canonical_name}"
    "-fmacro-prefix-map=${_abs}=reify_deps/${canonical_name}"
    "-fmacro-prefix-map=${_real}=reify_deps/${canonical_name}"
    "-fdebug-prefix-map=${_abs}=reify_deps/${canonical_name}"
    "-fdebug-prefix-map=${_real}=reify_deps/${canonical_name}"
  )
  target_compile_options("${target_name}" PRIVATE ${_opts})
  target_compile_options("${target_name}" INTERFACE "$<BUILD_INTERFACE:${_opts}>")
endfunction()

# -----------------------------------------------------------------------------
# 1. meshoptimizer v1.3 (67a14bf4845963b35b67f857234ab3baf62260d9, MIT) -> ae_meshopt
# -----------------------------------------------------------------------------
function(ae_ensure_meshopt)
  if(TARGET ae_meshopt)
    return()
  endif()

  set(_src_dir "")
  _ae_find_cached_dir("meshoptimizer/src/allocator.cpp" _cache_base)
  if(_cache_base)
    set(_src_dir "${_cache_base}/meshoptimizer")
    message(STATUS "[ae_third_party] Using cached meshoptimizer v1.3: ${_src_dir}")
  else()
    _ae_find_cached_dir("ae_meshopt_src-src/src/allocator.cpp" _fc_base)
    if(_fc_base)
      set(_src_dir "${_fc_base}/ae_meshopt_src-src")
      message(STATUS "[ae_third_party] Using FetchContent-cached meshoptimizer v1.3: ${_src_dir}")
    elseif(AE_FETCH_THIRD_PARTY)
      if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
      endif()
      FetchContent_Declare(ae_meshopt_src
        GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
        GIT_TAG        "${AE_PINNED_MESHOPT_COMMIT}"
        GIT_SHALLOW    FALSE
      )
      FetchContent_GetProperties(ae_meshopt_src)
      if(NOT ae_meshopt_src_POPULATED)
        FetchContent_Populate(ae_meshopt_src)
      endif()
      set(_src_dir "${ae_meshopt_src_SOURCE_DIR}")
    else()
      message(FATAL_ERROR "[ae_third_party] meshoptimizer v1.3 not found in REIFY_THIRD_PARTY_CACHE/FETCHCONTENT_BASE_DIR and AE_FETCH_THIRD_PARTY=OFF")
    endif()
  endif()

  add_library(ae_meshopt STATIC
    "${_src_dir}/src/allocator.cpp"
    "${_src_dir}/src/clusterizer.cpp"
    "${_src_dir}/src/indexanalyzer.cpp"
    "${_src_dir}/src/indexcodec.cpp"
    "${_src_dir}/src/indexgenerator.cpp"
    "${_src_dir}/src/meshletcodec.cpp"
    "${_src_dir}/src/meshletutils.cpp"
    "${_src_dir}/src/overdrawoptimizer.cpp"
    "${_src_dir}/src/partition.cpp"
    "${_src_dir}/src/quantization.cpp"
    "${_src_dir}/src/rasterizer.cpp"
    "${_src_dir}/src/simplifier.cpp"
    "${_src_dir}/src/spatialorder.cpp"
    "${_src_dir}/src/stripifier.cpp"
    "${_src_dir}/src/vcacheoptimizer.cpp"
    "${_src_dir}/src/vertexcodec.cpp"
    "${_src_dir}/src/vertexfilter.cpp"
    "${_src_dir}/src/vfetchoptimizer.cpp"
  )
  target_include_directories(ae_meshopt SYSTEM PUBLIC
    $<BUILD_INTERFACE:${_src_dir}/src>
    $<INSTALL_INTERFACE:include/reify_third_party/meshopt>
  )
  target_compile_options(ae_meshopt PRIVATE -O3 -fno-fast-math -ffp-contract=off -w)
  _ae_apply_canonical_prefix_map(ae_meshopt "${_src_dir}" "meshoptimizer")
  target_compile_definitions(ae_meshopt PUBLIC
    AE_MESHOPTIMIZER_VERSION="1.3"
    AE_MESHOPTIMIZER_PIN="67a14bf4845963b35b67f857234ab3baf62260d9"
  )
  set_property(GLOBAL PROPERTY REIFY_MESHOPT_HEADER "${_src_dir}/src/meshoptimizer.h")
endfunction()

# -----------------------------------------------------------------------------
# 2. fastgltf (d059308d2c12609486f2d9be9b11a1aa06e15d22, MIT) -> ae_fastgltf
# -----------------------------------------------------------------------------
function(ae_ensure_fastgltf)
  if(TARGET ae_fastgltf)
    return()
  endif()

  if(NOT TARGET fastgltf::fastgltf)
    # Keep exported ReifyTargets hermetic: always use fastgltf's SHA-256-pinned
    # static simdjson/simdutf rather than a host Homebrew/system package.
    set(CMAKE_DISABLE_FIND_PACKAGE_simdjson TRUE)
    set(CMAKE_DISABLE_FIND_PACKAGE_simdutf  TRUE)
    set(FASTGLTF_COMPILE_AS_CPP20 ON CACHE BOOL "" FORCE)
    set(_src_dir "")
    if(DEFINED AE_FASTGLTF_DIR AND EXISTS "${AE_FASTGLTF_DIR}/CMakeLists.txt")
      set(_src_dir "${AE_FASTGLTF_DIR}")
    else()
      _ae_find_cached_dir("fastgltf/CMakeLists.txt" _cache_base)
      if(_cache_base)
        set(_src_dir "${_cache_base}/fastgltf")
      else()
        _ae_find_cached_dir("ae_fastgltf_src-src/CMakeLists.txt" _fc_base)
        if(_fc_base)
          set(_src_dir "${_fc_base}/ae_fastgltf_src-src")
        endif()
      endif()
    endif()

    if(_src_dir)
      message(STATUS "[ae_third_party] Using cached fastgltf: ${_src_dir}")
      add_subdirectory("${_src_dir}" "${CMAKE_BINARY_DIR}/_deps/fastgltf-build" EXCLUDE_FROM_ALL)
    elseif(AE_FETCH_THIRD_PARTY)
      FetchContent_Declare(ae_fastgltf_src
        GIT_REPOSITORY https://github.com/spnda/fastgltf.git
        GIT_TAG        "${AE_PINNED_FASTGLTF_COMMIT}"
        GIT_SHALLOW    FALSE
        EXCLUDE_FROM_ALL
      )
      FetchContent_MakeAvailable(ae_fastgltf_src)
    else()
      message(FATAL_ERROR "[ae_third_party] fastgltf not found in REIFY_THIRD_PARTY_CACHE/FETCHCONTENT_BASE_DIR and AE_FETCH_THIRD_PARTY=OFF")
    endif()
  endif()

  if(NOT MSVC)
    foreach(_fg_t fastgltf fastgltf_simdutf fastgltf_simdjson)
      if(TARGET ${_fg_t})
        target_compile_options(${_fg_t} PRIVATE -w)
      endif()
    endforeach()
  endif()

  if(TARGET fastgltf)
    get_target_property(_fg_src fastgltf SOURCE_DIR)
    if(_fg_src AND EXISTS "${_fg_src}/include/fastgltf")
      set_property(GLOBAL PROPERTY REIFY_FASTGLTF_INCLUDE_DIR "${_fg_src}/include")
    endif()
    add_library(ae_fastgltf ALIAS fastgltf)
  else()
    add_library(ae_fastgltf INTERFACE)
    target_link_libraries(ae_fastgltf INTERFACE fastgltf::fastgltf)
  endif()
endfunction()

# -----------------------------------------------------------------------------
# 3. xatlas (f700c7790aaa030e794b52ba7791a05c085faf0c, MIT; zero Eigen/libigl) -> ae_xatlas
# -----------------------------------------------------------------------------
function(ae_ensure_xatlas)
  if(TARGET ae_xatlas)
    return()
  endif()
  find_package(Threads REQUIRED)

  set(_src_dir "")
  _ae_find_cached_dir("xatlas/source/xatlas/xatlas.cpp" _cache_base)
  if(_cache_base)
    set(_src_dir "${_cache_base}/xatlas")
    message(STATUS "[ae_third_party] Using cached xatlas: ${_src_dir}")
  else()
    _ae_find_cached_dir("ae_xatlas_src-src/source/xatlas/xatlas.cpp" _fc_base)
    if(_fc_base)
      set(_src_dir "${_fc_base}/ae_xatlas_src-src")
      message(STATUS "[ae_third_party] Using FetchContent-cached xatlas: ${_src_dir}")
    elseif(AE_FETCH_THIRD_PARTY)
      if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
      endif()
      FetchContent_Declare(ae_xatlas_src
        GIT_REPOSITORY https://github.com/jpcy/xatlas.git
        GIT_TAG        "${AE_PINNED_XATLAS_COMMIT}"
        GIT_SHALLOW    FALSE
      )
      FetchContent_GetProperties(ae_xatlas_src)
      if(NOT ae_xatlas_src_POPULATED)
        FetchContent_Populate(ae_xatlas_src)
      endif()
      set(_src_dir "${ae_xatlas_src_SOURCE_DIR}")
    else()
      message(FATAL_ERROR "[ae_third_party] xatlas not found in REIFY_THIRD_PARTY_CACHE/FETCHCONTENT_BASE_DIR and AE_FETCH_THIRD_PARTY=OFF")
    endif()
  endif()

  # Strictly compile only source/xatlas/xatlas.cpp (MIT); never touch unused thirdparty/Eigen/libigl.
  add_library(ae_xatlas STATIC "${_src_dir}/source/xatlas/xatlas.cpp")
  target_include_directories(ae_xatlas SYSTEM PUBLIC
    $<BUILD_INTERFACE:${_src_dir}/source/xatlas>
    $<INSTALL_INTERFACE:include/reify_third_party/xatlas>
  )
  target_compile_options(ae_xatlas PRIVATE -O3 -fno-fast-math -ffp-contract=off -w)
  _ae_apply_canonical_prefix_map(ae_xatlas "${_src_dir}" "xatlas")
  target_link_libraries(ae_xatlas PUBLIC Threads::Threads)
  set_property(GLOBAL PROPERTY REIFY_XATLAS_HEADER "${_src_dir}/source/xatlas/xatlas.h")
endfunction()

# -----------------------------------------------------------------------------
# 4. stb_image_write.h (v1.19, vendored canonical in-repo header, MIT / Public Domain)
# -----------------------------------------------------------------------------
function(ae_ensure_stb out_inc_dir)
  # Always prioritize the canonical vendored in-repo header first so external cache contents
  # can never silently substitute a different stb_image_write.h version into installed SDKs.
  get_filename_component(_repo_stb_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../engine/third_party/stb" ABSOLUTE)
  if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/engine/third_party/stb/stb_image_write.h")
    set_property(GLOBAL PROPERTY REIFY_STB_HEADER "${AE_REPO_ROOT}/engine/third_party/stb/stb_image_write.h")
    set(${out_inc_dir} "${AE_REPO_ROOT}/engine/third_party/stb" PARENT_SCOPE)
    return()
  endif()
  if(EXISTS "${_repo_stb_dir}/stb_image_write.h")
    set_property(GLOBAL PROPERTY REIFY_STB_HEADER "${_repo_stb_dir}/stb_image_write.h")
    set(${out_inc_dir} "${_repo_stb_dir}" PARENT_SCOPE)
    return()
  endif()
  message(FATAL_ERROR "[ae_third_party] Canonical engine/third_party/stb/stb_image_write.h is missing")
endfunction()

# -----------------------------------------------------------------------------
# 5. JoltPhysics v5.7.0 (MIT, deterministic cross-platform) -> Jolt
# -----------------------------------------------------------------------------
function(ae_ensure_jolt)
  if(TARGET Jolt)
    return()
  endif()

  set(CROSS_PLATFORM_DETERMINISTIC ON CACHE BOOL "" FORCE)
  set(DOUBLE_PRECISION OFF CACHE BOOL "" FORCE)
  set(OBJECT_LAYER_BITS 16 CACHE STRING "" FORCE)
  set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)
  set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
  set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
  set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
  set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
  set(CPP_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _ae_bt_upper)
  set(_ae_all_cxx_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_ae_bt_upper}}")
  if(_ae_all_cxx_flags MATCHES "-fsanitize=[^ ]*(undefined|vptr)")
    set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
  else()
    set(CPP_RTTI_ENABLED OFF CACHE BOOL "" FORCE)
  endif()
  set(USE_ASSERTS OFF CACHE BOOL "" FORCE)

  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(USE_SSE4_1 ON CACHE BOOL "" FORCE)
    set(USE_SSE4_2 ON CACHE BOOL "" FORCE)
    set(USE_AVX ON CACHE BOOL "" FORCE)
    set(USE_AVX2 ON CACHE BOOL "" FORCE)
    set(USE_AVX512 OFF CACHE BOOL "" FORCE)
    set(USE_FMADD OFF CACHE BOOL "" FORCE)
    set(USE_F16C OFF CACHE BOOL "" FORCE)
  endif()

  set(JPH_USE_DX12 OFF CACHE BOOL "" FORCE)
  set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
  set(JPH_USE_MTL OFF CACHE BOOL "" FORCE)
  set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "" FORCE)
  set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
  set(DEBUG_RENDERER_IN_DISTRIBUTION OFF CACHE BOOL "" FORCE)
  set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
  set(PROFILER_IN_DISTRIBUTION OFF CACHE BOOL "" FORCE)
  set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
  set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
  set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
  set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
  set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)

  _ae_find_cached_dir("JoltPhysics-5.7.0/Build/CMakeLists.txt" _cache_base)
  if(_cache_base)
    message(STATUS "[ae_third_party] Using cached JoltPhysics v5.7.0: ${_cache_base}/JoltPhysics-5.7.0")
    add_subdirectory("${_cache_base}/JoltPhysics-5.7.0/Build" "${CMAKE_BINARY_DIR}/_deps/jolt-build" EXCLUDE_FROM_ALL)
  else()
    _ae_find_cached_dir("joltphysics-src/Build/CMakeLists.txt" _fc_base)
    if(_fc_base)
      message(STATUS "[ae_third_party] Using FetchContent-cached JoltPhysics v5.7.0: ${_fc_base}/joltphysics-src")
      add_subdirectory("${_fc_base}/joltphysics-src/Build" "${CMAKE_BINARY_DIR}/_deps/jolt-build" EXCLUDE_FROM_ALL)
    else()
      set(_jolt_url "")
      _ae_find_cached_dir("JoltPhysics-5.7.0.tar.gz" _tar_base)
      if(_tar_base)
        set(_jolt_url "${_tar_base}/JoltPhysics-5.7.0.tar.gz")
      elseif(AE_FETCH_THIRD_PARTY)
        set(_jolt_url "https://github.com/jrouwe/JoltPhysics/archive/refs/tags/v5.7.0.tar.gz")
      else()
        message(FATAL_ERROR "[ae_third_party] JoltPhysics v5.7.0 not found in REIFY_THIRD_PARTY_CACHE/FETCHCONTENT_BASE_DIR and AE_FETCH_THIRD_PARTY=OFF")
      endif()
      FetchContent_Declare(
        JoltPhysics
        URL "${_jolt_url}"
        URL_HASH "SHA256=9a0a405f2375dc4bd9f72486c56e1cbc7794c6a62e42fc48fadea45dfc93dacc"
        SOURCE_SUBDIR "Build"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        EXCLUDE_FROM_ALL
      )
      FetchContent_MakeAvailable(JoltPhysics)
    endif()
  endif()

  if(TARGET Jolt AND NOT MSVC)
    target_compile_options(Jolt PRIVATE -ffp-contract=off -fno-fast-math -w)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
      target_compile_options(Jolt PRIVATE -mno-fma)
    endif()
  endif()
endfunction()

# -----------------------------------------------------------------------------
# 6. RecastNavigation (9f4ce64458dfae86e1239c525ddc219c4e9e06f1, zlib) -> Recast/Detour/DetourCrowd
# -----------------------------------------------------------------------------
function(ae_ensure_recast)
  if(TARGET DetourCrowd)
    return()
  endif()

  set(RECASTNAVIGATION_DEMO OFF CACHE BOOL "" FORCE)
  set(RECASTNAVIGATION_TESTS OFF CACHE BOOL "" FORCE)
  set(RECASTNAVIGATION_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(RECASTNAVIGATION_ENABLE_FAST_MATH OFF CACHE BOOL "" FORCE)

  set(_recast_src_dir "")
  _ae_find_cached_dir("recastnavigation/CMakeLists.txt" _cache_base)
  if(_cache_base)
    set(_recast_src_dir "${_cache_base}/recastnavigation")
    message(STATUS "[ae_third_party] Using cached RecastNavigation: ${_recast_src_dir}")
    add_subdirectory("${_recast_src_dir}" "${CMAKE_BINARY_DIR}/_deps/recast-build" EXCLUDE_FROM_ALL)
  else()
    _ae_find_cached_dir("recastnavigation-src/CMakeLists.txt" _fc_base)
    if(_fc_base)
      set(_recast_src_dir "${_fc_base}/recastnavigation-src")
      message(STATUS "[ae_third_party] Using FetchContent-cached RecastNavigation: ${_recast_src_dir}")
      add_subdirectory("${_recast_src_dir}" "${CMAKE_BINARY_DIR}/_deps/recast-build" EXCLUDE_FROM_ALL)
    elseif(AE_FETCH_THIRD_PARTY)
      FetchContent_Declare(
        RecastNavigation
        GIT_REPOSITORY "https://github.com/recastnavigation/recastnavigation.git"
        GIT_TAG        "${AE_PINNED_RECAST_COMMIT}"
        GIT_SHALLOW    FALSE
        EXCLUDE_FROM_ALL
      )
      FetchContent_MakeAvailable(RecastNavigation)
      set(_recast_src_dir "${recastnavigation_SOURCE_DIR}")
    else()
      message(FATAL_ERROR "[ae_third_party] RecastNavigation not found in REIFY_THIRD_PARTY_CACHE/FETCHCONTENT_BASE_DIR and AE_FETCH_THIRD_PARTY=OFF")
    endif()
  endif()

  if(NOT MSVC)
    foreach(_t Recast Detour DetourCrowd)
      if(TARGET ${_t})
        target_compile_options(${_t} PRIVATE -ffp-contract=off -fno-fast-math -w)
        _ae_apply_canonical_prefix_map(${_t} "${_recast_src_dir}" "recastnavigation")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
          target_compile_options(${_t} PRIVATE -mno-fma)
        endif()
      endif()
    endforeach()
  endif()
endfunction()

# -----------------------------------------------------------------------------
# 7. SDL3 3.4.22 (zlib, SHA-256 pinned; window/input/IME/Vulkan-surface ONLY, SDL_GPU=OFF)
# -----------------------------------------------------------------------------
function(ae_ensure_sdl3)
  if(TARGET SDL3::SDL3-static OR TARGET SDL3-static)
    return()
  endif()

  option(AE_SDL3_X11 "Enable SDL3 X11 video backend on Linux" ON)
  option(AE_SDL3_WAYLAND "Enable SDL3 Wayland video backend on Linux" ON)

  # Strict minimal surface: NO SDL_GPU, NO SDL_AUDIO, NO SDL_RENDER, NO SDL_OPENGL
  foreach(_off SHARED TEST_LIBRARY TESTS EXAMPLES INSTALL DISABLE_INSTALL_DOCS
               AUDIO CAMERA HAPTIC HIDAPI_LIBUSB SENSOR DIALOG TRAY
               RENDER OPENGL OPENGLES GPU POWER)
    set(SDL_${_off} OFF CACHE BOOL "" FORCE)
  endforeach()
  set(SDL_DISABLE_INSTALL ON CACHE BOOL "" FORCE)
  set(SDL_DISABLE_UNINSTALL ON CACHE BOOL "" FORCE)
  foreach(_on STATIC JOYSTICK HIDAPI VULKAN)
    set(SDL_${_on} ON CACHE BOOL "" FORCE)
  endforeach()
  if(UNIX AND NOT APPLE)
    set(SDL_X11 "${AE_SDL3_X11}" CACHE BOOL "" FORCE)
    set(SDL_X11_XTEST OFF CACHE BOOL "" FORCE)
    set(SDL_X11_XSCRNSAVER OFF CACHE BOOL "" FORCE)
    set(SDL_WAYLAND "${AE_SDL3_WAYLAND}" CACHE BOOL "" FORCE)
    set(SDL_RPATH OFF CACHE BOOL "" FORCE)
    set(SDL_UNIX_CONSOLE_BUILD ON CACHE BOOL "" FORCE)
  endif()

  # Third-party SDL3 CMake feature probes (check_c_source_compiles) fail if caller passes global -Werror;
  # strip -Werror only inside this function scope (engine targets keep full -Wall -Wextra -Werror).
  string(REPLACE "-Werror" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
  string(REPLACE "-Werror" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")

  set(_src_dir "")
  _ae_find_cached_dir("SDL3-${AE_PINNED_SDL3_VERSION}/CMakeLists.txt" _cache_base)
  if(_cache_base)
    set(_src_dir "${_cache_base}/SDL3-${AE_PINNED_SDL3_VERSION}")
    message(STATUS "[ae_third_party] Using cached SDL3 ${AE_PINNED_SDL3_VERSION}: ${_src_dir}")
    add_subdirectory("${_src_dir}" "${CMAKE_BINARY_DIR}/_deps/sdl3-build" EXCLUDE_FROM_ALL)
  else()
    _ae_find_cached_dir("ae_sdl3_src-src/CMakeLists.txt" _fc_base)
    if(_fc_base)
      set(_src_dir "${_fc_base}/ae_sdl3_src-src")
      message(STATUS "[ae_third_party] Using FetchContent-cached SDL3 ${AE_PINNED_SDL3_VERSION}: ${_src_dir}")
      add_subdirectory("${_src_dir}" "${CMAKE_BINARY_DIR}/_deps/sdl3-build" EXCLUDE_FROM_ALL)
    else()
      set(_sdl_url "")
      _ae_find_cached_dir("SDL3-${AE_PINNED_SDL3_VERSION}.tar.gz" _tar_base)
      if(_tar_base)
        set(_sdl_url "${_tar_base}/SDL3-${AE_PINNED_SDL3_VERSION}.tar.gz")
        message(STATUS "[ae_third_party] Using cached SDL3 tarball: ${_sdl_url}")
      elseif(AE_FETCH_THIRD_PARTY)
        set(_sdl_url "https://github.com/libsdl-org/SDL/releases/download/release-${AE_PINNED_SDL3_VERSION}/SDL3-${AE_PINNED_SDL3_VERSION}.tar.gz")
      else()
        message(FATAL_ERROR "[ae_third_party] SDL3 ${AE_PINNED_SDL3_VERSION} not found in REIFY_THIRD_PARTY_CACHE/AE_DEPS_CACHE and AE_FETCH_THIRD_PARTY=OFF")
      endif()
      FetchContent_Declare(
        ae_sdl3_src
        URL "${_sdl_url}"
        URL_HASH "SHA256=${AE_PINNED_SDL3_SHA256}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        EXCLUDE_FROM_ALL
      )
      FetchContent_MakeAvailable(ae_sdl3_src)
    endif()
  endif()

  if(NOT MSVC)
    foreach(_st SDL3-static SDL_uclibc)
      if(TARGET ${_st})
        target_compile_options(${_st} PRIVATE -w)
      endif()
    endforeach()
  endif()
endfunction()
