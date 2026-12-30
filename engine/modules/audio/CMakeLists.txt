# engine/modules/audio/CMakeLists.txt — ae_audio (pure CPU deterministic) + optional ae_audio_device (ring buffer + miniaudio/FakeSound)
find_package(Threads REQUIRED)

add_library(ae_audio STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/dsp_sfx.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/proc_music.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/mixer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/audio_qa.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/audio_trace.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/room_acoustics.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/acoustics.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/acoustics_sheet.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/wav_loader.cpp"
)
target_include_directories(ae_audio PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ae_audio PUBLIC ae_core Threads::Threads)
target_compile_options(ae_audio PRIVATE
  -O3 -ffp-contract=off -fno-fast-math -fno-associative-math -fno-reciprocal-math -fno-unsafe-math-optimizations
  -Wall -Wextra -Wno-unused-parameter
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  target_compile_options(ae_audio PRIVATE -mno-fma)
endif()
target_compile_features(ae_audio PUBLIC cxx_std_23)
target_compile_definitions(ae_audio PUBLIC AE_HAS_AUDIO=1)

# 2-tier separation: real-time continuous ring buffer + FakeSound + miniaudio device playback (NO bake.cpp!)
option(AE_BUILD_AUDIO_DEVICE "Build optional ae_audio_device (ring buffer + FakeSound + miniaudio)" ON)
if(AE_BUILD_AUDIO_DEVICE)
  get_filename_component(_ae_miniaudio_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/miniaudio" ABSOLUTE)
  add_library(ae_audio_device STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/device_ring.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/device_speaker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/device_system.cpp"
  )
  target_include_directories(ae_audio_device
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  )
  target_include_directories(ae_audio_device SYSTEM
    PRIVATE "${_ae_miniaudio_dir}"
  )
  target_link_libraries(ae_audio_device PUBLIC ae_audio Threads::Threads)
  target_compile_features(ae_audio_device PUBLIC cxx_std_23)
  target_compile_definitions(ae_audio_device PUBLIC AE_HAS_AUDIO_DEVICE=1)
  if(NOT MSVC)
    set_source_files_properties(
      "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/device_ring.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/device_speaker.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/audio/device_system.cpp"
      PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-fno-fast-math;-fno-associative-math;-fno-reciprocal-math;-fno-unsafe-math-optimizations;-Wall;-Wextra;-Werror"
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
      target_compile_options(ae_audio_device PRIVATE -mno-fma)
    endif()
  endif()
  if(APPLE)
    target_compile_definitions(ae_audio_device PRIVATE MA_NO_RUNTIME_LINKING)
    target_link_libraries(ae_audio_device PRIVATE
      "-framework CoreAudio" "-framework AudioToolbox" "-framework CoreFoundation"
    )
  elseif(UNIX)
    target_link_libraries(ae_audio_device PRIVATE ${CMAKE_DL_LIBS} m)
  endif()
endif()

# Register C21 acoustics & dynamic FDN verification suite whenever ae_audio and ae_physics are active
# (deferred registration handles any AE_ENABLED_MODULES order without touching root CMakeLists.txt).
function(_ae_register_c21_acoustics_fdn_test)
  if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
     AND TARGET ae_audio AND TARGET ae_physics
     AND EXISTS "${AE_REPO_ROOT}/tests/audio/ae_c21_acoustics_fdn_test.cpp"
     AND NOT TARGET ae_c21_acoustics_fdn_test)
    add_executable(ae_c21_acoustics_fdn_test "${AE_REPO_ROOT}/tests/audio/ae_c21_acoustics_fdn_test.cpp")
    ae_apply_det_flags(ae_c21_acoustics_fdn_test)
    if(NOT MSVC)
      target_compile_options(ae_c21_acoustics_fdn_test PRIVATE -O3 -Wall -Wextra -Werror -Wno-unused-parameter)
    endif()
    target_link_libraries(ae_c21_acoustics_fdn_test PRIVATE ae_audio ae_physics ae_core)
    add_test(NAME ae_c21_acoustics_fdn_test
      COMMAND ae_c21_acoustics_fdn_test --out-png "${CMAKE_BINARY_DIR}/audio_sheet.png"
    )
  endif()
endfunction()

if(TARGET ae_physics)
  _ae_register_c21_acoustics_fdn_test()
elseif(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT)
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c21_acoustics_fdn_test)
endif()

# Register v0.1.1 platform wheel + RealtimeMixer live voice control verification suite
# (deferred registration handles any AE_ENABLED_MODULES order without touching root CMakeLists.txt).
function(_ae_register_v011_platform_audio_test)
  if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
     AND TARGET ae_audio AND TARGET ae_platform
     AND EXISTS "${AE_REPO_ROOT}/tests/audio/ae_v011_platform_audio_test.cpp"
     AND NOT TARGET ae_v011_platform_audio_test)
    add_executable(ae_v011_platform_audio_test "${AE_REPO_ROOT}/tests/audio/ae_v011_platform_audio_test.cpp")
    ae_apply_det_flags(ae_v011_platform_audio_test)
    if(NOT MSVC)
      target_compile_options(ae_v011_platform_audio_test PRIVATE -O3 -Wall -Wextra -Werror -Wno-unused-parameter)
    endif()
    target_link_libraries(ae_v011_platform_audio_test PRIVATE ae_audio ae_platform ae_core)
    add_test(NAME ae_v011_platform_audio_test COMMAND ae_v011_platform_audio_test)
  endif()
endfunction()

if(TARGET ae_platform)
  _ae_register_v011_platform_audio_test()
elseif(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT)
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_v011_platform_audio_test)
endif()

# Register v0.1.2 platform trackpad wheel + RealtimeMixer C3 smoother/LPF/reverb/laws/offset suite
# (deferred registration handles any AE_ENABLED_MODULES order without touching root CMakeLists.txt).
function(_ae_register_v012_platform_audio_test)
  if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
     AND TARGET ae_audio AND TARGET ae_platform
     AND EXISTS "${AE_REPO_ROOT}/tests/audio/ae_v012_platform_audio_test.cpp"
     AND NOT TARGET ae_v012_platform_audio_test)
    add_executable(ae_v012_platform_audio_test "${AE_REPO_ROOT}/tests/audio/ae_v012_platform_audio_test.cpp")
    ae_apply_det_flags(ae_v012_platform_audio_test)
    if(NOT MSVC)
      target_compile_options(ae_v012_platform_audio_test PRIVATE -O3 -Wall -Wextra -Werror -Wno-unused-parameter)
    endif()
    target_link_libraries(ae_v012_platform_audio_test PRIVATE ae_audio ae_platform ae_core)
    add_test(NAME ae_v012_platform_audio_test COMMAND ae_v012_platform_audio_test)
  endif()
endfunction()

if(TARGET ae_platform)
  _ae_register_v012_platform_audio_test()
elseif(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT)
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_v012_platform_audio_test)
endif()

# Register deterministic regression test (Physics + Anim + Audio/Device + World)
function(_ae_register_purity_lane2_test)
  if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
     AND TARGET ae_audio AND TARGET ae_audio_device AND TARGET ae_physics AND TARGET ae_anim AND TARGET ae_world
     AND EXISTS "${AE_REPO_ROOT}/tests/audio/ae_purity_lane2_test.cpp"
     AND NOT TARGET ae_purity_lane2_test)
    add_executable(ae_purity_lane2_test "${AE_REPO_ROOT}/tests/audio/ae_purity_lane2_test.cpp")
    ae_apply_det_flags(ae_purity_lane2_test)
    if(NOT MSVC)
      target_compile_options(ae_purity_lane2_test PRIVATE -O3 -Wall -Wextra -Werror -Wno-unused-parameter)
    endif()
    target_link_libraries(ae_purity_lane2_test PRIVATE ae_audio ae_audio_device ae_physics ae_anim ae_world ae_core)
    add_test(NAME ae_purity_lane2_test COMMAND ae_purity_lane2_test)
  endif()
endfunction()

if(TARGET ae_audio_device AND TARGET ae_physics AND TARGET ae_anim AND TARGET ae_world)
  _ae_register_purity_lane2_test()
elseif(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT)
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_purity_lane2_test)
endif()
