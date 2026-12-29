# engine/modules/platform/CMakeLists.txt — ae_platform (SDL3 window, input, IME, surface extraction; ZERO SDL_GPU)
ae_ensure_sdl3()

set(_ae_platform_sources
  "${CMAKE_CURRENT_SOURCE_DIR}/src/window.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/action_map.cpp"
)
if(APPLE)
  list(APPEND _ae_platform_sources "${CMAKE_CURRENT_SOURCE_DIR}/src/quiet_mac.mm")
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/quiet_mac.mm"
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
  )
endif()

add_library(ae_platform STATIC ${_ae_platform_sources})
target_include_directories(ae_platform PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ae_platform
  PUBLIC  ae_core
  PRIVATE SDL3::SDL3-static
)
if(APPLE)
  target_link_libraries(ae_platform PRIVATE "-framework AppKit" "-framework QuartzCore" "-framework Foundation")
endif()

if(COMMAND ae_apply_det_flags)
  ae_apply_det_flags(ae_platform)
  if(NOT MSVC)
    target_compile_options(ae_platform PRIVATE -Werror)
  endif()
else()
  target_compile_features(ae_platform PUBLIC cxx_std_23)
  if(NOT MSVC)
    target_compile_options(ae_platform PRIVATE -Wall -Wextra -Werror)
  endif()
endif()

target_compile_definitions(ae_platform PUBLIC AE_HAS_PLATFORM=1)

function(_ae_purity_platform_maybe_link_ui)
  if(TARGET ae_purity_platform_test AND TARGET ae_ui)
    target_link_libraries(ae_purity_platform_test PRIVATE ae_ui)
    target_compile_definitions(ae_purity_platform_test PRIVATE AE_HAS_UI=1)
  endif()
endfunction()

if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT
   AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/platform/ae_purity_platform_test.cpp")
  add_executable(ae_purity_platform_test "${AE_REPO_ROOT}/tests/platform/ae_purity_platform_test.cpp")
  ae_apply_det_flags(ae_purity_platform_test)
  target_link_libraries(ae_purity_platform_test PRIVATE ae_platform ae_core)
  add_test(NAME ae_purity_platform_test COMMAND ae_purity_platform_test)
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_purity_platform_maybe_link_ui)
endif()
