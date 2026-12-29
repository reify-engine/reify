# engine/modules/ui/CMakeLists.txt — ae_ui (Deterministic UTF-8 Hangul SDF/MSDF Atlas + Minimal 2D UI Core)
# Supports both standalone CMake builds and add_subdirectory() from cmake/ae_factory.cmake.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(ae_ui_standalone LANGUAGES CXX)
endif()

add_library(ae_ui STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ksx1001.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/font_atlas.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/layout.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/input_ui.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ui_qa.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/frame_bridge.cpp"
)

target_include_directories(ae_ui PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(COMMAND ae_apply_det_flags)
  ae_apply_det_flags(ae_ui)
  target_compile_options(ae_ui PRIVATE -Werror)
else()
  target_compile_features(ae_ui PUBLIC cxx_std_23)
  if(MSVC)
    target_compile_options(ae_ui PRIVATE /fp:precise /W4 /WX /utf-8)
  else()
    target_compile_options(ae_ui PRIVATE
      -ffp-contract=off
      -fno-fast-math
      -fno-associative-math
      -fno-reciprocal-math
      -fno-unsafe-math-optimizations
      -ffunction-sections
      -fdata-sections
      -Wall -Wextra -Werror
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
      target_compile_options(ae_ui PRIVATE -msse4.2 -mavx2 -mno-fma)
    endif()
  endif()
endif()

if(TARGET ae_core)
  target_link_libraries(ae_ui PUBLIC ae_core)
endif()

target_compile_definitions(ae_ui PUBLIC AE_HAS_UI=1)
