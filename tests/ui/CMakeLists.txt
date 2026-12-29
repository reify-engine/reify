# tests/ui/CMakeLists.txt — Standalone & Integrated Test Harness for ae_ui
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(ae_ui_tests_standalone LANGUAGES CXX)
endif()

if(NOT TARGET ae_ui)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../engine/modules/ui" "${CMAKE_BINARY_DIR}/_ae_ui")
endif()

add_executable(ae_ui_tests
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ui_hangul.cpp"
)

target_link_libraries(ae_ui_tests PRIVATE ae_ui)
target_compile_features(ae_ui_tests PRIVATE cxx_std_23)

if(MSVC)
  target_compile_options(ae_ui_tests PRIVATE /fp:precise /W4 /WX /utf-8)
else()
  target_compile_options(ae_ui_tests PRIVATE
    -ffp-contract=off
    -fno-fast-math
    -fno-associative-math
    -fno-reciprocal-math
    -fno-unsafe-math-optimizations
    -Wall -Wextra -Werror
  )
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(ae_ui_tests PRIVATE -msse4.2 -mavx2 -mno-fma)
  endif()
endif()
