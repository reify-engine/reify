# engine/modules/core/CMakeLists.txt — ae_core
find_package(Threads REQUIRED)
add_library(ae_core STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/det_math.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/hash.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/arena.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/diagnostics.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/canonical_timeline.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/thread_pool.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/cow_arena.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/abi/rules_v2_adapter.cpp"
)
target_include_directories(ae_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
ae_apply_det_flags(ae_core)
target_link_libraries(ae_core PUBLIC Threads::Threads)
if(NOT WIN32)
  target_link_libraries(ae_core PUBLIC ${CMAKE_DL_LIBS})
endif()
target_compile_definitions(ae_core PUBLIC AE_HAS_CORE=1 AE_ABI_V2=1 AE_ABI_V3=1)

if(AE_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/e5_verify/test_abi_v3_c23.c")
  add_executable(test_abi_v3_c23 "${AE_REPO_ROOT}/tests/e5_verify/test_abi_v3_c23.c")
  if(NOT MSVC)
    target_compile_options(test_abi_v3_c23 PRIVATE -std=c2x -Wall -Wextra -Werror -Wpadded)
  endif()
  target_include_directories(test_abi_v3_c23 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  add_test(NAME test_abi_v3_c23 COMMAND test_abi_v3_c23)

  add_executable(test_abi_v3_cpp23 "${AE_REPO_ROOT}/tests/e5_verify/test_abi_v3_cpp23.cpp")
  target_compile_features(test_abi_v3_cpp23 PRIVATE cxx_std_23)
  if(NOT MSVC)
    target_compile_options(test_abi_v3_cpp23 PRIVATE -Wall -Wextra -Werror -Wpadded)
  endif()
  target_include_directories(test_abi_v3_cpp23 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  add_test(NAME test_abi_v3_cpp23 COMMAND test_abi_v3_cpp23)
endif()
