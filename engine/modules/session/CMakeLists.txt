# engine/modules/session/CMakeLists.txt — ae_session (ABI v3 fixed-step runtime, amend, WAL, atomic save, replay)
find_package(Threads REQUIRED)

add_library(ae_session STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/tail.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/save.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/stepper.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/recorder.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/input_fate.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/session.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/replay.cpp"
)
target_include_directories(ae_session PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ae_session PUBLIC ae_core Threads::Threads)
if(NOT WIN32)
  target_link_libraries(ae_session PUBLIC ${CMAKE_DL_LIBS})
endif()

if(COMMAND ae_apply_det_flags)
  ae_apply_det_flags(ae_session)
  if(NOT MSVC)
    target_compile_options(ae_session PRIVATE -Werror)
  endif()
else()
  target_compile_features(ae_session PUBLIC cxx_std_23)
  if(NOT MSVC)
    target_compile_options(ae_session PRIVATE -Wall -Wextra -Werror)
  endif()
endif()

target_compile_definitions(ae_session PUBLIC AE_HAS_SESSION=1)

if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/tests/r2_runtime/register_r2a_tests.cmake")
  include("${AE_REPO_ROOT}/tests/r2_runtime/register_r2a_tests.cmake")
endif()

if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/tests/r4_platform/register_r4a_tests.cmake")
  include("${AE_REPO_ROOT}/tests/r4_platform/register_r4a_tests.cmake")
endif()

if(AE_BUILD_TESTS AND TARGET ae_sim AND DEFINED AE_REPO_ROOT
   AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/core/ae_c06_simd_stepper_test.cpp")
  add_executable(ae_c06_simd_stepper_test "${AE_REPO_ROOT}/tests/core/ae_c06_simd_stepper_test.cpp")
  ae_apply_det_flags(ae_c06_simd_stepper_test)
  target_link_libraries(ae_c06_simd_stepper_test PRIVATE ae_session ae_sim ae_core)
  add_test(NAME ae_c06_simd_stepper_test COMMAND ae_c06_simd_stepper_test)
endif()

if(AE_BUILD_TESTS AND TARGET ae_sim AND DEFINED AE_REPO_ROOT
   AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/session/ae_purity_lane1_test.cpp")
  add_executable(ae_purity_lane1_test "${AE_REPO_ROOT}/tests/session/ae_purity_lane1_test.cpp")
  ae_apply_det_flags(ae_purity_lane1_test)
  target_link_libraries(ae_purity_lane1_test PRIVATE ae_session ae_sim ae_core)
  if(TARGET toy_rules)
    add_test(NAME ae_purity_lane1_test COMMAND ae_purity_lane1_test $<TARGET_FILE:toy_rules>)
  else()
    add_test(NAME ae_purity_lane1_test COMMAND ae_purity_lane1_test)
  endif()
endif()
