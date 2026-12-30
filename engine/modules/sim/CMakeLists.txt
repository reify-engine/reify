# engine/modules/sim/CMakeLists.txt — ae_sim
find_package(Threads REQUIRED)
add_library(ae_sim STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/snapshot.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/parallel_worlds.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/v3_branch_pool.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/spatial.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sim/state_explorer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/chrono.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/eikonal_crowd.cpp"
)
target_include_directories(ae_sim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ae_sim PUBLIC ae_core Threads::Threads)
ae_apply_det_flags(ae_sim)
target_compile_definitions(ae_sim PUBLIC AE_HAS_SIM=1)

if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/core/ae_c07_cow_merkle_test.cpp")
  add_executable(ae_c07_cow_merkle_test "${AE_REPO_ROOT}/tests/core/ae_c07_cow_merkle_test.cpp")
  ae_apply_det_flags(ae_c07_cow_merkle_test)
  if(NOT MSVC)
    target_compile_options(ae_c07_cow_merkle_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_c07_cow_merkle_test PRIVATE ae_sim ae_core)
  add_test(NAME ae_c07_cow_merkle_test COMMAND ae_c07_cow_merkle_test)
  # Isolate CoW+Merkle throughput benchmark from L3 bandwidth contention during parallel ctest
  set_tests_properties(ae_c07_cow_merkle_test PROPERTIES RUN_SERIAL TRUE)
endif()

if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND TARGET ae_physics AND TARGET ae_sim
   AND EXISTS "${AE_REPO_ROOT}/tests/sim/ae_c08_physics_spatial_test.cpp"
   AND NOT TARGET ae_c08_physics_spatial_test)
  add_executable(ae_c08_physics_spatial_test "${AE_REPO_ROOT}/tests/sim/ae_c08_physics_spatial_test.cpp")
  ae_apply_det_flags(ae_c08_physics_spatial_test)
  if(NOT MSVC)
    target_compile_options(ae_c08_physics_spatial_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_c08_physics_spatial_test PRIVATE ae_physics ae_sim ae_core)
  add_test(NAME ae_c08_physics_spatial_test COMMAND ae_c08_physics_spatial_test)
  set_tests_properties(ae_c08_physics_spatial_test PROPERTIES RUN_SERIAL TRUE)
endif()

if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/sim/ae_v03_chrono_crowd_test.cpp")
  function(_ae_register_v03_chrono_crowd_test)
    if(TARGET ae_sim AND TARGET ae_core AND NOT TARGET ae_v03_chrono_crowd_test)
      add_executable(ae_v03_chrono_crowd_test "${AE_REPO_ROOT}/tests/sim/ae_v03_chrono_crowd_test.cpp")
      ae_apply_det_flags(ae_v03_chrono_crowd_test)
      if(NOT MSVC)
        target_compile_options(ae_v03_chrono_crowd_test PRIVATE -Werror)
      endif()
      target_link_libraries(ae_v03_chrono_crowd_test PRIVATE ae_sim ae_core)
      set_target_properties(ae_v03_chrono_crowd_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      )
      if(TARGET reify)
        target_compile_definitions(ae_v03_chrono_crowd_test PRIVATE AE_V03_CHRONO_CROWD_HAS_CLI=1)
        add_dependencies(ae_v03_chrono_crowd_test reify)
        add_test(NAME ae_v03_chrono_crowd_test
          COMMAND ae_v03_chrono_crowd_test "$<TARGET_FILE:reify>"
        )
      else()
        add_test(NAME ae_v03_chrono_crowd_test COMMAND ae_v03_chrono_crowd_test)
      endif()
      set_tests_properties(ae_v03_chrono_crowd_test PROPERTIES RUN_SERIAL TRUE)
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_v03_chrono_crowd_test)
endif()
