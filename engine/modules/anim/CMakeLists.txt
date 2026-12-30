# engine/modules/anim/CMakeLists.txt — ae_anim (ALIAS ae_geo_anim with transitive ae_geo)
find_package(Threads REQUIRED)

add_library(ae_anim STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/anim_runtime.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kinematics.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/motion_kernel.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/motion_sheet.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/rig_bridge.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/viscera.cpp"
)
target_include_directories(ae_anim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ae_anim PUBLIC
  ae_core
  ae_geo
  Threads::Threads
)
target_compile_options(ae_anim PRIVATE
  -O3 -fno-fast-math -ffp-contract=off -fno-associative-math -fno-reciprocal-math -fno-unsafe-math-optimizations
  -Wall -Wextra -Werror -Wno-unused-parameter -Wno-missing-field-initializers
)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(ae_anim PRIVATE -fno-semantic-interposition)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  target_compile_options(ae_anim PRIVATE -msse4.2 -mavx2 -mno-fma)
endif()
target_compile_features(ae_anim PUBLIC cxx_std_23)
target_compile_definitions(ae_anim PUBLIC AE_HAS_ANIM=1)

# Compatibility alias (P0-01): transitively links ae_geo via ae_anim PUBLIC dependency
add_library(ae_geo_anim ALIAS ae_anim)

# Register C20 motion-physics verification suite whenever both ae_anim and ae_physics are active
# (handles any AE_ENABLED_MODULES ordering via deferred registration without touching root CMakeLists.txt).
function(_ae_register_c20_motion_physics_test)
  if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
     AND TARGET ae_anim AND TARGET ae_physics
     AND EXISTS "${AE_REPO_ROOT}/tests/anim/ae_c20_motion_physics_test.cpp"
     AND NOT TARGET ae_c20_motion_physics_test)
    add_executable(ae_c20_motion_physics_test "${AE_REPO_ROOT}/tests/anim/ae_c20_motion_physics_test.cpp")
    ae_apply_det_flags(ae_c20_motion_physics_test)
    if(NOT MSVC)
      target_compile_options(ae_c20_motion_physics_test PRIVATE -O3 -Werror)
    endif()
    target_link_libraries(ae_c20_motion_physics_test PRIVATE ae_anim ae_physics ae_core)
    add_test(NAME ae_c20_motion_physics_test
      COMMAND ae_c20_motion_physics_test --out-png "${CMAKE_BINARY_DIR}/motion_sheet.png"
    )
    set_tests_properties(ae_c20_motion_physics_test PROPERTIES RUN_SERIAL TRUE)
  endif()
endfunction()

if(TARGET ae_physics)
  _ae_register_c20_motion_physics_test()
elseif(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT)
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_register_c20_motion_physics_test)
endif()

# Register v0.1.4 pure mathematical kinematics verification suite whenever ae_anim is active
if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/anim/ae_v014_anim_kinematics_test.cpp"
   AND NOT TARGET ae_v014_anim_kinematics_test)
  add_executable(ae_v014_anim_kinematics_test "${AE_REPO_ROOT}/tests/anim/ae_v014_anim_kinematics_test.cpp")
  ae_apply_det_flags(ae_v014_anim_kinematics_test)
  if(NOT MSVC)
    target_compile_options(ae_v014_anim_kinematics_test PRIVATE -O3 -Werror)
  endif()
  target_link_libraries(ae_v014_anim_kinematics_test PRIVATE ae_anim ae_core)
  add_test(NAME ae_v014_anim_kinematics_test COMMAND ae_v014_anim_kinematics_test)
endif()

# Register v0.2 genre-neutral kinesthetic & viscera dynamics verification suite whenever ae_anim is active
if(AE_BUILD_TESTS AND DEFINED AE_REPO_ROOT AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/anim/ae_v02_viscera_test.cpp"
   AND NOT TARGET ae_v02_viscera_test)
  add_executable(ae_v02_viscera_test "${AE_REPO_ROOT}/tests/anim/ae_v02_viscera_test.cpp")
  ae_apply_det_flags(ae_v02_viscera_test)
  if(NOT MSVC)
    target_compile_options(ae_v02_viscera_test PRIVATE -O3 -Werror)
  endif()
  target_link_libraries(ae_v02_viscera_test PRIVATE ae_anim ae_core)
  add_test(NAME ae_v02_viscera_test COMMAND ae_v02_viscera_test)
endif()
