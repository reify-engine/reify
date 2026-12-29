# engine/modules/physics/CMakeLists.txt — ae_physics
ae_ensure_jolt()
ae_ensure_recast()

add_library(ae_physics STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/jolt_world.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/recast_nav.cpp"
)
target_include_directories(ae_physics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# Strict opaque-handle boundary: Jolt and Recast are linked PRIVATE so ZERO third-party headers
# or compile definitions leak into game translation units.
target_link_libraries(ae_physics
  PUBLIC ae_core
  PRIVATE Jolt Recast Detour DetourCrowd
)
ae_apply_det_flags(ae_physics)
if(NOT MSVC)
  target_compile_options(ae_physics PRIVATE -Werror)
endif()
target_compile_definitions(ae_physics PUBLIC AE_HAS_PHYSICS=1)

if(AE_BUILD_TESTS AND TARGET ae_geo AND EXISTS "${AE_REPO_ROOT}/tests/physics/test_physics_mesh.cpp" AND NOT TARGET ae_r1c_physics_mesh_test)
  add_executable(ae_r1c_physics_mesh_test "${AE_REPO_ROOT}/tests/physics/test_physics_mesh.cpp")
  ae_apply_det_flags(ae_r1c_physics_mesh_test)
  if(NOT MSVC)
    target_compile_options(ae_r1c_physics_mesh_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_r1c_physics_mesh_test PRIVATE ae_physics ae_geo)
  add_test(NAME ae_r1c_physics_mesh_test COMMAND ae_r1c_physics_mesh_test)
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

if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/tests/r4_platform/register_r4a_tests.cmake")
  include("${AE_REPO_ROOT}/tests/r4_platform/register_r4a_tests.cmake")
endif()
