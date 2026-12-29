# engine/modules/geo/CMakeLists.txt — ae_geo
find_package(Threads REQUIRED)
ae_ensure_meshopt()
ae_ensure_xatlas()
ae_ensure_fastgltf()
ae_ensure_stb(_ae_stb_inc)

add_library(ae_geo STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/geo_op.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/surf_program.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/bc7_encoder.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sdf_graph.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/dual_contour.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/manifold_retopo.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/uv_pbr.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/rigging.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/qa_gate.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/glb_export.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/gltf_importer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ktx2_loader.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/gltf_anim_player.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/content_asset_cache.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/png_loader.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_renderer.cpp"
)
target_include_directories(ae_geo PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(ae_geo SYSTEM PUBLIC
  "${_ae_stb_inc}"
)
target_link_libraries(ae_geo PUBLIC
  ae_core
  ae_meshopt
  ae_xatlas
  ae_fastgltf
  Threads::Threads
)
target_compile_options(ae_geo PRIVATE
  -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter -Wno-missing-field-initializers
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND NOT MSVC)
  target_compile_options(ae_geo PRIVATE -mno-fma)
endif()
target_compile_features(ae_geo PUBLIC cxx_std_23)
target_compile_definitions(ae_geo PUBLIC AE_HAS_GEO=1 AE_HAS_FASTGLTF=1)

if(AE_BUILD_TESTS AND EXISTS "${AE_REPO_ROOT}/tests/geo/test_gltf_importer.cpp" AND NOT TARGET ae_r1c_gltf_importer_test)
  add_executable(ae_r1c_gltf_importer_test "${AE_REPO_ROOT}/tests/geo/test_gltf_importer.cpp")
  ae_apply_det_flags(ae_r1c_gltf_importer_test)
  if(NOT MSVC)
    target_compile_options(ae_r1c_gltf_importer_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_r1c_gltf_importer_test PRIVATE ae_geo)
  add_test(NAME ae_r1c_gltf_importer_test COMMAND ae_r1c_gltf_importer_test)
endif()

if(AE_BUILD_TESTS AND TARGET ae_physics AND EXISTS "${AE_REPO_ROOT}/tests/physics/test_physics_mesh.cpp" AND NOT TARGET ae_r1c_physics_mesh_test)
  add_executable(ae_r1c_physics_mesh_test "${AE_REPO_ROOT}/tests/physics/test_physics_mesh.cpp")
  ae_apply_det_flags(ae_r1c_physics_mesh_test)
  if(NOT MSVC)
    target_compile_options(ae_r1c_physics_mesh_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_r1c_physics_mesh_test PRIVATE ae_physics ae_geo)
  add_test(NAME ae_r1c_physics_mesh_test COMMAND ae_r1c_physics_mesh_test)
endif()

if(AE_BUILD_TESTS AND EXISTS "${AE_REPO_ROOT}/tests/gfx_geo/ae_c18_geo_op_test.cpp" AND NOT TARGET ae_c18_geo_op_test)
  add_executable(ae_c18_geo_op_test "${AE_REPO_ROOT}/tests/gfx_geo/ae_c18_geo_op_test.cpp")
  ae_apply_det_flags(ae_c18_geo_op_test)
  if(NOT MSVC)
    target_compile_options(ae_c18_geo_op_test PRIVATE -O3 -Werror)
  endif()
  target_link_libraries(ae_c18_geo_op_test PRIVATE ae_geo)
  add_test(NAME ae_c18_geo_op_test COMMAND ae_c18_geo_op_test)
  set_tests_properties(ae_c18_geo_op_test PROPERTIES RUN_SERIAL TRUE)
endif()

if(AE_BUILD_TESTS AND EXISTS "${AE_REPO_ROOT}/tests/geo/ae_purity_lane3_test.cpp" AND NOT TARGET ae_purity_lane3_test)
  add_executable(ae_purity_lane3_test "${AE_REPO_ROOT}/tests/geo/ae_purity_lane3_test.cpp")
  ae_apply_det_flags(ae_purity_lane3_test)
  if(NOT MSVC)
    target_compile_options(ae_purity_lane3_test PRIVATE -O3 -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
  endif()
  target_link_libraries(ae_purity_lane3_test PRIVATE ae_geo)
  add_test(NAME ae_purity_lane3_test COMMAND ae_purity_lane3_test)
  set_tests_properties(ae_purity_lane3_test PROPERTIES RUN_SERIAL TRUE)
endif()

if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/tests/r2_runtime/register_r2a_tests.cmake")
  include("${AE_REPO_ROOT}/tests/r2_runtime/register_r2a_tests.cmake")
endif()

if(DEFINED AE_REPO_ROOT AND EXISTS "${AE_REPO_ROOT}/tests/r4_platform/register_r4a_tests.cmake")
  include("${AE_REPO_ROOT}/tests/r4_platform/register_r4a_tests.cmake")
endif()
