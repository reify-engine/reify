# engine/modules/scene/CMakeLists.txt — ae_scene (DEPENDS core geo anim; zero Vulkan dependency)
find_package(Threads REQUIRED)

add_library(ae_scene STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ground_field.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/skinned_actor.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/frame_packet.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/renderer_bridge.cpp"
)
ae_apply_det_flags(ae_scene)
target_compile_options(ae_scene PRIVATE -Werror)
target_include_directories(ae_scene PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ae_scene PUBLIC
  ae_core
  ae_geo
  ae_anim
  Threads::Threads
)
target_compile_definitions(ae_scene PUBLIC AE_HAS_SCENE=1)

if(AE_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL AE_REPO_ROOT
   AND EXISTS "${AE_REPO_ROOT}/tests/scene/test_scene_r0_bridges.cpp")
  add_executable(test_scene_r0_bridges "${AE_REPO_ROOT}/tests/scene/test_scene_r0_bridges.cpp")
  ae_apply_det_flags(test_scene_r0_bridges)
  target_compile_options(test_scene_r0_bridges PRIVATE -Werror)
  target_link_libraries(test_scene_r0_bridges PRIVATE ae_scene)
  add_test(NAME test_scene_r0_bridges COMMAND test_scene_r0_bridges)
endif()
