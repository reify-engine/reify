# tests/r4_platform/register_r4a_tests.cmake
# Track R4-A permanent cross-ISA (ARM64 vs x86_64) Zone A & Zone B Physics ON verification targets.
# Strictly gated on instantiated targets (zero bloat; zero edits to root CMakeLists.txt).

if(NOT AE_BUILD_TESTS)
  return()
endif()

if(TARGET ae_physics AND TARGET ae_geo AND NOT TARGET ae_r4a_physics_tick_parity)
  add_executable(ae_r4a_physics_tick_parity
    "${AE_REPO_ROOT}/tests/r4_platform/ae_r4a_physics_tick_parity.cpp"
  )
  ae_apply_det_flags(ae_r4a_physics_tick_parity)
  if(NOT MSVC)
    target_compile_options(ae_r4a_physics_tick_parity PRIVATE -Werror)
  endif()
  target_link_libraries(ae_r4a_physics_tick_parity PRIVATE ae_physics ae_geo)
  add_test(NAME ae_r4a_physics_tick_parity COMMAND ae_r4a_physics_tick_parity)
endif()

if(TARGET ae_session AND TARGET ae_scene AND TARGET ae_audio_device AND NOT TARGET ae_r4a_cross_isa_zone_a_test)
  add_executable(ae_r4a_cross_isa_zone_a_test
    "${AE_REPO_ROOT}/tests/r4_platform/ae_r4a_cross_isa_zone_a_test.cpp"
  )
  ae_apply_det_flags(ae_r4a_cross_isa_zone_a_test)
  if(NOT MSVC)
    target_compile_options(ae_r4a_cross_isa_zone_a_test PRIVATE -Werror)
  endif()
  target_link_libraries(ae_r4a_cross_isa_zone_a_test PRIVATE ae_session ae_scene ae_audio_device)
  if(TARGET game_r1a_runtime)
    add_dependencies(ae_r4a_cross_isa_zone_a_test game_r1a_runtime)
    add_test(NAME ae_r4a_cross_isa_zone_a_test
      COMMAND ae_r4a_cross_isa_zone_a_test --plugin "$<TARGET_FILE:game_r1a_runtime>"
    )
  else()
    add_test(NAME ae_r4a_cross_isa_zone_a_test COMMAND ae_r4a_cross_isa_zone_a_test)
  endif()
endif()
