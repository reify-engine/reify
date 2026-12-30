# engine/modules/gfx/CMakeLists.txt — ae_gfx (ALIAS ae_e2_core)
if(APPLE)
  find_package(PNG REQUIRED)
  find_package(OpenSSL REQUIRED)
  find_library(APPLE_METAL_FRAMEWORK Metal REQUIRED)
  find_library(APPLE_FOUNDATION_FRAMEWORK Foundation REQUIRED)
  find_library(APPLE_QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)

  add_library(ae_gfx STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/t1_metal.mm"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/inspect_causal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/why_invisible.cpp"
  )
  set_target_properties(ae_gfx PROPERTIES
    OBJCXX_STANDARD 20
    OBJCXX_STANDARD_REQUIRED ON
    OBJCXX_EXTENSIONS OFF
  )
  target_include_directories(ae_gfx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  target_link_libraries(ae_gfx PUBLIC
    ae_core
    PNG::PNG
    OpenSSL::Crypto
    ${APPLE_METAL_FRAMEWORK}
    ${APPLE_FOUNDATION_FRAMEWORK}
    ${APPLE_QUARTZCORE_FRAMEWORK}
  )
  target_compile_options(ae_gfx PRIVATE
    -fobjc-arc -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter -Wno-missing-field-initializers
  )
  target_compile_features(ae_gfx PUBLIC cxx_std_23)
  target_compile_definitions(ae_gfx
    PUBLIC
      AE_HAS_GFX=1
      AE_HAS_METAL_T1=1
  )

  # Compatibility alias (P0-01)
  add_library(ae_e2_core ALIAS ae_gfx)

  # Register R4-B Metal T1 test & keep Vulkan-only root targets excluded on Apple without editing root CMakeLists.txt
  function(_ae_gfx_register_apple_r4b)
    foreach(_vk_only test_gfx_cpu ae_gfx_bench ae_w2_suite)
      if(TARGET ${_vk_only})
        set_target_properties(${_vk_only} PROPERTIES EXCLUDE_FROM_ALL TRUE)
      endif()
    endforeach()
    if(AE_BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/tests/r4_platform/register_r4b_tests.cmake")
      include("${CMAKE_SOURCE_DIR}/tests/r4_platform/register_r4b_tests.cmake")
    endif()
    if(AE_BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/tests/gfx/CMakeLists.txt")
      include("${CMAKE_SOURCE_DIR}/tests/gfx/CMakeLists.txt")
    endif()
    if(AE_BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/tests/gfx_geo/metal_tests.cmake")
      include("${CMAKE_SOURCE_DIR}/tests/gfx_geo/metal_tests.cmake")
    endif()
  endfunction()
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_gfx_register_apple_r4b)
  return()
endif()

ae_ensure_meshopt()

find_package(Vulkan REQUIRED)
find_package(PNG REQUIRED)
find_package(OpenSSL REQUIRED)
find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

set(_shader_dir "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/spv")
file(MAKE_DIRECTORY "${_spv_dir}")

set(_ae_gfx_shaders
  cull_instances.comp
  cull_pass2_prepare.comp
  mesh_hiz.task
  mesh_visbuf.mesh
  visbuf.frag
  hiz_build.comp
  visbuf_resolve.comp
  mesh_gbuf.task
  mesh_gbuf.mesh
  trad.vert
  gbuffer.frag
  deferred_light.comp
  debug_hiz_vis.comp
  hud_sdf.comp
  skin_dqs.comp
  skinned_pbr.vert
  skinned_pbr.frag
  t1_skin_dqs.comp
  t1_csm_shadow.vert
  t1_csm_shadow.frag
  t1_local_shadow.vert
  t1_local_shadow_cull.comp
  t1_local_shadow_prefix.comp
  t1_local_shadow_scatter.comp
  t1_raster.vert
  t1_raster.frag
  t1_shade_sscs.comp
  t1_ui_overlay.comp
  t1_scene_delta.comp
  t1_gpu_cull.comp
  t1_gpu_cull_prefix.comp
  t1_gpu_cull_scatter.comp
  t1_gpu_bucket_sort.comp
  t1_light_cluster.comp
  t1_ui_bin.comp
  t2_gpu_expand_count.comp
  t2_gpu_expand_prefix.comp
  t2_gpu_expand_write.comp
  t2_cull_instances.comp
  t2_cull_pass2_prepare.comp
  t2_visbuf.task
  t2_visbuf.mesh
  t2_visbuf.frag
  t2_visbuf_resolve.comp
  t3_rq_shadow.comp
  t3_shadow_filter.comp
  t3_gi_trace.comp
  t3_gi_temporal.comp
  t3_gi_atrous.comp
  t3_froxel_inject.comp
  t3_froxel_integrate.comp
  t3_shade_hdr.comp
  t3_translucent.vert
  t3_translucent.frag
  t3_taa_upscale.comp
  why_invisible_probe.vert
  why_invisible_probe.frag
  t1_shade_sweep.comp
  sweep_metrics_reduce.comp
  t1_translucent.vert
  t1_translucent.frag
  t1_wboit_resolve.comp
  t1_fxaa.comp
  t1_taa_resolve.comp
)

set(_spv_outputs "")
foreach(_s IN LISTS _ae_gfx_shaders)
  set(_src "${_shader_dir}/${_s}")
  set(_out "${_spv_dir}/${_s}.spv")
  add_custom_command(
    OUTPUT "${_out}"
    COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -o "${_out}" "${_src}"
    DEPENDS "${_src}" "${_shader_dir}/common.glsl" "${_shader_dir}/t1_common.glsl" "${_shader_dir}/t2_t3_common.glsl" "${_shader_dir}/t1_surf_eval.glsl"
    COMMENT "Compiling SPIR-V (Vulkan 1.3+): ${_s}"
  )
  list(APPEND _spv_outputs "${_out}")
endforeach()

# WBOIT variant of t1_translucent.frag
set(_wboit_out "${_spv_dir}/t1_translucent_wboit.frag.spv")
add_custom_command(
  OUTPUT "${_wboit_out}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -DT1_WBOIT=1 -o "${_wboit_out}" "${_shader_dir}/t1_translucent.frag"
  DEPENDS "${_shader_dir}/t1_translucent.frag" "${_shader_dir}/t1_common.glsl"
  COMMENT "Compiling SPIR-V (Vulkan 1.3+): t1_translucent_wboit.frag"
)
list(APPEND _spv_outputs "${_wboit_out}")

# Track R3-B: Identical shader sources compiled with -DAE_INSPECT=1 for zero-cost-when-OFF 6-channel inspection
set(_ae_gfx_inspect_shaders
  t1_raster.vert
  t1_raster.frag
  t1_shade_sscs.comp
  t1_ui_overlay.comp
  t2_visbuf.task
  t2_visbuf.frag
  t2_visbuf_resolve.comp
  t3_shade_hdr.comp
  t3_translucent.vert
  t3_translucent.frag
)
foreach(_s IN LISTS _ae_gfx_inspect_shaders)
  get_filename_component(_stem "${_s}" NAME_WE)
  get_filename_component(_ext  "${_s}" EXT)
  set(_src "${_shader_dir}/${_s}")
  set(_out "${_spv_dir}/${_stem}_inspect${_ext}.spv")
  add_custom_command(
    OUTPUT "${_out}"
    COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -DAE_INSPECT=1 -o "${_out}" "${_src}"
    DEPENDS "${_src}" "${_shader_dir}/common.glsl" "${_shader_dir}/t1_common.glsl" "${_shader_dir}/t2_t3_common.glsl" "${_shader_dir}/t1_surf_eval.glsl"
    COMMENT "Compiling SPIR-V Inspect (Vulkan 1.3+): ${_stem}_inspect${_ext}"
  )
  list(APPEND _spv_outputs "${_out}")
endforeach()

add_custom_target(ae_gfx_shaders DEPENDS ${_spv_outputs})

add_library(ae_gfx STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/rhi_vulkan.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/scene_meshopt.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/hot_reload.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sdf_hud.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_suballocator.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/t1_rhi.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/t1_renderer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/t2_visbuf.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/t3_hybrid_rt.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/inspect_causal.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/why_invisible.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/sweep_renderer.cpp"
)
add_dependencies(ae_gfx ae_gfx_shaders)
target_include_directories(ae_gfx PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ae_gfx PUBLIC
  ae_core
  Vulkan::Vulkan
  ae_meshopt
  shaderc
  PNG::PNG
  OpenSSL::Crypto
)
target_compile_options(ae_gfx PRIVATE
  -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
)
target_compile_features(ae_gfx PUBLIC cxx_std_23)
target_compile_definitions(ae_gfx
  PUBLIC
    AE_HAS_GFX=1
  INTERFACE
    $<BUILD_INTERFACE:AE_SHADER_SRC_DIR="${_shader_dir}">
    $<BUILD_INTERFACE:AE_SHADER_SPV_DIR="${_spv_dir}">
)

set_property(GLOBAL PROPERTY REIFY_GFX_SHADER_SRC_DIR "${_shader_dir}")
set_property(GLOBAL PROPERTY REIFY_GFX_SHADER_SPV_DIR "${_spv_dir}")

# Compatibility alias (P0-01)
add_library(ae_e2_core ALIAS ae_gfx)

# Register R1-B T1 Vulkan renderer tests when tests are enabled and companion modules are active
if(AE_BUILD_TESTS)
  add_executable(ae_c10_gpu_driven_50k_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ae_c10_gpu_driven_50k_test.cpp"
  )
  target_link_libraries(ae_c10_gpu_driven_50k_test PRIVATE ae_gfx OpenSSL::Crypto)
  target_compile_options(ae_c10_gpu_driven_50k_test PRIVATE -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter)
  add_test(NAME ae_c10_gpu_driven_50k_test COMMAND ae_c10_gpu_driven_50k_test)

  if(EXISTS "${CMAKE_SOURCE_DIR}/tests/gfx_geo/CMakeLists.txt")
    function(_ae_gfx_register_r1b_tests)
      if(TARGET ae_gfx AND TARGET ae_geo AND TARGET ae_anim AND TARGET ae_scene AND TARGET ae_ui)
        include("${CMAKE_SOURCE_DIR}/tests/gfx_geo/CMakeLists.txt")
      endif()
      if(TARGET ae_gfx AND EXISTS "${CMAKE_SOURCE_DIR}/tests/gfx/CMakeLists.txt")
        include("${CMAKE_SOURCE_DIR}/tests/gfx/CMakeLists.txt")
      endif()
    endfunction()
    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ae_gfx_register_r1b_tests)
  endif()
endif()
