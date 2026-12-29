cmake_minimum_required(VERSION 3.24)

find_package(Vulkan QUIET)
find_package(Threads REQUIRED)
find_program(AE_GLSLANG_VALIDATOR glslangValidator)

if(NOT Vulkan_FOUND OR NOT AE_GLSLANG_VALIDATOR)
  message(STATUS "ae_rt_gfx: Vulkan or glslangValidator not found; skipping RTGI renderer module on this host.")
  return()
endif()

set(RT_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders")
set(RT_SPIRV_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv")
file(MAKE_DIRECTORY "${RT_SPIRV_DIR}")

set(RT_SHADER_SOURCES
  rt_gbuffer.comp
  rt_gi_trace.comp
  temporal_gi.comp
  atrous_denoise.comp
  rt_shade_vol.comp
  taa_resolve.comp
  bloom_extract.comp
  bloom_kawase.comp
  tonemap_post.comp
)

set(RT_SHADER_INCLUDES
  "${RT_SHADER_DIR}/common.glsl"
  "${RT_SHADER_DIR}/materials.glsl"
)

set(RT_SPIRV_OUTPUTS "")
foreach(SH ${RT_SHADER_SOURCES})
  set(SRC "${RT_SHADER_DIR}/${SH}")
  set(OUT "${RT_SPIRV_DIR}/${SH}.spv")
  add_custom_command(
    OUTPUT "${OUT}"
    COMMAND "${AE_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 "-I${RT_SHADER_DIR}" "${SRC}" -o "${OUT}"
    DEPENDS "${SRC}" ${RT_SHADER_INCLUDES}
    COMMENT "Compiling SPIR-V: ${SH}"
    VERBATIM
  )
  list(APPEND RT_SPIRV_OUTPUTS "${OUT}")
endforeach()

add_custom_target(ae_rt_gfx_shaders ALL DEPENDS ${RT_SPIRV_OUTPUTS})

add_library(ae_rt_gfx STATIC
  src/arch_mesh_builder.cpp
  src/visual_metrics.cpp
  src/vk_context.cpp
  src/renderer.cpp
)

add_dependencies(ae_rt_gfx ae_rt_gfx_shaders)

target_compile_features(ae_rt_gfx PUBLIC cxx_std_23)
target_include_directories(ae_rt_gfx
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/engine/third_party/stb"
)
target_compile_definitions(ae_rt_gfx
  INTERFACE
    $<BUILD_INTERFACE:AE_RT_GFX_SHADER_DIR="${RT_SPIRV_DIR}">
)
target_compile_options(ae_rt_gfx PRIVATE
  -O3 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
)
target_link_libraries(ae_rt_gfx PUBLIC Vulkan::Vulkan Threads::Threads)

set_property(GLOBAL PROPERTY REIFY_RT_GFX_SPIRV_DIR "${RT_SPIRV_DIR}")

if(AE_BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/tests/rt_gfx/ae_purity_rt_gfx_test.cpp" AND NOT TARGET ae_purity_rt_gfx_test)
  add_executable(ae_purity_rt_gfx_test "${CMAKE_SOURCE_DIR}/tests/rt_gfx/ae_purity_rt_gfx_test.cpp")
  target_compile_features(ae_purity_rt_gfx_test PRIVATE cxx_std_23)
  target_compile_options(ae_purity_rt_gfx_test PRIVATE
    -O3 -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter -Wno-missing-field-initializers
  )
  target_link_libraries(ae_purity_rt_gfx_test PRIVATE ae_rt_gfx)
  add_test(NAME ae_purity_rt_gfx_test COMMAND ae_purity_rt_gfx_test)
  set_tests_properties(ae_purity_rt_gfx_test PROPERTIES RUN_SERIAL TRUE)
endif()
