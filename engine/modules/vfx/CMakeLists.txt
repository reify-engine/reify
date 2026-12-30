# engine/modules/vfx/CMakeLists.txt — Wave 4 C22 Independent Selective Module `ae_vfx`
# Zero coupling to games/; builds pure CPU deterministic SIMD kernel everywhere (x86_64 & Apple ARM64)
# and conditionally builds Vulkan GPU decal/WBOIT/soft-particle passes when `ae_gfx` (non-Apple) is active.

set(_ae_vfx_has_vk OFF)
set(_ae_vfx_has_metal OFF)
if(TARGET ae_gfx AND NOT APPLE)
  set(_ae_vfx_has_vk ON)
elseif(TARGET ae_gfx AND APPLE)
  set(_ae_vfx_has_metal ON)
endif()

set(_ae_vfx_srcs
  "${CMAKE_CURRENT_SOURCE_DIR}/src/vfx_sim.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/vfx_ribbon_decal.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/vfx_why.cpp"
)

if(_ae_vfx_has_metal)
  find_package(PNG REQUIRED)
  find_package(OpenSSL REQUIRED)
  find_library(AE_VFX_METAL_FRAMEWORK Metal REQUIRED)
  find_library(AE_VFX_FOUNDATION_FRAMEWORK Foundation REQUIRED)
  list(APPEND _ae_vfx_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/src/vfx_renderer_metal.mm"
  )
endif()

if(_ae_vfx_has_vk)
  find_package(Vulkan REQUIRED)
  find_package(PNG REQUIRED)
  find_package(OpenSSL REQUIRED)
  find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

  set(_vfx_shader_dir "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
  set(_vfx_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/spv")
  file(MAKE_DIRECTORY "${_vfx_spv_dir}")

  set(_ae_vfx_shaders
    vfx_decal.vert
    vfx_decal.frag
    vfx_particle.vert
    vfx_particle.frag
    vfx_ribbon.vert
    vfx_ribbon.frag
    vfx_wboit_comp.comp
  )
  set(_ae_vfx_inspect_shaders
    vfx_decal.frag
    vfx_particle.frag
    vfx_ribbon.frag
    vfx_wboit_comp.comp
  )

  set(_vfx_spv_outputs "")
  foreach(_s IN LISTS _ae_vfx_shaders)
    set(_src "${_vfx_shader_dir}/${_s}")
    set(_out "${_vfx_spv_dir}/${_s}.spv")
    add_custom_command(
      OUTPUT "${_out}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -o "${_out}" "${_src}"
      DEPENDS "${_src}" "${_vfx_shader_dir}/vfx_common.glsl"
      COMMENT "Compiling VFX SPIR-V (Vulkan 1.3): ${_s}"
    )
    list(APPEND _vfx_spv_outputs "${_out}")
  endforeach()

  foreach(_s IN LISTS _ae_vfx_inspect_shaders)
    get_filename_component(_stem "${_s}" NAME_WE)
    get_filename_component(_ext  "${_s}" EXT)
    set(_src "${_vfx_shader_dir}/${_s}")
    set(_out "${_vfx_spv_dir}/${_stem}_inspect${_ext}.spv")
    add_custom_command(
      OUTPUT "${_out}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -DAE_INSPECT=1 -o "${_out}" "${_src}"
      DEPENDS "${_src}" "${_vfx_shader_dir}/vfx_common.glsl"
      COMMENT "Compiling VFX Inspect SPIR-V (Vulkan 1.3): ${_stem}_inspect${_ext}"
    )
    list(APPEND _vfx_spv_outputs "${_out}")
  endforeach()

  add_custom_target(ae_vfx_shaders DEPENDS ${_vfx_spv_outputs})
  list(APPEND _ae_vfx_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/src/vfx_renderer_init.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/vfx_renderer.cpp"
  )
endif()

add_library(ae_vfx STATIC ${_ae_vfx_srcs})
ae_apply_det_flags(ae_vfx)
if(NOT MSVC)
  target_compile_options(ae_vfx PRIVATE -O3 -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
endif()

target_include_directories(ae_vfx PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ae_vfx PUBLIC ae_core)
target_compile_definitions(ae_vfx PUBLIC AE_HAS_VFX=1)

if(_ae_vfx_has_vk)
  add_dependencies(ae_vfx ae_vfx_shaders)
  target_link_libraries(ae_vfx PUBLIC ae_gfx Vulkan::Vulkan PNG::PNG OpenSSL::Crypto)
  target_compile_definitions(ae_vfx
    PUBLIC
      AE_VFX_HAS_VULKAN=1
    INTERFACE
      $<BUILD_INTERFACE:AE_VFX_SHADER_SPV_DIR="${_vfx_spv_dir}">
  )
  set_property(GLOBAL PROPERTY REIFY_VFX_SHADER_SPV_DIR "${_vfx_spv_dir}")
endif()

if(_ae_vfx_has_metal)
  set_target_properties(ae_vfx PROPERTIES
    OBJCXX_STANDARD 20
    OBJCXX_STANDARD_REQUIRED ON
    OBJCXX_EXTENSIONS OFF
  )
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/vfx_renderer_metal.mm" PROPERTIES
    COMPILE_OPTIONS "-fobjc-arc"
  )
  target_link_libraries(ae_vfx PUBLIC
    ae_gfx
    PNG::PNG
    OpenSSL::Crypto
    ${AE_VFX_METAL_FRAMEWORK}
    ${AE_VFX_FOUNDATION_FRAMEWORK}
  )
  target_compile_definitions(ae_vfx PUBLIC AE_VFX_HAS_METAL=1)
endif()

if(AE_BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/tests/vfx/ae_c22_vfx_test.cpp")
  add_executable(ae_c22_vfx_test "${CMAKE_SOURCE_DIR}/tests/vfx/ae_c22_vfx_test.cpp")
  ae_apply_det_flags(ae_c22_vfx_test)
  if(NOT MSVC)
    target_compile_options(ae_c22_vfx_test PRIVATE -O3 -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
  endif()
  target_link_libraries(ae_c22_vfx_test PRIVATE ae_vfx)
  set_target_properties(ae_c22_vfx_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_c22_vfx_test COMMAND ae_c22_vfx_test)
  set_tests_properties(ae_c22_vfx_test PROPERTIES RUN_SERIAL TRUE)
endif()

if(AE_BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/tests/vfx/ae_purity_vfx_test.cpp")
  add_executable(ae_purity_vfx_test "${CMAKE_SOURCE_DIR}/tests/vfx/ae_purity_vfx_test.cpp")
  ae_apply_det_flags(ae_purity_vfx_test)
  if(NOT MSVC)
    target_compile_options(ae_purity_vfx_test PRIVATE -O3 -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
  endif()
  target_link_libraries(ae_purity_vfx_test PRIVATE ae_vfx)
  set_target_properties(ae_purity_vfx_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
  add_test(NAME ae_purity_vfx_test COMMAND ae_purity_vfx_test)
  set_tests_properties(ae_purity_vfx_test PROPERTIES RUN_SERIAL TRUE)
endif()
