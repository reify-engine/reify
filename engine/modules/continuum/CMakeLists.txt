# engine/modules/continuum/CMakeLists.txt — Selective optional module `ae_continuum`
# Unified Morton 8x8x8 sparse active brick substrate (`ae::continuum`),
# surgical watertight fracture & Dual Contouring (`ae::continuum::matter`),
# and scriptless KCL multiphysics conservation field (`ae::continuum::field`).
# 100% pure C++23 with ZERO external dependencies and ZERO libm transcendental calls.

find_package(Threads REQUIRED)

add_library(ae_continuum STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/brick_grid.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/matter_cleave.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/elemental_field.cpp"
)

ae_apply_det_flags(ae_continuum)
if(NOT MSVC)
  target_compile_options(ae_continuum PRIVATE -Werror -Wno-unused-parameter -Wno-missing-field-initializers)
endif()

target_include_directories(ae_continuum PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ae_continuum PUBLIC ae_core Threads::Threads)
target_compile_definitions(ae_continuum PUBLIC AE_HAS_CONTINUUM=1)
