# engine/modules/world/CMakeLists.txt — ae_world
find_package(Threads REQUIRED)

add_library(ae_world STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/world/world_gen.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/world/aepak.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/world/streamer.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/world/spatial_index.cpp"
)
target_include_directories(ae_world PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ae_world PUBLIC ae_core Threads::Threads)
target_compile_options(ae_world PRIVATE
  -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter
)
target_compile_features(ae_world PUBLIC cxx_std_23)
target_compile_definitions(ae_world PUBLIC AE_HAS_WORLD=1)
