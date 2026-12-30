cmake_minimum_required(VERSION 3.24)
project(v3_playable_3d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Point -DCMAKE_PREFIX_PATH at your installed Reify 0.3.0 SDK prefix.
find_package(Reify 0.3.0 CONFIG REQUIRED COMPONENTS core sim physics continuum)

add_library(v3_playable_3d SHARED game.cpp)
ae_apply_det_flags(v3_playable_3d)
target_link_libraries(v3_playable_3d PRIVATE
  Reify::core
  Reify::sim
  Reify::physics
  Reify::continuum
)
target_compile_options(v3_playable_3d PRIVATE -Wall -Wextra -Werror)
set_target_properties(v3_playable_3d PROPERTIES
  PREFIX "lib"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
