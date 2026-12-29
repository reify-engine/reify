cmake_minimum_required(VERSION 3.24)
project(reify_macos_metal_minimal LANGUAGES CXX)

if(NOT APPLE)
  message(FATAL_ERROR "examples/macos_metal_minimal targets macOS (Apple Silicon Metal).")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Point -DCMAKE_PREFIX_PATH at your installed Reify SDK prefix (e.g. /opt/reify-sdk)
find_package(Reify 0.1 CONFIG REQUIRED COMPONENTS core platform gfx ui audio audio_device session)

add_executable(macos_metal_minimal main.cpp)
target_link_libraries(macos_metal_minimal PRIVATE
  Reify::core
  Reify::platform
  Reify::gfx
  Reify::ui
  Reify::audio
  Reify::audio_device
  Reify::session
)
target_compile_options(macos_metal_minimal PRIVATE -Wall -Wextra -Werror)
