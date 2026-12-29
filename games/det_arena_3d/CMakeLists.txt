cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED AE_REPO_ROOT)
  project(det_arena_3d LANGUAGES C CXX)
  set(CMAKE_CXX_STANDARD 23)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/ae_factory.cmake")
endif()

ae_game(
  NAME det_arena_3d
  MODULES core sim physics
  SOURCES main.cpp
)
