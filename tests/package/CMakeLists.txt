# Builds against an installed arucotrack, as another project would; not part of the main build.
# CI configures it with -DCMAKE_PREFIX_PATH=<install prefix> after `cmake --install`.
cmake_minimum_required(VERSION 3.21)
project(arucotrack_package_test LANGUAGES CXX)

find_package(arucotrack 0.1 REQUIRED)

add_executable(package_test main.cpp)
target_link_libraries(package_test PRIVATE
  arucotrack::arucotrack arucotrack::optitrack arucotrack::webcam arucotrack::images
  arucotrack::video)
