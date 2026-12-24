cmake_minimum_required(VERSION 3.21)
project(arucotrack VERSION 0.1.0 LANGUAGES CXX)

option(ARUCOTRACK_BUILD_APPS "Build the webcam and image sources and example apps" ${PROJECT_IS_TOP_LEVEL})
option(ARUCOTRACK_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 4.7 is the first release with ArucoDetector in the main objdetect module.
find_package(OpenCV 4.7 REQUIRED COMPONENTS core imgproc calib3d objdetect)

function(arucotrack_target_defaults target)
  target_compile_features(${target} PUBLIC cxx_std_17)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

# Core library: no camera or GUI code, and no OpenCV types in its headers.
add_library(arucotrack STATIC
  src/camera_model.cpp
  src/dictionary.cpp
  src/tracker.cpp)
add_library(arucotrack::arucotrack ALIAS arucotrack)
target_include_directories(arucotrack
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack PRIVATE
  opencv_core opencv_imgproc opencv_calib3d opencv_objdetect)
arucotrack_target_defaults(arucotrack)

if(ARUCOTRACK_BUILD_APPS)
  find_package(OpenCV 4.7 REQUIRED COMPONENTS
    core imgproc calib3d objdetect imgcodecs videoio highgui)
endif()
add_subdirectory(sources)
if(ARUCOTRACK_BUILD_APPS)
  add_subdirectory(apps)
endif()

if(ARUCOTRACK_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
