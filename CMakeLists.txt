cmake_minimum_required(VERSION 3.21)
project(arucotrack VERSION 0.1.0 LANGUAGES CXX)

option(ARUCOTRACK_BUILD_APPS "Build the webcam and image sources and example apps" ${PROJECT_IS_TOP_LEVEL})
option(ARUCOTRACK_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(ARUCOTRACK_INSTALL "Add install rules and a CMake package" ${PROJECT_IS_TOP_LEVEL})
option(ARUCOTRACK_SANITIZE "Build with AddressSanitizer (and UBSan with GCC or Clang) to find memory errors" OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
include(GNUInstallDirs)

# 4.7 is the first release with ArucoDetector in the main objdetect module.
find_package(OpenCV 4.7 REQUIRED COMPONENTS core imgproc calib3d objdetect)

function(arucotrack_target_defaults target)
  target_compile_features(${target} PUBLIC cxx_std_17)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  if(ARUCOTRACK_SANITIZE)
    get_target_property(type ${target} TYPE)
    if(MSVC)
      # MSVC links the sanitizer's runtime by itself, but not with incremental linking. Debug
      # information lets its reports name files and lines.
      target_compile_options(${target} PRIVATE /fsanitize=address /Zi)
      if(type STREQUAL "EXECUTABLE")
        target_link_options(${target} PRIVATE /INCREMENTAL:NO /DEBUG)
      endif()
    else()
      target_compile_options(${target} PRIVATE
        -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
      if(type STREQUAL "EXECUTABLE")
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
      endif()
    endif()
  endif()
endfunction()

# Core library: no camera or GUI code, and no OpenCV types in its headers.
add_library(arucotrack STATIC
  src/align_marker.cpp src/body_file.cpp
  src/camera_model.cpp
  src/dictionary.cpp
  src/refine_pose.cpp
  src/smoothing.cpp
  src/tracker.cpp)
add_library(arucotrack::arucotrack ALIAS arucotrack)
target_include_directories(arucotrack
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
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

# `cmake --install` writes the libraries, their headers and a package for
# find_package(arucotrack); the apps are not installed. Each source's header goes in a folder
# of its own, so it is included by file name, as it is here.
if(ARUCOTRACK_INSTALL)
  include(CMakePackageConfigHelpers)
  set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/arucotrack)
  set(libraries arucotrack arucotrack_optitrack)
  set(opencv_components core imgproc calib3d objdetect)
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(FILES sources/optitrack/optitrack_camera_model.h
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/arucotrack/optitrack)
  # The frame sources are built only with the apps.
  if(ARUCOTRACK_BUILD_APPS)
    list(APPEND libraries arucotrack_webcam arucotrack_images arucotrack_video)
    list(APPEND opencv_components imgcodecs videoio)
    install(FILES sources/webcam/webcam_source.h
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/arucotrack/webcam)
    install(FILES sources/images/image_folder_source.h
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/arucotrack/images)
    install(FILES sources/video/video_file_source.h
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/arucotrack/video)
  endif()
  # So that Debug and Release builds can be installed to the same prefix.
  set_target_properties(${libraries} PROPERTIES DEBUG_POSTFIX d)
  install(TARGETS ${libraries} EXPORT arucotrackTargets)
  install(EXPORT arucotrackTargets NAMESPACE arucotrack:: DESTINATION ${package_dir})

  list(JOIN opencv_components " " ARUCOTRACK_OPENCV_COMPONENTS)
  configure_package_config_file(cmake/arucotrackConfig.cmake.in
    ${PROJECT_BINARY_DIR}/arucotrackConfig.cmake INSTALL_DESTINATION ${package_dir})
  # Before 1.0, any minor version may change the interface.
  write_basic_package_version_file(${PROJECT_BINARY_DIR}/arucotrackConfigVersion.cmake
    COMPATIBILITY SameMinorVersion)
  install(FILES
    ${PROJECT_BINARY_DIR}/arucotrackConfig.cmake
    ${PROJECT_BINARY_DIR}/arucotrackConfigVersion.cmake
    DESTINATION ${package_dir})
endif()
