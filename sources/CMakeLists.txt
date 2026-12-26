# Each source is its own target, so an application links only what it uses. Its header is
# included by file name, from its folder here and from include/arucotrack/<name> once installed.
function(arucotrack_source name)
  add_library(arucotrack_${name} STATIC ${ARGN})
  add_library(arucotrack::${name} ALIAS arucotrack_${name})
  set_target_properties(arucotrack_${name} PROPERTIES EXPORT_NAME ${name})
  target_include_directories(arucotrack_${name} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/${name}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/arucotrack/${name}>)
  target_link_libraries(arucotrack_${name} PUBLIC arucotrack::arucotrack)
  arucotrack_target_defaults(arucotrack_${name})
endfunction()

arucotrack_source(optitrack optitrack/optitrack_camera_model.cpp optitrack/mcal_file.cpp)

if(NOT ARUCOTRACK_BUILD_APPS)
  return()
endif()

arucotrack_source(webcam webcam/webcam_source.cpp)
target_include_directories(arucotrack_webcam PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack_webcam PRIVATE opencv_core opencv_videoio)
if(APPLE)
  enable_language(OBJCXX)
  target_sources(arucotrack_webcam PRIVATE webcam/camera_permission_macos.mm)
  set_source_files_properties(webcam/camera_permission_macos.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
  target_link_libraries(arucotrack_webcam PRIVATE "-framework AVFoundation" "-framework Foundation")
endif()

arucotrack_source(images images/image_folder_source.cpp)
target_include_directories(arucotrack_images PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack_images PRIVATE opencv_core opencv_imgcodecs)

arucotrack_source(video video/video_file_source.cpp)
target_include_directories(arucotrack_video PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack_video PRIVATE opencv_core opencv_videoio)
