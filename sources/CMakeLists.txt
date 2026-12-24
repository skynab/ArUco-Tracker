# Each source is its own target, so an application links only what it uses.
add_library(arucotrack_optitrack STATIC optitrack/optitrack_camera_model.cpp)
target_include_directories(arucotrack_optitrack PUBLIC optitrack)
target_link_libraries(arucotrack_optitrack PUBLIC arucotrack::arucotrack)
arucotrack_target_defaults(arucotrack_optitrack)

if(NOT ARUCOTRACK_BUILD_APPS)
  return()
endif()

add_library(arucotrack_webcam STATIC webcam/webcam_source.cpp)
target_include_directories(arucotrack_webcam PUBLIC webcam PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack_webcam PUBLIC arucotrack::arucotrack
  PRIVATE opencv_core opencv_videoio)
arucotrack_target_defaults(arucotrack_webcam)
if(APPLE)
  enable_language(OBJCXX)
  target_sources(arucotrack_webcam PRIVATE webcam/camera_permission_macos.mm)
  set_source_files_properties(webcam/camera_permission_macos.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
  target_link_libraries(arucotrack_webcam PRIVATE "-framework AVFoundation" "-framework Foundation")
endif()

add_library(arucotrack_images STATIC images/image_folder_source.cpp)
target_include_directories(arucotrack_images PUBLIC images PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack_images PUBLIC arucotrack::arucotrack
  PRIVATE opencv_core opencv_imgcodecs)
arucotrack_target_defaults(arucotrack_images)
