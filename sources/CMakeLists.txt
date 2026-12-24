# Each source is its own target, so an application links only what it uses.
add_library(arucotrack_webcam STATIC webcam/webcam_source.cpp)
target_include_directories(arucotrack_webcam PUBLIC webcam PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack_webcam PUBLIC arucotrack::arucotrack
  PRIVATE opencv_core opencv_videoio)
arucotrack_target_defaults(arucotrack_webcam)

add_library(arucotrack_images STATIC images/image_folder_source.cpp)
target_include_directories(arucotrack_images PUBLIC images PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arucotrack_images PUBLIC arucotrack::arucotrack
  PRIVATE opencv_core opencv_imgcodecs)
arucotrack_target_defaults(arucotrack_images)
