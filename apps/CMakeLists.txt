foreach(app track_demo calibrate make_target benchmark)
  add_executable(${app} ${app}.cpp)
  target_include_directories(${app} PRIVATE ${PROJECT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(${app} PRIVATE
    arucotrack::arucotrack arucotrack_webcam arucotrack_images arucotrack_video arucotrack_optitrack
    opencv_core opencv_imgproc opencv_calib3d opencv_objdetect
    opencv_imgcodecs opencv_highgui)
  arucotrack_target_defaults(${app})
endforeach()
