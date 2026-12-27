# Links only the library, so it fails to compile if OpenCV leaks into a public header.
add_executable(public_headers_test public_headers_test.cpp)
target_link_libraries(public_headers_test PRIVATE arucotrack::arucotrack)
arucotrack_target_defaults(public_headers_test)
add_test(NAME public_headers COMMAND public_headers_test)

add_executable(tracker_test tracker_test.cpp)
# sources/webcam for read_retry.h and capture_clock.h, and apps for calibration.h: they need no
# camera or window.
target_include_directories(tracker_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/sources/webcam ${PROJECT_SOURCE_DIR}/apps
  ${OpenCV_INCLUDE_DIRS})
target_link_libraries(tracker_test PRIVATE
  arucotrack::arucotrack arucotrack_optitrack
  opencv_core opencv_imgproc opencv_calib3d opencv_objdetect)
arucotrack_target_defaults(tracker_test)
# The image folder source is built only with the apps, and so is its test.
set(image_tests)
if(TARGET arucotrack_images)
  target_link_libraries(tracker_test PRIVATE
    arucotrack_images arucotrack_video opencv_imgcodecs opencv_videoio)
  target_compile_definitions(tracker_test PRIVATE ARUCOTRACK_TEST_IMAGE_SOURCE)
  set(image_tests image_folder_source video_file_source)
endif()
# One CTest entry each, so `ctest -j` runs them side by side.
foreach(name
    pinhole_poses distorted_poses optitrack_poses optitrack_formula mcal_files camera_model_formula
    multiple_markers image_formats face_on_markers history_prevents_flips duplicate_ids
    calibration_files invalid_input all_dictionaries recovers_blurred_markers follows_long_motion corrects_smeared_corners
    smallest_marker_side
    pose_refinement searches_near_markers
    webcam_read_retry webcam_capture_clock flat_body_poses book_body_poses flat_body_ambiguity
    book_body_ambiguity body_from_some_markers body_ignores_outliers body_through_blur
    body_config_and_files
    smoothing_reduces_jitter smoothing_follows_motion pose_smoother calibration_finds_lens
    ${image_tests})
  add_test(NAME ${name} COMMAND tracker_test ${name})
endforeach()
