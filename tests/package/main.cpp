// Uses each installed library, so that linking proves the package brings in what it needs.

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "arucotrack/tracker.h"
#include "image_folder_source.h"
#include "optitrack_camera_model.h"
#include "video_file_source.h"
#include "webcam_source.h"

int main(int argc, char**) {
    using namespace arucotrack;
    OptiTrackIntrinsics intrinsics;
    intrinsics.horizontalFocalLength = intrinsics.verticalFocalLength = 500;
    intrinsics.lensCenterX = 319.5;
    intrinsics.lensCenterY = 239.5;
    const OptiTrackCameraModel camera(intrinsics);

    const std::vector<std::uint8_t> pixels(640 * 480, 200);
    const ImageView blank{pixels.data(), 640, 480, 640, PixelFormat::Gray8};
    MarkerTracker tracker{TrackerConfig{}};
    if (!tracker.process(blank, camera).empty()) {
        std::printf("FAIL: markers found in a blank image\n");
        return 1;
    }

    try {
        ImageFolderSource images("no-such-folder");
        std::printf("FAIL: opened a folder that does not exist\n");
        return 1;
    } catch (const std::runtime_error&) {
    }

    try {
        VideoFileSource video("no-such-video.mp4");
        std::printf("FAIL: opened a video that does not exist\n");
        return 1;
    } catch (const std::runtime_error&) {
    }

    // Never runs, so no camera opens, but the linker still needs the webcam library.
    if (argc > 1) {
        WebcamSource webcam{WebcamConfig{}};
    }

    std::printf("package ok\n");
    return 0;
}
