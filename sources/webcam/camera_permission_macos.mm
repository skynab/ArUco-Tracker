#include "camera_permission_macos.h"

#import <AVFoundation/AVFoundation.h>

#include <cstdio>
#include <stdexcept>

namespace arucotrack {

void requireCameraPermission() {
    AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    if (status == AVAuthorizationStatusNotDetermined) {
        std::fprintf(stderr, "Waiting for camera access. Answer the macOS prompt to continue.\n");
        dispatch_semaphore_t answered = dispatch_semaphore_create(0);
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                                 completionHandler:^(BOOL) {
                                   dispatch_semaphore_signal(answered);
                                 }];
        dispatch_semaphore_wait(answered, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC));
        status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    }
    if (status == AVAuthorizationStatusAuthorized) return;
    if (status == AVAuthorizationStatusNotDetermined)
        throw std::runtime_error(
            "macOS did not get an answer about camera access. Run this from the Terminal app and "
            "allow access when asked.");
    throw std::runtime_error(
        "camera access is off for the app that started this program. Turn it on in System "
        "Settings > Privacy & Security > Camera, then try again.");
}

}  // namespace arucotrack
