#pragma once

namespace arucotrack {

/// Asks macOS for camera access if it has not been decided, and waits up to a
/// minute for the answer. OpenCV asks too, but gives up before anyone can reply.
/// Throws std::runtime_error, saying what to do, if access is not granted.
void requireCameraPermission();

}  // namespace arucotrack
