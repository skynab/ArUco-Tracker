#include "arucotrack/camera_model.h"
#include "arucotrack/frame_source.h"
#include "arucotrack/smoothing.h"
#include "arucotrack/tracker.h"
#include "arucotrack/types.h"

#ifdef CV_VERSION
#error "OpenCV must not leak into the public headers"
#endif

int main() {
    arucotrack::MarkerTracker tracker{arucotrack::TrackerConfig{}};
    return 0;
}
