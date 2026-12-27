// Tracks markers from a webcam or image folder, drawing and printing their poses. In its window,
// keys change the marker type, detector and camera settings live; h lists them.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <string>
#include <vector>

#include "app_common.h"
#include "arucotrack/smoothing.h"
#include "arucotrack/tracker.h"
#include "optitrack_camera_model.h"

using namespace arucotrack;

namespace {

using Clock = std::chrono::steady_clock;

// Ctrl+C ends the loop instead of the process, so that the webcam source can put back the
// camera's own exposure and gain.
std::atomic<bool> stopRequested{false};
extern "C" void requestStop(int) { stopRequested = true; }

// Without a calibration, assume a 60 degree horizontal field of view.
StandardIntrinsics guessIntrinsics(int width, int height) {
    StandardIntrinsics i;
    i.width = width;
    i.height = height;
    i.fx = i.fy = width / 2.0 / std::tan(30 * CV_PI / 180);
    i.cx = (width - 1) / 2.0;
    i.cy = (height - 1) / 2.0;
    return i;
}

// Rotations about the camera's X, Y and Z axes (R = Rz * Ry * Rx), in degrees.
Vec3 eulerDegrees(const Quaternion& q) {
    const double toDegrees = 180 / CV_PI;
    return {toDegrees * std::atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y)),
            toDegrees * std::asin(std::clamp(2 * (q.w * q.y - q.z * q.x), -1.0, 1.0)),
            toDegrees * std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))};
}

cv::Point pixel(const Point2& p) { return {cvRound(p.x), cvRound(p.y)}; }

using Projection = std::function<Point2(const Vec3&)>;

// The lens model the tracker uses, and its projection for drawing.
struct Lens {
    std::shared_ptr<const ICameraModel> model;
    Projection project;
    int width = 0, height = 0;  ///< The image size it is for; 0 for any.
};

template <typename Model>
Lens makeLens(const Model& model, int width, int height) {
    const auto shared = std::make_shared<const Model>(model);
    return {shared, [shared](const Vec3& p) { return shared->project(p); }, width, height};
}

// The camera of a Motive calibration with the given serial, or its only camera.
Lens mcalLens(const std::string& path, const std::string& serial) {
    const auto cameras = loadMcal(path);
    std::string serials;
    for (const OptiTrackCamera& c : cameras) serials += (serials.empty() ? "" : ", ") + c.serial;
    for (const OptiTrackCamera& c : cameras)
        if (c.serial == serial || (serial.empty() && cameras.size() == 1))
            return makeLens(OptiTrackCameraModel(c.intrinsics), c.width, c.height);
    throw std::runtime_error(serial.empty() ? path + " has several cameras; choose one with "
                                                     "--mcal-camera: " + serials
                                            : "no camera " + serial + " in " + path + "; it has " + serials);
}

// White text with a black outline, readable on any background.
void label(cv::Mat& image, const std::string& text, cv::Point at, double scale = 0.55,
           cv::Scalar colour = {255, 255, 255}) {
    cv::putText(image, text, at, cv::FONT_HERSHEY_SIMPLEX, scale, {0, 0, 0}, 4, cv::LINE_AA);
    cv::putText(image, text, at, cv::FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv::LINE_AA);
}

const std::pair<CornerRefinement, const char*> kRefinements[] = {
    {CornerRefinement::None, "none"},
    {CornerRefinement::Subpixel, "subpixel"},
    {CornerRefinement::Contour, "contour"},
    {CornerRefinement::AprilTag, "apriltag"},
};

const char* refinementName(CornerRefinement r) {
    for (const auto& [value, name] : kRefinements)
        if (value == r) return name;
    return "?";
}

CornerRefinement parseRefinement(const std::string& name) {
    for (const auto& [value, n] : kRefinements)
        if (name == n) return value;
    throw std::runtime_error("unknown corner refinement " + name +
                             "; use none, subpixel, contour or apriltag");
}

// "auto" or a power of two in seconds, such as -7 for 1/128 s.
std::optional<double> parseExposure(const std::string& text) {
    if (text == "auto") return std::nullopt;
    try {
        std::size_t used = 0;
        const double value = std::stod(text, &used);
        if (used == text.size()) return value;
    } catch (const std::exception&) {
    }
    throw std::runtime_error("--exposure takes auto or a power of two in seconds, such as -7");
}

std::string exposureText(const std::optional<double>& exposure) {
    if (!exposure) return "auto";
    return cv::format("2^%g s = %.1f ms", *exposure, 1000 * std::pow(2.0, *exposure));
}

// Everything the window's keys change.
struct Controls {
    std::vector<std::string> dictionaries = dictionaryNames();
    std::size_t dictionary = 0;
    CornerRefinement refinement = CornerRefinement::Subpixel;
    int thresholdWindowMax = 23;
    int recoveryFrames = 90, recoveryWhenOn = 90;
    std::optional<double> exposure;  ///< Power of two in seconds; nullopt is automatic.
    std::optional<double> gain;      ///< nullopt is the camera's own.
    bool smooth = false, showRejected = false, showHelp = true, paused = false;
};

// Keys and what they do, then notes.
const std::pair<const char*, const char*> kHelp[] = {
    {"d / D", "next / previous marker type"},
    {"r", "corner refinement method"},
    {"w", "largest threshold window, 23 or 53 px"},
    {"k", "recovery of blurred markers on / off"},
    {"c", "show outlines that did not decode"},
    {"f", "smooth poses over time on / off"},
    {"e", "exposure automatic / manual"},
    {"[ / ]", "shorter / longer exposure"},
    {"- / =", "less / more gain"},
    {"space", "pause; a change re-detects the frame"},
    {"s", "save a snapshot"},
    {"h", "hide this help"},
    {"q / Esc", "quit; so does closing the window"},
    {"", ""},
    {"", "Moving markers blur and stop decoding."},
    {"", "Recovery follows them through blurred"},
    {"", "frames (orange outline). A shorter"},
    {"", "exposure blurs less but needs more light"},
    {"", "or gain. c shows what the detector finds"},
    {"", "but cannot read."},
};

void drawMarker(cv::Mat& image, const MarkerObservation& o, const Projection& project,
                double size, std::optional<double> speedPxPerFrame) {
    const cv::Scalar outline = o.recovered ? cv::Scalar(0, 140, 255) : cv::Scalar(0, 255, 255);
    for (int k = 0; k < 4; ++k)
        cv::line(image, pixel(o.corners[k]), pixel(o.corners[(k + 1) % 4]), outline, 2);

    const Vec3 tips[] = {{size / 2, 0, 0}, {0, size / 2, 0}, {0, 0, size / 2}};
    const cv::Scalar colours[] = {{0, 0, 255}, {0, 255, 0}, {255, 0, 0}};
    for (int axis = 0; axis < 3; ++axis) {
        const Vec3 tip = transform(o.pose, tips[axis]);
        if (tip.z > 0)
            cv::line(image, pixel(project(o.pose.position)), pixel(project(tip)),
                     colours[axis], 3);
    }

    const Vec3& p = o.pose.position;
    const Vec3 r = eulerDegrees(o.pose.rotation);
    std::string title = cv::format("ID %d", o.id);
    if (o.recovered) title += " (recovered)";
    if (o.ambiguous) title += " (ambiguous)";
    if (speedPxPerFrame) title += cv::format("  %.0f px/frame", *speedPxPerFrame);
    const std::string lines[] = {
        title, cv::format("pos %.1f %.1f %.1f mm", p.x * 1000, p.y * 1000, p.z * 1000),
        cv::format("rot %.1f %.1f %.1f deg", r.x, r.y, r.z)};
    cv::Point at = pixel(o.corners[0]) + cv::Point(0, -50);
    for (const std::string& line : lines) {
        label(image, line, at);
        at.y += 20;
    }
}

// A body's axes, longer than its markers' and with arrowheads, and its pose below its origin.
void drawBody(cv::Mat& image, const BodyObservation& b, const Projection& project,
              double axisLength) {
    if (b.pose.position.z <= 0) return;
    const cv::Point origin = pixel(project(b.pose.position));
    const Vec3 tips[] = {{axisLength, 0, 0}, {0, axisLength, 0}, {0, 0, axisLength}};
    const cv::Scalar colours[] = {{0, 0, 255}, {0, 255, 0}, {255, 0, 0}};
    for (int axis = 0; axis < 3; ++axis) {
        const Vec3 tip = transform(b.pose, tips[axis]);
        if (tip.z > 0)
            cv::arrowedLine(image, origin, pixel(project(tip)), colours[axis], 4, cv::LINE_AA,
                            0, 0.15);
    }
    cv::circle(image, origin, 6, {255, 255, 255}, cv::FILLED, cv::LINE_AA);

    const Vec3& p = b.pose.position;
    const Vec3 r = eulerDegrees(b.pose.rotation);
    std::string title = cv::format("body %d, %zu marker%s", b.id, b.markerIds.size(),
                                   b.markerIds.size() == 1 ? "" : "s");
    if (!b.outlierMarkerIds.empty())
        title += cv::format(", %zu left out", b.outlierMarkerIds.size());
    if (b.recovered) title += " (recovered)";
    if (b.ambiguous) title += " (ambiguous)";
    const std::string lines[] = {
        title, cv::format("pos %.1f %.1f %.1f mm", p.x * 1000, p.y * 1000, p.z * 1000),
        cv::format("rot %.1f %.1f %.1f deg", r.x, r.y, r.z)};
    cv::Point at = origin + cv::Point(12, 28);
    for (const std::string& line : lines) {
        label(image, line, at, 0.6, {255, 255, 160});
        at.y += 22;
    }
}

// Darkens a rectangle so that text on it stays readable.
void panel(cv::Mat& image, cv::Rect area) {
    area &= cv::Rect(0, 0, image.cols, image.rows);
    cv::Mat roi = image(area);
    roi *= 0.35;
}

std::filesystem::path nextSnapshotPath() {
    for (int n = 1;; ++n) {
        const std::filesystem::path path = cv::format("track_demo_%03d.png", n);
        if (!std::filesystem::exists(path)) return path;
    }
}

}  // namespace

int main(int argc, char** argv) try {
    cv::CommandLineParser args(
        argc, argv,
        std::string("{help h | | show this help }") + app::kSourceKeys + app::dictionaryKey() +
            "{calib            |          | calibration file from the calibrate app }"
            "{mcal             |          | Motive .mcal calibration, for --images from an OptiTrack camera }"
            "{mcal-camera      |          | serial of the .mcal camera, when it has several }"
            "{bodies           |          | body file, as make_target --grid writes: tracks its markers as one object }"
            "{size-mm          | 50       | measured marker side length }"
            "{refine           | subpixel | corner refinement: none, subpixel, contour or apriltag }"
            "{threshold-window | 23       | largest adaptive-threshold window in pixels; larger finds more blurred markers but is slower }"
            "{recovery-frames  | 90       | follow a marker through up to this many blurred frames; 0 turns it off }"
            "{min-side         | 0        | smallest marker side in pixels to look for; from 58, detection is faster but misses smaller markers }"
            "{search-every     | 1        | search the whole image every this many frames, and in between only near the markers found; faster, but new markers wait for the next whole search }"
            "{exposure         | auto     | webcam exposure: auto, or a power of two in seconds such as -7 for 1/128 s }"
            "{gain             |          | webcam gain in the camera's own units }"
            "{frames           | 0        | stop after this many frames; 0 runs until stopped }"
            "{smooth           |          | smooth poses over time (One Euro filter); f toggles it }"
            "{headless         |          | print CSV instead of opening a window }"
            "{save             |          | write annotated frames to this existing folder }");
    args.about("Track ArUco markers. In the window, h lists the keys; Esc, q or closing the window quits.");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const auto dictionaryName = args.get<std::string>("dict");
    const bool headless = args.has("headless");
    const bool save = args.has("save");
    const bool calibrated = args.has("calib") || args.has("mcal");
    const int maxFrames = args.get<int>("frames");

    Controls controls;
    const auto refineName = args.get<std::string>("refine");
    controls.thresholdWindowMax = args.get<int>("threshold-window");
    controls.recoveryFrames = args.get<int>("recovery-frames");
    const auto exposureArg = args.get<std::string>("exposure");
    const bool gainGiven = args.has("gain");
    const double gainArg = gainGiven ? args.get<double>("gain") : 0;
    // Check everything that can be checked before the slow camera open.
    const Dictionary firstDictionary = app::parseDictionaryArg(dictionaryName);
    controls.dictionary = static_cast<std::size_t>(
        std::find(controls.dictionaries.begin(), controls.dictionaries.end(), toString(firstDictionary)) -
        controls.dictionaries.begin());
    controls.refinement = parseRefinement(refineName);
    controls.exposure = parseExposure(exposureArg);
    if (controls.recoveryFrames > 0) controls.recoveryWhenOn = controls.recoveryFrames;
    controls.smooth = args.has("smooth");

    TrackerConfig config;
    config.markerSizeMeters = args.get<double>("size-mm") / 1000;
    config.minMarkerSidePx = args.get<double>("min-side");
    config.searchWholeImageEvery = args.get<int>("search-every");
    if (args.has("bodies")) config.bodies = loadBodies(args.get<std::string>("bodies"));
    const auto makeConfig = [&] {
        TrackerConfig c = config;
        c.dictionary = *parseDictionary(controls.dictionaries[controls.dictionary]);
        c.cornerRefinement = controls.refinement;
        c.thresholdWindowMax = controls.thresholdWindowMax;
        c.recoveryFrames = controls.recoveryFrames;
        return c;
    };
    MarkerTracker tracker(makeConfig());  // validates the detector settings

    const auto source = app::makeSource(args);
    app::checkArgs(args);
    auto* const webcam = dynamic_cast<WebcamSource*>(source.get());
    if (webcam && controls.exposure && !webcam->setExposure(controls.exposure)) {
        std::fprintf(stderr, "warning: the camera did not accept --exposure\n");
        controls.exposure.reset();
    }
    if (gainGiven) {
        if (webcam && webcam->setGain(gainArg))
            controls.gain = gainArg;
        else
            std::fprintf(stderr, "warning: the camera did not accept --gain\n");
    }

    std::optional<Lens> lens;
    if (args.has("calib") && args.has("mcal")) throw std::runtime_error("use --calib or --mcal, not both");
    if (args.has("calib")) {
        const StandardIntrinsics i = loadIntrinsics(args.get<std::string>("calib"));
        lens = makeLens(StandardCameraModel(i), i.width, i.height);
    } else if (args.has("mcal")) {
        lens = mcalLens(args.get<std::string>("mcal"),
                        args.has("mcal-camera") ? args.get<std::string>("mcal-camera") : "");
    } else {
        std::fprintf(stderr, "warning: no --calib file; distances are only rough estimates\n");
    }

    if (headless)
        std::printf(
            "frame,time_s,id,x_m,y_m,z_m,qw,qx,qy,qz,reprojection_px,ambiguous,recovered,kind\n");

    std::signal(SIGINT, requestStop);
    std::signal(SIGTERM, requestStop);
#ifdef SIGBREAK
    std::signal(SIGBREAK, requestStop);
#endif
    if (!headless) cv::namedWindow("track_demo", cv::WINDOW_AUTOSIZE);
    app::WindowWatch window("track_demo");
    Frame frame;
    cv::Mat current;  // the frame on show; owned by the source unless held
    bool ended = false;
    double fps = 0, detectionMs = 0;
    std::optional<Clock::time_point> lastFrameTime;
    std::uint64_t shownFrames = 0;
    std::map<int, std::pair<cv::Point2d, std::uint64_t>> lastCentres;  // for speeds
    std::vector<MarkerObservation> observations, detected;  // as shown, and as detected
    std::vector<BodyObservation> bodies, detectedBodies;
    PoseSmoother smoother;
    bool redetect = false;  // a setting changed while the frame is frozen
    bool refilter = false;  // smoothing was switched on or off
    std::string message;
    Clock::time_point messageUntil;
    const auto say = [&](const std::string& text) {
        message = text;
        messageUntil = Clock::now() + std::chrono::milliseconds(2500);
        std::fprintf(stderr, "%s\n", text.c_str());
    };

    for (;;) {
        if (stopRequested || (maxFrames > 0 && shownFrames >= static_cast<std::uint64_t>(maxFrames)))
            break;
        bool fresh = false;
        if (!controls.paused && !ended) {
            const GrabResult result = source->grab(frame);
            if (result == GrabResult::NotReady) {
                if (!headless) {
                    cv::waitKey(1);
                    if (window.closed()) break;
                }
                continue;
            }
            if (result == GrabResult::End) {
                if (headless || current.empty()) break;
                ended = true;
                current = current.clone();  // the source may free its copy
            } else {
                current = app::toMat(frame.image);
                fresh = true;
                ++shownFrames;
            }
        }
        const ImageView image{current.data, current.cols, current.rows, current.step,
                              current.channels() == 3 ? PixelFormat::Bgr8 : PixelFormat::Gray8};
        if (!lens) {
            const StandardIntrinsics guess = guessIntrinsics(image.width, image.height);
            lens = makeLens(StandardCameraModel(guess), guess.width, guess.height);
        }
        if (lens->width > 0 && lens->height > 0 &&
            (lens->width != image.width || lens->height != image.height))
            throw std::runtime_error(cv::format(
                "the calibration is for %dx%d but the images are %dx%d", lens->width,
                lens->height, image.width, image.height));

        // A frozen frame is detected again only after a change: repeating it would age the
        // history that recovery relies on.
        if (fresh || redetect) {
            const auto start = Clock::now();
            detected = tracker.process(image, *lens->model);
            detectedBodies = tracker.bodyObservations();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            detectionMs = detectionMs == 0 ? ms : 0.9 * detectionMs + 0.1 * ms;
            redetect = false;
            refilter = true;
        }
        if (refilter) {
            observations = detected;
            bodies = detectedBodies;
            if (controls.smooth) {
                smoother.apply(observations, frame.timestampSeconds);
                smoother.apply(bodies, frame.timestampSeconds);
            }
            refilter = false;
        }
        if (fresh) {
            const auto now = Clock::now();
            if (lastFrameTime) {
                const double instant = 1 / std::chrono::duration<double>(now - *lastFrameTime).count();
                fps = fps == 0 ? instant : 0.9 * fps + 0.1 * instant;
            }
            lastFrameTime = now;
        }

        if (headless && fresh) {
            const auto row = [&](int id, const Pose& pose, double errorPx, bool ambiguous,
                                 bool recovered, const char* kind) {
                const Vec3& p = pose.position;
                const Quaternion& q = pose.rotation;
                std::printf("%llu,%.4f,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.3f,%d,%d,%s\n",
                            static_cast<unsigned long long>(frame.index), frame.timestampSeconds,
                            id, p.x, p.y, p.z, q.w, q.x, q.y, q.z, errorPx, ambiguous ? 1 : 0,
                            recovered ? 1 : 0, kind);
            };
            for (const auto& o : observations)
                row(o.id, o.pose, o.reprojectionErrorPx, o.ambiguous, o.recovered, "marker");
            for (const auto& b : bodies)
                row(b.id, b.pose, b.reprojectionErrorPx, b.ambiguous, b.recovered, "body");
            std::fflush(stdout);
        }
        if (headless && !save) continue;

        cv::Mat annotated;
        if (current.channels() == 1)
            cv::cvtColor(current, annotated, cv::COLOR_GRAY2BGR);
        else
            annotated = current.clone();
        int recovered = 0;
        for (const auto& o : observations) {
            const cv::Point2d centre = (cv::Point2d(o.corners[0].x, o.corners[0].y) +
                                        cv::Point2d(o.corners[2].x, o.corners[2].y)) * 0.5;
            std::optional<double> speed;
            const auto last = lastCentres.find(o.id);
            if (last != lastCentres.end() && shownFrames > last->second.second)
                speed = cv::norm(centre - last->second.first) /
                        static_cast<double>(shownFrames - last->second.second);
            if (fresh) lastCentres[o.id] = {centre, shownFrames};
            drawMarker(annotated, o, lens->project, config.markerSizeMeters, speed);
            recovered += o.recovered;
        }
        for (const auto& b : bodies)
            drawBody(annotated, b, lens->project, 1.5 * config.markerSizeMeters);
        const std::string& markerType = controls.dictionaries[controls.dictionary];

        if (save && fresh) {
            cv::Mat saved = annotated.clone();
            if (!calibrated)
                cv::putText(saved, "UNCALIBRATED", {20, 40}, cv::FONT_HERSHEY_SIMPLEX, 1, {0, 0, 255}, 2);
            label(saved, "markers: " + markerType, {20, saved.rows - 20}, 0.7);
            const auto path = args.get<std::string>("save") +
                              cv::format("/frame_%06llu.png", static_cast<unsigned long long>(frame.index));
            if (!cv::imwrite(path, saved)) throw std::runtime_error("cannot write " + path);
        }
        if (headless) continue;

        cv::Mat view = annotated;
        if (controls.showRejected)
            for (const auto& q : tracker.rejectedCandidates()) {
                std::vector<cv::Point> polygon;
                for (const Point2& p : q) polygon.push_back(pixel(p));
                cv::polylines(view, polygon, true, {255, 0, 255}, 1, cv::LINE_AA);
            }

        // Status panel: each setting with the keys that change it.
        const cv::Scalar means = cv::mean(current);
        const double brightness =
            current.channels() == 3 ? (means[0] + means[1] + means[2]) / 3 : means[0];
        const std::string gainText = controls.gain ? cv::format("%g", *controls.gain) : "camera's own";
        struct Row {
            std::string name, value, keys;
        };
        const std::string notOnImages = "n/a for images";
        const std::vector<Row> rows = {
            {"markers", markerType, "d D"},
            {"refinement", refinementName(controls.refinement), "r"},
            {"threshold", cv::format("windows 3 to %d px", controls.thresholdWindowMax), "w"},
            {"recovery", controls.recoveryFrames > 0 ? cv::format("up to %d frames", controls.recoveryFrames)
                                                     : std::string("off"), "k"},
            {"exposure", webcam ? exposureText(controls.exposure) : notOnImages, "e [ ]"},
            {"gain", webcam ? gainText : notOnImages, "- ="},
            {"camera", cv::format("%.1f fps, brightness %.0f of 255%s", fps, brightness,
                                  !webcam                       ? ""
                                  : webcam->usingCameraTimes() ? ", timed by the camera"
                                                               : ", timed on arrival"),
             ""},
            {"detection",
             cv::format("%.1f ms per frame%s%s", detectionMs,
                        config.minMarkerSidePx > 0
                            ? cv::format(", markers from %g px", config.minMarkerSidePx).c_str()
                            : "",
                        config.searchWholeImageEvery > 1
                            ? cv::format(", whole image every %d frames", config.searchWholeImageEvery)
                                  .c_str()
                            : ""),
             ""},
            {"found", cv::format("%zu, %d recovered", observations.size(), recovered), ""},
            {"smoothing", controls.smooth ? "on: poses filtered over time" : "off", "f"},
            {"bodies", config.bodies.empty()
                           ? std::string("none; see --bodies")
                           : cv::format("%zu of %zu found", bodies.size(),
                                        config.bodies.size()), ""},
            {"undecoded", cv::format("%zu outlines%s", tracker.rejectedCandidates().size(),
                                     controls.showRejected ? ", shown" : ""), "c"},
        };
        const int panelHeight = 54 + 22 * static_cast<int>(rows.size());
        panel(view, {10, 10, 430, panelHeight});
        label(view, calibrated ? "calibrated" : "UNCALIBRATED: distances are rough", {20, 32}, 0.5,
              calibrated ? cv::Scalar(255, 255, 255) : cv::Scalar(80, 80, 255));
        int y = 58;
        for (const Row& row : rows) {
            label(view, row.name, {20, y}, 0.5, {200, 200, 200});
            label(view, row.value, {125, y}, 0.5);
            if (!row.keys.empty()) label(view, row.keys, {370, y}, 0.5, {160, 220, 255});
            y += 22;
        }
        std::string state = controls.paused ? "PAUSED (space resumes)" : ended ? "END OF FRAMES (q quits)" : "";
        if (!state.empty()) label(view, state, {20, y + 6}, 0.6, {80, 220, 255});
        if (!controls.showHelp) label(view, "h: help", {view.cols - 90, 30}, 0.5);
        if (controls.showHelp) {
            const int width = 400, x = view.cols - width - 10;
            panel(view, {x, 10, width, 18 + 20 * static_cast<int>(std::size(kHelp))});
            int hy = 30;
            for (const auto& [keys, text] : kHelp) {
                label(view, keys, {x + 10, hy}, 0.45, {160, 220, 255});
                label(view, text, {x + 90, hy}, 0.45);
                hy += 20;
            }
        }
        if (!message.empty() && Clock::now() < messageUntil)
            label(view, message, {20, view.rows - 50}, 0.6, {80, 220, 255});

        cv::imshow("track_demo", view);
        const int key = cv::waitKey(controls.paused || ended ? 30 : 1);
        if (key == 27 || key == 'q' || window.closed()) break;
        if (key < 0) continue;

        bool rebuild = false;
        switch (key) {
            case 'd':
            case 'D': {
                const std::size_t n = controls.dictionaries.size();
                controls.dictionary = (controls.dictionary + (key == 'd' ? 1 : n - 1)) % n;
                rebuild = true;
                break;
            }
            case 'r': {
                const std::size_t n = std::size(kRefinements);
                std::size_t index = 0;
                while (kRefinements[index].first != controls.refinement) ++index;
                controls.refinement = kRefinements[(index + 1) % n].first;
                rebuild = true;
                break;
            }
            case 'w':
                controls.thresholdWindowMax = controls.thresholdWindowMax < 53 ? 53 : 23;
                rebuild = true;
                break;
            case 'k':
                controls.recoveryFrames = controls.recoveryFrames > 0 ? 0 : controls.recoveryWhenOn;
                rebuild = true;
                break;
            case 'c': controls.showRejected = !controls.showRejected; break;
            case 'f':
                controls.smooth = !controls.smooth;
                smoother.reset();
                refilter = true;  // shows the change at once, also on a paused frame
                break;
            case 'h': controls.showHelp = !controls.showHelp; break;
            case ' ':
                if (ended) break;
                controls.paused = !controls.paused;
                if (controls.paused) current = current.clone();
                break;
            case 's': {
                const auto path = nextSnapshotPath();
                if (cv::imwrite(path.string(), view))
                    say("saved " + std::filesystem::absolute(path).string());
                else
                    say("cannot write " + path.string());
                break;
            }
            case 'e':
            case '[':
            case ']': {
                if (!webcam) {
                    say("exposure applies to webcams only");
                    break;
                }
                std::optional<double> next = controls.exposure;
                if (key == 'e')
                    next = next ? std::nullopt : std::optional<double>(-5.0);
                else
                    next = std::clamp(next.value_or(-5.0) + (key == '[' ? -1.0 : 1.0), -13.0, -1.0);
                if (webcam->setExposure(next))
                    controls.exposure = next;
                else
                    say("the camera did not accept that exposure");
                break;
            }
            case '-':
            case '=':
            case '+': {
                if (!webcam) {
                    say("gain applies to webcams only");
                    break;
                }
                const double next = std::clamp(controls.gain.value_or(webcam->initialGain()) +
                                                   (key == '-' ? -16.0 : 16.0), 0.0, 255.0);
                if (webcam->setGain(next))
                    controls.gain = next;
                else
                    say("the camera did not accept that gain");
                break;
            }
            default: break;
        }
        if (rebuild) {
            tracker = MarkerTracker(makeConfig());
            lastCentres.clear();
            redetect = true;
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
