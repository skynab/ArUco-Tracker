#pragma once

#include <unordered_map>
#include <vector>

#include "arucotrack/tracker.h"
#include "arucotrack/types.h"

namespace arucotrack {

/// How a PoseFilter smooths. It is a One Euro filter (Casiez, Roussel and Vogel, CHI 2012): a
/// low-pass filter whose cutoff frequency rises with speed, so that a pose that is still loses
/// its jitter and one that moves lags little.
struct SmoothingSettings {
    /// Cutoff while still, in hertz. Lower removes more jitter, but a pose that starts moving
    /// lags more until its speed raises the cutoff.
    double minCutoffHz = 1.0;

    /// How much the cutoff rises with speed: hertz per metre per second for positions, and per
    /// radian per second for rotations. A fast-moving pose lags by about 1 / (2 pi beta)
    /// metres or radians: 5 mm and 0.9 degrees with these values.
    double positionBeta = 30;
    double rotationBeta = 10;

    /// Cutoff of the low-pass filter on the speed estimate, in hertz.
    double speedCutoffHz = 1.0;

    /// A pose not updated for longer than this, in seconds, starts afresh.
    double maxGapSeconds = 0.5;
};

/// Smooths one stream of poses, such as one marker's or one body's.
class PoseFilter {
public:
    /// Throws std::invalid_argument if a setting is not positive, or a beta is negative.
    explicit PoseFilter(const SmoothingSettings& settings = {});

    /// The smoothed pose at the given time. A first pose, or one after a gap longer than
    /// maxGapSeconds, comes back unchanged; a time no later than the last returns the last
    /// result again.
    Pose update(const Pose& pose, double timestampSeconds);

    /// Forgets the past, so that the next pose comes back unchanged.
    void reset();

private:
    SmoothingSettings settings_;
    bool started_ = false;
    double time_ = 0;
    Pose pose_;
    Vec3 velocity_;         ///< Metres per second, smoothed.
    Vec3 angularVelocity_;  ///< Radians per second about each axis, smoothed.
};

/// Smooths the poses that a MarkerTracker reports, with a PoseFilter for each marker ID and one
/// for each body. Only `pose` changes; `corners` and `alternatePose` stay as detected.
class PoseSmoother {
public:
    /// Throws std::invalid_argument as PoseFilter does.
    explicit PoseSmoother(const SmoothingSettings& settings = {});

    /// Replaces each pose with its smoothed value. Markers and bodies have filters of their own,
    /// so a body and a marker may share an ID.
    void apply(std::vector<MarkerObservation>& markers, double timestampSeconds);
    void apply(std::vector<BodyObservation>& bodies, double timestampSeconds);

    void reset();

private:
    SmoothingSettings settings_;
    std::unordered_map<int, PoseFilter> markers_, bodies_;
};

}  // namespace arucotrack
