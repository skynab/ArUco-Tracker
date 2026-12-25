# Aruko-Tracker

A small C++17 library that finds ArUco markers in an image and estimates their position and
orientation, with a webcam example. Camera code sits behind an interface, so the webcam can be
replaced (for example by the OptiTrack Camera SDK) without changing the tracker.

## Build

Needs CMake 3.21+, a C++17 compiler and OpenCV 4.7+.

For development on macOS:

```bash
brew install cmake ninja opencv
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build -j4 --output-on-failure
```

**Do not ship binaries built against Homebrew's OpenCV:** it depends on a GPL build of FFmpeg.
For distributable builds use the included `vcpkg.json`, which selects a smaller OpenCV without
FFmpeg or Qt:

```bash
cmake -S . -B build-vcpkg -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
```

## Try it

1. Make the targets, print them without page scaling, and measure them.

   ```bash
   ./build/apps/make_target --board --out=board.png
   ./build/apps/make_target --id=0 --size-mm=50 --out=marker.png
   ```

2. Calibrate. Keep the board flat, and capture 15 or more views at varied tilts that cover the
   whole image, including its corners. Space captures, Enter finishes.

   ```bash
   ./build/apps/calibrate --square-mm=35 --out=camera.yml
   ```

3. Track.

   ```bash
   ./build/apps/track_demo --calib=camera.yml --size-mm=50
   ```

Options need the `--name=value` form. Use `--dict=6x6_250` and the like to choose the marker
type (see below), `--camera=1` for another webcam, `--images=folder` to read files instead,
`--headless` for CSV output, and `--help` for the rest. On first use, macOS
asks for camera access for the app that started the program; use the Terminal app if no prompt appears.

## Marker types

`make_target` and `track_demo` take `--dict=<type>`, which defaults to `4x4_50`; the tracker
finds only markers of the type it is given. The types are OpenCV's predefined dictionaries:

| Family | `--dict` values | Markers |
|---|---|---|
| ArUco | `4x4_50` to `7x7_1000`: grid of 4x4, 5x5, 6x6 or 7x7, then 50, 100, 250 or 1000 | As named |
| Original ArUco | `aruco_original` | 1024 |
| ArUco MIP | `aruco_mip_36h12` | 250 |
| AprilTag | `apriltag_16h5`, `apriltag_25h9`, `apriltag_36h10`, `apriltag_36h11` | 30, 35, 2320, 587 |

Smaller sets keep their codes further apart, so they are mistaken for each other or for
background less often; finer grids need more pixels per marker to read. Choose the smallest set
with enough IDs and the coarsest grid that does the job. `apriltag_16h5` has only 16 bits and
gives false detections easily.

## Use the library

```cpp
arucotrack::TrackerConfig config;
config.dictionary = arucotrack::Dictionary::Aruco4x4_50;
config.markerSizeMeters = 0.05;
arucotrack::MarkerTracker tracker(config);
arucotrack::StandardCameraModel camera(arucotrack::loadIntrinsics("camera.yml"));

for (const auto& marker : tracker.process(imageView, camera))
    use(marker.id, marker.pose);
```

Poses are marker-to-camera, in metres. Camera axes are +X right, +Y down, +Z forward. Marker axes
are +X right, +Y up, +Z out of the printed face.

A single flat marker can fit two poses equally well when it is small or nearly face-on. Such
results have `ambiguous` set; the tracker then picks the pose closest to the previous frame and
returns the other as `alternatePose`.

## Add another camera

- **Images:** implement `IFrameSource::grab()`. Return `NotReady` when a polled SDK has no new frame.
- **Lens:** implement `ICameraModel::pixelToNormalized()`, or use `StandardCameraModel` for OpenCV
  coefficients. For OptiTrack cameras use `OptiTrackCameraModel` with the values from a `.mcal`
  file's `IntrinsicStandardCameraModel` element. Do not copy them into `StandardIntrinsics`: they
  map distorted to undistorted points, the reverse of OpenCV's.
- **Example apps:** create the new source in `makeSource()` in `apps/app_common.h`.

| Path | Contents |
|---|---|
| `include/arucotrack/`, `src/` | Core library; no OpenCV types in public headers |
| `sources/webcam/`, `sources/images/` | Frame sources |
| `sources/optitrack/` | OptiTrack lens model; the Camera SDK frame source will go here |
| `apps/` | `track_demo`, `calibrate`, `make_target`, `benchmark` |
| `tests/` | Ray-traced images with known poses; no camera needed |

## Speed

Median time per frame from `./build/apps/benchmark` on an Apple silicon Mac with 10 OpenCV threads,
for one to ten markers. Add `--threads=1` for single-threaded times, which were about 2-3 times longer.

| Image | Plain background | Cluttered background |
|---|---|---|
| 1280x720 | 4-6 ms | 7-8 ms |
| 1920x1080 | 8-10 ms | 14-16 ms |
| 2048x2048 | 18-19 ms | 26-28 ms |

## Status

Built and tested on macOS (Apple silicon) using synthetic images, with Homebrew's OpenCV 4.13 and
the vcpkg build of OpenCV 4.14. The vcpkg build links OpenCV, libjpeg-turbo, libpng and zlib
statically, and otherwise only macOS system libraries. vcpkg puts each licence in
`vcpkg_installed/<triplet>/share/<package>/copyright`.

GitHub Actions builds the vcpkg version on Windows (x64), runs the tests and checks that the apps
start, on every push to `dev`.

A live webcam has been tried only on Windows, with a Logitech BRIO. Media Foundation's hardware
transforms made it hang on opening, so the webcam source turns them off on Windows unless
`OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS` is already set.

Not yet tried: real OptiTrack calibrations. There is no Camera SDK frame source yet.

## Resources

- [Online ArUco marker generator](https://chev.me/arucogen/): makes markers of every type
  above, saved as SVG or printed to PDF from the browser. It was the reference for the list of
  marker types. Pass the same type to `--dict`, keep a white margin around the printed marker,
  and give the measured side of its black square as `--size-mm`. `make_target` writes the same
  markers as PNG files with the margin included.

## Licence

BSD 3-Clause. OpenCV 4.5+ is Apache 2.0; include its licence and third-party notices when
distributing.
