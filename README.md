# Aruko-Tracker

A small C++17 library that finds ArUco markers in an image and estimates their position and
orientation, and those of objects that carry several markers, with a webcam example. Camera code
sits behind an interface, so the webcam can be replaced (for example by the OptiTrack Camera
SDK) without changing the tracker.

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

To look for memory errors, configure another build folder with `-DARUCOTRACK_SANITIZE=ON`, which
adds AddressSanitizer, and with GCC or Clang also UBSan, to everything this project compiles; CI
runs the tests that way too. With Visual Studio, the folder of `cl.exe` must be on `PATH` when the
programs run, for the sanitizer's DLL.

## Try it

1. Make the targets, print them without page scaling, and measure them.

   ```bash
   ./build/apps/make_target --board --out=board.png
   ./build/apps/make_target --id=0 --size-mm=50 --out=marker.png
   ```

2. Calibrate. Keep the board flat, and capture 15 or more views at varied tilts that cover the
   whole image, including its corners: the window shades in green the parts the views already
   cover. Space captures, Enter finishes, and Esc or the window's close button cancels.

   ```bash
   ./build/apps/calibrate --square-mm=35 --out=camera.yml
   ```

   To calibrate from a recording instead, `--video=board.mp4` takes a view every half second
   (`--video-step=` changes it) with no window.

   It prints the focal lengths and image centre with their standard deviations, leaves out views
   that fit far worse than the rest (perhaps blurred) one at a time, and warns when the views'
   corners reach less than 75% of the image. In synthetic tests, views reaching the image's edges
   and corners found the distortion coefficient k2 to within 2% on average, and views in its
   middle only to within 32%.

3. Track.

   ```bash
   ./build/apps/track_demo --calib=camera.yml --size-mm=50
   ```

Options need the `--name=value` form. Use `--dict=6x6_250` and the like to choose the marker
type (see below), `--bodies=grid.yml` to track several markers as one object (see "Objects with
several markers"), `--camera=1` for another webcam, `--images=folder` or `--video=file.mp4` to
read files instead (see "Video files"),
`--mcal=system.mcal` (and `--mcal-camera=M21614` if it has several cameras) for images recorded by
an OptiTrack camera, `--min-side=80` to look only for markers at least 80 pixels across, which is
about twice as fast, `--search-every=1` to search the whole image in every frame
rather than every fifth (see "Speed" for both), `--headless` for CSV output, `--frames=300` to stop after that
many frames, and `--help` for the rest. On first use, macOS asks for camera access for the app that started the program; use the
Terminal app if no prompt appears.

### The tracking window

`track_demo`'s window shows each setting beside the keys that change it, and `h` shows or hides
the full list. The settings change while it runs, and each also has a command-line option:

| Keys | Setting | Option |
|---|---|---|
| `d`, `D` | Next or previous marker type | `--dict` |
| `r` | Corner refinement: none, subpixel, contour or apriltag | `--refine` |
| `w` | Largest threshold window, 23 or 53 pixels | `--threshold-window` |
| `k` | Recovery of blurred markers, on or off | `--recovery-frames` |
| `e`, `[`, `]` | Webcam exposure: automatic or manual, shorter or longer | `--exposure` |
| `-`, `=` | Webcam gain | `--gain` |
| `f` | Smoothing of poses over time, on or off (see "Smoothing") | `--smooth` |

`c` outlines in magenta the shapes the detector found but could not decode, space pauses, `s`
saves a snapshot, and Esc, `q` or the window's close button quits. The panel also shows the camera's frame rate and
brightness, whether frames are timed by the camera or on arrival, the detection time, how many
markers were found and recovered, and how many bodies; each marker's label gives its speed in
pixels per frame. While the frame is paused, a change detects the frozen frame again, without
the motion history that recovery needs. With `--images` or `--video`, the window stays on the last
frame until you quit.

The webcam's own exposure and gain are put back when `track_demo` quits, also after Ctrl+C, but
not if the process is killed.

## Moving markers

A marker that moves while the camera exposes a frame is smeared along its path. Once the smear
is longer than about one cell of the marker's grid, its bits can no longer be read, and the
marker drops out until it slows down. In indoor light a webcam's automatic exposure is often a
full frame time, 33 ms at 30 frames per second, so a marker crossing the image at 400 pixels per
second smears by 13 pixels, which is where a 100-pixel marker starts to drop out.

- **Recovery**, on by default, follows a marker that stops decoding, for up to 90 frames
  (`--recovery-frames`). It knows which marker it is looking for, so it fits that marker's
  pattern, smeared along a line, to the image near where the marker was heading, and reports it
  only where the two match. Such observations have `recovered` set (orange in the window, a 1 in
  the CSV's `recovered` column); their corners are where the marker was halfway through the
  exposure, and less precise than a sharp marker's. Each marker being recovered takes about 5 ms
  on one thread of an Intel Core i7-7700; several are shared out among the threads. A marker must
  decode once before it can be followed.
- **Corner correction**, on unless the corner refinement is `none`: blur shifts a marker's corners
  well before it stops decoding, so the pattern of a marker that moved since the frame before is
  fitted in the same way. In simulated webcam video this cut the corners' median error from
  0.5-7 pixels to 0.06-0.9 at 8 pixels per frame and more, with a full white margin.
- **Several markers** are each followed on their own, so they may move in different directions. One
  that passes behind another, or is covered, is picked up again without decoding if it comes
  back within 7 frames near where it was heading. One that comes into view moving too fast to
  decode is found only once it slows down.
- **A larger threshold window** (`w`, `--threshold-window=53`) decodes more blurred markers, at
  some cost in time.
- **A shorter exposure** (`[`, `--exposure=-7` for 1/128 s) blurs less, but the image gets darker:
  add light, or gain, which also adds noise.
- **Bigger markers and coarser grids** have bigger cells, which tolerate longer smears.

In synthetic tests with a 1280x720 image, 12 pixels of blur already stopped 29% of markers
decoding and 16 pixels stopped 62%, while recovery kept all of them in tests of 16 to 32 pixels of
blur, to within 0.3 mm at 0.5 m. In simulated webcam video of a marker 110 pixels across, exposed
for the full frame time on a cluttered background, with noise and JPEG compression, recovery
found it in every frame at 15, 25 and 40 pixels per frame. Following undecoded outlines, as
recovery did before, found it in 89%, 21% and 4%.

## Objects with several markers

Markers fixed to one rigid object at known places, such as a printed grid or the faces of a cube,
give the object a single pose. Give the tracker their places, and it fits one pose to all their
corners at once:

```bash
./build/apps/make_target --grid=3x2 --size-mm=40 --out=grid.png   # also writes grid.yml
./build/apps/track_demo --calib=camera.yml --size-mm=40 --bodies=grid.yml
```

`make_target --grid` prints markers with consecutive IDs, from `--id` along each row from the top
left, `--gap-mm` apart (half the marker side by default, and at least a quarter), and writes their
places to a body file (`--body` names it and `--body-id` numbers the body). The body's origin is
the grid's centre and its axes are a marker's. The file assumes the grid is printed at its exact
size; print it again rather than use a scaled print. For other objects write the file by hand, in
the format `make_target` writes: for each marker of each body, its `id`, its `position` in metres
and its `rotation` as a quaternion (w, x, y, z), in the body's frame. Every marker has the side
given by `--size-mm`, and a marker belongs to at most one body.

`track_demo` draws each body's axes from its origin, with its pose beside them. With
`--headless`, each frame has a row per body after the rows of its markers; the last column,
`kind`, says `marker` or `body`, and a body's row has the body's ID.

In synthetic tests, a body gains over its markers in three ways:

- **Precision:** the rotations of a 3x2 grid and of an open book with two markers on each page
  were within 0.1 degrees of the truth, where single markers were off by up to 1.4 degrees.
- **No flips:** markers spread out rarely fit two poses (see `ambiguous` under "Use the
  library"). At 1.8 m, the open book was never ambiguous, and a flat 3x3 grid only within 18
  degrees of face-on, where its markers always were. The markers of a body found unambiguously
  take their orientation from it.
- **Partial views:** any of its markers gives the body's pose. Markers out of view are left
  out, and so is an ID seen twice.
- **Stray markers:** the pose comes from the markers that most of them agree on. A marker whose
  corners are off by more than a quarter of its side from where the others put them, such as
  one that came loose or another object's marker with the same ID, is left out and listed in
  `outlierMarkerIds` (`TrackerConfig::bodyOutlierFraction` sets the share). A marker of a 3x2
  grid placed 30 cm away moved the grid's pose by 299 mm when counted, and by 0.4 mm when left
  out. When no two markers in view agree, the body is found only if it was seen recently, from
  the marker nearest where it was.

When blur stops all the markers of a body from decoding, the body is followed through its
recovered markers and has `recovered` set; recovered markers count only then.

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

For objects with several markers, list them in `config.bodies`, or load a body file, before
creating the tracker; `bodyObservations()` then gives the bodies found in the last frame, with
body-to-camera poses. `compose()` and `inverse()` combine and reverse poses, for example to get
a marker's pose from its body's.

```cpp
config.bodies = arucotrack::loadBodies("grid.yml");
// ... create the tracker, then for each frame:
tracker.process(imageView, camera);
for (const auto& body : tracker.bodyObservations())
    use(body.id, body.pose);
```

`TrackerConfig` also sets the corner refinement, the largest threshold window and the number of
recovery frames, as described under "Moving markers", and the smallest marker side to look for
and how often to search the whole image, as described under "Speed". `rejectedCandidates()`
returns the outlines of the last frame that did not decode, only from where the tracker looked.

### Smoothing

The tracker reports each frame's poses as measured, so they jitter by the detection noise.
`PoseSmoother`, in `arucotrack/smoothing.h`, filters them over time, with a filter for each marker
ID and each body:

```cpp
arucotrack::PoseSmoother smoother;  // SmoothingSettings{} by default
// for each frame:
auto markers = tracker.process(imageView, camera);
auto bodies = tracker.bodyObservations();
smoother.apply(markers, frame.timestampSeconds);
smoother.apply(bodies, frame.timestampSeconds);
```

It is a One Euro filter, whose cutoff frequency rises with speed: still poses lose their jitter,
and moving ones lag little. In synthetic tests the defaults cut the jitter of a still pose by
more than half (1.7 mm to 0.7 mm, and 0.54 to 0.23 degrees), and a pose moving at 0.5 m/s and 90
degrees per second lagged by 5 mm and 0.9 degrees. `SmoothingSettings` trades one against the
other; a pose not seen for half a second starts afresh. `PoseFilter` smooths a single stream of
poses. In `track_demo`, `f` or `--smooth` smooths the poses drawn and printed.

### From another CMake project

Install the libraries, their headers and a CMake package to a folder of your choice:

```bash
cmake --install build --prefix /path/to/prefix   # add --config Release for Visual Studio builds
```

Then build the other project with `-DCMAKE_PREFIX_PATH=/path/to/prefix`, using the same OpenCV
(with vcpkg, the same toolchain file and triplet):

```cmake
find_package(arucotrack 0.1 REQUIRED)
target_link_libraries(my_app PRIVATE arucotrack::arucotrack)
```

`arucotrack::optitrack` adds the OptiTrack lens model, and `arucotrack::webcam`,
`arucotrack::images` and `arucotrack::video` the frame sources, which are installed only when the
apps are built.
Include their headers by file name, such as `#include "webcam_source.h"`. The libraries are
static and link OpenCV privately, so the package finds OpenCV 4.7+ again for your program to
link. Debug builds install with a `d` suffix, so both configurations can share a prefix. The apps
are not installed. `tests/package` is a small project of this kind, which CI builds.

The same targets work when this project is added with `add_subdirectory` or `FetchContent`; it
then adds no install rules unless `ARUCOTRACK_INSTALL` is on.

## Add another camera

- **Images:** implement `IFrameSource::grab()`. Return `NotReady` when a polled SDK has no new frame.
- **Lens:** implement `ICameraModel::pixelToNormalized()`, or use `StandardCameraModel` for OpenCV
  coefficients. For OptiTrack cameras, `loadMcal("system.mcal")` reads each camera's serial,
  image size and lens from a Motive calibration file; build an `OptiTrackCameraModel` from the
  `intrinsics` of the camera you use. Do not copy the values into `StandardIntrinsics`: they map
  distorted to undistorted points, the reverse of OpenCV's.
- **Example apps:** create the new source in `makeSource()` in `apps/app_common.h`.

| Path | Contents |
|---|---|
| `include/arucotrack/`, `src/` | Core library; no OpenCV types in public headers |
| `sources/webcam/`, `sources/images/`, `sources/video/` | Frame sources |
| `sources/optitrack/` | OptiTrack lens model and `.mcal` reader; the Camera SDK frame source will go here |
| `apps/` | `track_demo`, `calibrate`, `make_target`, `benchmark` |
| `tests/` | Ray-traced images with known poses; no camera needed |
| `tests/package/`, `cmake/` | A project built against the installed package; the package's template |

## Speed

Median time per frame from `./build/apps/benchmark` on an Apple silicon Mac with 10 OpenCV threads,
for one to ten markers. Add `--threads=1` for single-threaded times, which were about 2-3 times longer.

| Image | Plain background | Cluttered background |
|---|---|---|
| 1280x720 | 4-6 ms | 7-8 ms |
| 1920x1080 | 8-10 ms | 14-16 ms |
| 2048x2048 | 18-19 ms | 26-28 ms |

Those were measured before the tracker refined poses itself, in place of OpenCV's
`solvePnPRefineLM`; on an Intel Core i7-7700 with 4 threads, that took 2.5 to 4 ms off frames
with ten markers.

Nearly all of the time is OpenCV finding the markers. Working out a marker's pose takes a few
hundredths of a millisecond more: IPPE gives its two possible poses, and the tracker refines each
to the best fit of the corners in about 2.5 microseconds, where `solvePnPRefineLM` took about 90.
In the tests it ended where `solvePnPRefineLM` does when run to the end; with its usual limit of
20 steps, `solvePnPRefineLM` stopped once in 1,500 refinements, 5.5 degrees short of the best fit.

When no marker will be small in the image, `TrackerConfig::minMarkerSidePx` (or
`--min-side` in `track_demo` and `benchmark`) has OpenCV look for markers in a shrunk copy of the
image, so that a marker that size becomes 40 pixels across. On an Intel Core i7-7700 with 4
threads, `benchmark --min-side=64` (its markers are 90 pixels across) about halved the times,
with every marker still found:

| Image, cluttered background | Every size | From 64 px |
|---|---|---|
| 1280x720, 1 and 10 markers | 8.1 and 9.1 ms | 4.9 and 4.5 ms |
| 1920x1080, 1 and 10 markers | 17.4 and 18.4 ms | 7.8 and 8.2 ms |
| 2048x2048, 1 and 10 markers | 32.3 and 33.7 ms | 14.2 and 15.4 ms |

In the ray-traced tests the poses were as accurate as at full size, within 0.13 mm, and recovery
still followed blurred markers. Markers smaller than the setting may be missed. Below 58 pixels
it changes nothing: shrinking an image to more than 0.69 of its size, about 1/sqrt(2), put OpenCV's
corners 1.3 to 2.2 pixels off, and poses 4 to 7 mm off at 0.4 to 0.5 m. OpenCV also gives the
outlines it could not decode in the shrunk image's pixels, which the tracker scales back for
`rejectedCandidates()`.

While it follows markers, the tracker searches the whole image only every fifth frame
(`TrackerConfig::searchWholeImageEvery`, or `--search-every` in `track_demo` and `benchmark`; 1
searches it every frame). In between it looks only around where each marker found in the frame
before, or still followed by recovery, is heading (its outline, widened on every side by its side,
its moves since and the largest threshold window), and where the image changed since the frame
before, as it does when a marker comes into view. Regions that overlap become one, and if they
would cover more than half the image, as when the camera itself moves, the whole image is
searched. So it is when a marker found in the frame before is missing, in that same frame. In
the tests, corners came out within 0.0001 pixels of a search of every frame. On the i7-7700 with 4
threads, `benchmark` gave these mean times, with the markers standing still:

| Image, cluttered background | Every frame | Every 5 frames |
|---|---|---|
| 1280x720, 1 and 10 markers | 10.0 and 9.4 ms | 3.3 and 10.8 ms |
| 1920x1080, 1 and 10 markers | 17.9 and 18.8 ms | 5.1 and 13.0 ms |
| 2048x2048, 1 and 10 markers | 32.0 and 33.0 ms | 8.6 and 15.8 ms |

The frames in between took 1.6 to 2.5 ms for one marker. Ten markers spread over a 1280x720 image
cover more than half of it, so there the whole image was searched every frame.
This and `minMarkerSidePx` can be combined.

## Status

Built and tested on macOS (Apple silicon) using synthetic images, with Homebrew's OpenCV 4.13 and
the vcpkg build of OpenCV 4.14. The vcpkg build links OpenCV, libjpeg-turbo, libpng and zlib
statically, and otherwise only macOS system libraries. vcpkg puts each licence in
`vcpkg_installed/<triplet>/share/<package>/copyright`.

GitHub Actions builds the vcpkg version on Windows (x64), runs the tests, also with
AddressSanitizer, checks that the apps start, and builds a separate project against the
installed package, on every push to `dev`.

A live webcam has been tried only on Windows, with a Logitech BRIO. Media Foundation's hardware
transforms made it hang on opening, so the webcam source turns them off on Windows unless
`OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS` is already set. A failed read does not end the stream:
the source reports `NotReady` and keeps trying, and reports `End` only once reads have failed for
2 seconds in a row (`WebcamConfig::retrySeconds`), as when the camera is unplugged. It does not
reopen a camera that comes back.

### Video files

`--video=file` in `track_demo` and `calibrate`, or `VideoFileSource` from `arucotrack::video`,
plays back a recording as fast as the tracker takes it, each frame timed by the file, so
smoothing sees the real time between frames. The file's first frame need not be at 0 s: an MP4
from FFmpeg's H.264 encoder started at 0.133 s. Which files open depends on OpenCV's video
backends. The vcpkg build reads MP4 and the like through Media Foundation on Windows, and
everywhere Motion JPEG AVI files, which OpenCV reads itself; on Linux it reads nothing else, as it
has no FFmpeg or GStreamer. `VideoFileSource`'s second argument picks a backend by name, such as
`CV_MJPEG`. OpenCV's own Motion JPEG reader gives the time of the next frame after each read, and
the others that of the frame just read, so the source asks it before reading instead. Tried on
Windows only, with MP4 and AVI files written by OpenCV and FFmpeg.

Webcam frames are timed by the camera where its driver gives the capture time on the program's
steady clock, as Media Foundation does, and otherwise when they arrive, before decoding. The BRIO
gives such times, exactly 1/30 s apart, while its frames reach the program in pairs, from 3 to 82
ms apart. Smoothing needs the time between frames, so arrival times shook a steadily moving pose:
at 0.5 m/s, with the BRIO's recorded times, the filter lagged a steady 4.1 mm with the camera's
times, but from 2.5 to 12.8 mm, changing every frame, with arrival times. `track_demo`'s panel
says which times the webcam gives. Camera times are untried on Linux and macOS; where OpenCV
gives none, or gives them on another clock, the source uses arrival times.

Not yet tried: real OptiTrack calibrations. The `.mcal` reader is tested on a file made from the
fragments in OptiTrack's documentation, which shows no complete file, not on one exported by
Motive. It does not read the camera positions, whose units and direction the documentation does
not give. There is no Camera SDK frame source yet.

## Resources

- [Online ArUco marker generator](https://chev.me/arucogen/): makes markers of every type
  above, saved as SVG or printed to PDF from the browser. It was the reference for the list of
  marker types. Pass the same type to `--dict`, keep a white margin around the printed marker,
  and give the measured side of its black square as `--size-mm`. `make_target` writes the same
  markers as PNG files with the margin included.

## Licence

BSD 3-Clause. OpenCV 4.5+ is Apache 2.0; include its licence and third-party notices when
distributing.
