---
name: run-aruco-tracker
description: Build and run the ArUco-Tracker apps (track_demo, make_target, calibrate, benchmark) and drive them to a visible result. Use this whenever you are asked to run, start, launch, build, try, demo or screenshot this program or any of its apps, to check that a change works in the real apps rather than only in tests, to run its tests or benchmark, or to track markers from a webcam, an image folder or a video file, on Windows or macOS.
---

# Run ArUco-Tracker

A C++17 library that finds ArUco markers and estimates their poses, plus four command-line apps
in `apps/`. OpenCV 4.7+ comes from vcpkg (pinned by `builtin-baseline` in `vcpkg.json`), or from
Homebrew for macOS development. Run the scripts below from the repository root with `bash`
(Git Bash on Windows).

## 1. Build

```bash
bash .claude/skills/run-aruco-tracker/scripts/build.sh
```

Run it in the background: the first configure on a machine compiles OpenCV and its codecs
through vcpkg, which took 25 minutes, 22 of them for OpenCV. vcpkg keeps the results in its
binary cache (`%LOCALAPPDATA%\vcpkg\archives` on Windows), keyed on the compiler version. With
the same Visual Studio, a fresh build folder then configures in about 2 minutes, and
reconfiguring an existing one takes seconds; the build itself takes under a minute. CMake
prints only `Running vcpkg install` until vcpkg finishes, and vcpkg's log,
`build/vcpkg-manifest-install.log`, appears only then.

On Windows, CMake, the compiler and vcpkg are not on PATH. The script finds the newest Visual
Studio that has the C++ x64 tools with `vswhere` and uses the CMake and vcpkg inside it: that
CMake knows its own Visual Studio generator, while an older one may not. Set `VCPKG_ROOT` first
to use a separate vcpkg checkout instead, as the GitHub Actions workflow does. The triplet is
`x64-windows`, so OpenCV is a set of DLLs that the build copies next to the apps in
`build/apps/Release/`.

Other projects' builds may be running on the same machine (MSBuild and `cl.exe` processes that
are not yours). Leave them alone; they only slow this one down.

Then run the tests, which use ray-traced images and need no camera. There are 37, and with
`-j 4` they take 30 to 45 seconds; the slowest, `flat_body_ambiguity` and `book_body_ambiguity`,
ray-trace 36 frames each:

```bash
ctest --test-dir build -C Release -j 4 --output-on-failure   # drop -C Release on macOS
```

On Windows `ctest` is next to the CMake the script used, in
`<Visual Studio>/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin`; put that on PATH first.

To check the CMake package as CI does, install to a prefix and build `tests/package` against it
with the OpenCV already in `build/vcpkg_installed`; `package_test` prints `package ok`. Configure
it again after installing another configuration: a project configured before the Debug install
links the Release libraries in Debug and fails with `LNK2038` mismatches.

```bash
cmake --install build --config Release --prefix install
cmake -S tests/package -B build-package -A x64 \
  -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" \
  -DVCPKG_INSTALLED_DIR="$(pwd -W)/build/vcpkg_installed" -DCMAKE_PREFIX_PATH="$(pwd -W)/install"
cmake --build build-package --config Release && build-package/Release/package_test.exe
```

To look for memory errors, as CI does, build a second folder with AddressSanitizer: the same
configure as `build.sh` plus `-DARUCOTRACK_SANITIZE=ON`, in `build-asan`. Its first configure
took 5 minutes here, most of it vcpkg restoring OpenCV. The tests need the sanitizer's DLL,
`clang_rt.asan_dynamic-x86_64.dll`, from the folder of the `cl.exe` that built them. A Visual
Studio build records that path in `build-asan/CMakeFiles/<version>/CMakeCXXCompiler.cmake`, not
in `CMakeCache.txt`. Without the DLL on `PATH` every test hangs at start, waiting on a "DLL not
found" dialog, so always pass `--timeout`:

```bash
compiler=$(sed -n 's/^set(CMAKE_CXX_COMPILER "\(.*\)")$/\1/p' build-asan/CMakeFiles/*/CMakeCXXCompiler.cmake | head -n 1)
export PATH="$(cygpath -u "$(dirname "$compiler")"):$PATH"
ctest --test-dir build-asan -C Release -j 4 --timeout 600 --output-on-failure
```

Every test passed under it, the full set in 12 minutes (with other work on the machine) rather
than 45 seconds: the sanitizer slows the tests' ray tracer tenfold. CI leaves out the six slowest (`-E
'ambiguity|history_prevents_flips|recovers_blurred_markers|follows_long_motion|searches_near_markers'`), about 3
minutes; `searches_near_markers` alone took 5.5 minutes under the sanitizer.

## 2. Drive it without a camera

```bash
bash .claude/skills/run-aruco-tracker/scripts/smoke.sh
```

It prints marker 7 with `make_target`, checks that `calibrate` starts, tracks the marker from an
image folder with `track_demo --headless`, and requires a CSV pose row for ID 7 in frame 0, the
same check as CI. It also saves the annotated frame as
`build/smoke/annotated/frame_000000.png`. Open that image and look at it: the marker should have
a yellow outline, a red X axis to the right and a green Y axis upwards from its centre, and
`ID 7 (ambiguous)` with its position and rotation above it, under a red `UNCALIBRATED` label.
The blue Z axis points at the camera, so it shows only as a dot. A missing outline means
detection failed even if a row printed.

Expected, not errors: the `warning: no --calib file` line (without a calibration `track_demo`
assumes a 60 degree field of view, so distances are only rough), and `ambiguous` set to 1,
because a single marker seen face-on fits two poses equally well.

Then it prints a 3x2 grid of markers 10 to 15 with `make_target --grid`, which also writes the
body file `build/smoke/grid.yml`, tracks the grid with `--bodies`, and requires six `marker` rows
and a `body` row for body 4 (the CSV's last column, `kind`, tells them apart), as CI does too.
In `build/smoke/grid-annotated/frame_000000.png` each marker has its own outline, axes and
`(ambiguous)` label, and the body has longer arrows from the grid's centre, red to the right and
green upwards, with `body 4, 6 markers` and no `(ambiguous)`: six markers spread out settle it.

## 3. The apps

Executables are in `build/apps/Release/*.exe` on Windows and `build/apps/` on macOS. Every app
takes `--help`. Options need the `--name=value` form: with `--name value` the option gets the
value `true`, so `--id 3` fails with `can not convert: [true] to [int]`, and `--out marker.png`
tries to write a file called `true` and fails with `could not find a writer for the specified
extension`.

| App | What to run | Needs a person? |
|---|---|---|
| `make_target` | `--id=0 --size-mm=50 --out=marker.png`; `--grid=3x2 --out=grid.png` for a grid and its body file `grid.yml`; `--board --out=board.png` for the calibration board | No |
| `track_demo` | `--images=<folder> --headless` for CSV; `--video=<file>` instead of `--images` for a recording; `--bodies=grid.yml` to track a grid as one body; `--smooth` to filter poses over time; `--mcal=<file>` (with `--mcal-camera=<serial>` if it has several) for images from an OptiTrack camera; `--save=<existing folder>` for annotated frames; `--min-side=<px>` to look only for markers at least that size, about twice as fast; `--search-every=<n>` to search the whole image only every n frames (5 by default) and in between near the markers found and where the image changed; no `--images` for the webcam window | Only for the webcam |
| `calibrate` | `--square-mm=35 --out=camera.yml`; Space captures a view, Enter finishes, Esc or the close button cancels; `--images=<folder>` uses every image with no window and prints the ± of each value, the views it left out and the share of the image covered; `--video=<file>` takes a view every `--video-step=0.5` seconds, also with no window | Yes for the webcam: someone moves a printed board |
| `benchmark` | `--frames=20` for a quick run (about 10 seconds); `--threads=1` for single-threaded times; `--min-side=64` for times with `TrackerConfig::minMarkerSidePx` (its markers are 90 px); `--search-every=5` for times with `TrackerConfig::searchWholeImageEvery`, where the mean, not the median, counts the whole-image frames | No |

`make_target` and `track_demo` take `--dict=<type>` for the marker type: 22 types, from `4x4_50`
to `7x7_1000`, plus `aruco_original`, `aruco_mip_36h12` and four AprilTag families. `--help` and
an unknown name both list them all, and the README's "Marker types" section explains them. To
check a type end to end, make a marker with `make_target --dict=<type>` into an empty folder and
track that folder with the same `--dict`; a different type finds nothing.

Webcam and image options shared by `track_demo` and `calibrate`: `--camera=<index>` (default 0),
`--width=` and `--height=` (default 1280x720), `--images=<folder>` of PNG, JPEG or BMP files read
in name order, numbers by value (`frame_2` before `frame_10`), at 30 frames per second of
timestamps, and `--video=<file>`, timed by the file. To make a test video from an image, FFmpeg
works: `ffmpeg -loop 1 -i grid.png -t 2 -r 30 -c:v libx264 -pix_fmt yuv420p grid.mp4`. A video
with the board only turning flat in the image, never tilted, gives `calibrate` a meaningless lens
(fx in the hundreds of thousands) without a warning; tilt the board.

### Live webcam

On Windows, `WebcamSource` sets `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` before it opens the
camera, unless that variable is already set. With Media Foundation's hardware transforms on,
opening a Logitech BRIO on Intel HD Graphics 630 never returned; with them off it opens in
under a second and streamed about 27 frames per second. Turning off OpenCV's D3D11 acceleration
(`CAP_PROP_HW_ACCELERATION`) does not stop the hang; only this variable does. If a camera hangs
anyway, the program prints nothing at all, not even the `no --calib file` warning, because the
camera opens before that line. Add `OPENCV_LOG_LEVEL=DEBUG` to see where: in this hang the log
ends at `initStream ... MFVideoFormat_RGB32` with no `grabbed frame` lines after it, and setting
the variable to 1 brings it back.

Webcam timestamps come from the camera when its driver gives them on `steady_clock`'s clock, and
otherwise from the frame's arrival (`sources/webcam/capture_clock.h`); the panel's `camera` row
ends with `timed by the camera` or `timed on arrival`. With the BRIO on Media Foundation they came
from the camera, exactly 33.3 ms apart, 40 to 120 ms before the frame reached the program, while
frames arrived in pairs. To see the times without a marker in view, a short program on
`WebcamSource` printing `frame.timestampSeconds` and `usingCameraTimes()` is quickest:
`track_demo --headless` prints rows only for markers it finds.

`track_demo` with no `--images` opens camera 0 and a window called `track_demo`; Esc, `q` or
the window's close button quits, normally, so the camera's settings are put back. OpenCV only
hides a closed window and reports no key, so `app::WindowWatch` in `apps/app_common.h` watches
for it; posting `WM_CLOSE` to the window, as the close button does, tests it without a person. It finds only markers of the type given by `--dict` (default `4x4_50`), printed or on a
phone screen. The window shows the user's camera, so let them look at it rather than taking
screenshots, and do not leave it running unattended: start it only when they are there, or
give them the command.

To check the camera without a window, stop after a number of frames:

```bash
build/apps/Release/track_demo --headless --frames=90
```

It prints one CSV row per marker per frame, and with `--bodies` one per body after them; the
last column, `kind`, says `marker` or `body`. Add
`OPENCV_LOG_LEVEL=DEBUG` and count `grabbed frame` lines to prove frames arrive when no marker is
in view. A camera that cannot be opened ends it with `error: cannot open camera 0`. Prefer
`--frames` to `timeout`: `--exposure` and `--gain` change the camera itself, which `track_demo`
puts back when it exits normally or on Ctrl+C or Ctrl+Break, but not when it is killed, and
`timeout`, `TaskStop` and Git Bash's `kill` all kill it. A camera left on manual exposure then
gives dark or blurred images in every program until its exposure is set back to automatic, for
example with the camera maker's app. Git Bash cannot send Ctrl+C to a Windows program; a test of
the Ctrl+C path needs `GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid)` on a child started with
`CREATE_NEW_PROCESS_GROUP`.

### The window's controls

The status panel shows each setting with its keys; `h` lists them all. Keys are letters and
punctuation (`d r w k c e [ ] - = s h`, space), which the background computer-use tools cannot
send, so to try them either get full-screen control approved or ask the user to press them. To
look at the window without a camera, make an image sequence and open it with `--images`: the
window stays on the last image. Markers recovered through blur have orange outlines and
`(recovered)` in their labels; `c` draws the undecoded outlines in magenta.

To show recovery headless, make a sequence of a marker that is sharp in its first frame and
smeared in the rest, by more than about one cell, and compare the CSV with and without
`--recovery-frames=0`: with recovery every frame has a row, with `recovered` set to 1 after the
first; without it only the first frame has one. Recovery fits the marker's pattern, smeared by
motion, to the image (`src/align_marker.cpp`), so the smear must be along a straight line.

Pass `--calib=camera.yml` from `calibrate` for real distances; its image size must match the
camera's, or `track_demo` stops with an error naming both sizes.

## If something fails

- **vcpkg cannot find the baseline commit:** it needs network access to fetch the
  `microsoft/vcpkg` registry at the commit pinned in `vcpkg.json`.
- **No Visual Studio found:** install Visual Studio or its Build Tools with the "Desktop
  development with C++" workload, which includes CMake and vcpkg.
- **`follows_long_motion` or `recovers_blurred_markers` fails:** recovery loses a blurred marker, or
  follows something else. The thresholds at the top of `src/align_marker.cpp` decide what counts
  as the marker: its correlation with the pattern, its contrast, and a smear no longer than its
  motion allows. Loosening them finds more, but also more markers that have gone.
- **`smallest_marker_side` fails after an OpenCV upgrade:** `minMarkerSidePx` relies on how
  OpenCV 4.14's ArUco3 mode behaves: corners are wrong when it shrinks the image to more than
  1/sqrt(2) of its size, and the outlines it could not decode come back in the shrunk image's
  pixels, which `detect()` in `src/tracker.cpp` scales back for `rejectedCandidates()`. If OpenCV
  now scales them itself, remove the scaling.
- **`searches_near_markers` fails:** if marker 9 is not found from frame 2, `changedRegions()` in
  `src/tracker.cpp` missed the change it makes to the image; if the
  moving marker's corners differ, its region was too tight for the threshold windows.
- **`pose_refinement` fails:** it checks `refinePose` in `src/refine_pose.cpp`, which replaced
  OpenCV's `solvePnPRefineLM`, against `solvePnPRefineLM` run to the end. A worse cost means the
  refinement stops early or its Jacobian is wrong; poses apart at the same cost mean the test's
  starts reach a different minimum.
- **macOS:** the steps come from the README and have not been run by this skill. Install with
  `brew install cmake ninja opencv`. Builds against Homebrew's OpenCV are for development only,
  because it links a GPL FFmpeg. On first webcam use macOS asks for camera access for the app
  that started the program.
