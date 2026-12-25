#!/usr/bin/env bash
# Configure and build ArUco-Tracker (Release).
#   bash build.sh [build-dir]        default: <repo>/build
# Windows (Git Bash): uses the CMake, MSVC and vcpkg that ship with the newest Visual Studio,
#   because none of them is on PATH. Set VCPKG_ROOT to use another vcpkg checkout instead.
# macOS: uses Homebrew's cmake, ninja and opencv, as in the README (development only).
set -euo pipefail

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
build=${1:-$repo/build}
cd "$repo"

case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*)
    vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    vs=$("$vswhere" -latest -products '*' \
      -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 \
      -property installationPath | tr -d '\r')
    if [ -z "$vs" ]; then
      echo "error: no Visual Studio with the C++ x64 tools found" >&2
      exit 1
    fi
    vs=$(cygpath -u "$vs")
    # This CMake knows this Visual Studio's generator; an older CMake may not.
    export PATH="$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin:$PATH"
    export VCPKG_ROOT="${VCPKG_ROOT:-$(cygpath -m "$vs/VC/vcpkg")}"
    export VCPKG_DISABLE_METRICS=1
    echo "Visual Studio: $vs"
    echo "vcpkg:         $VCPKG_ROOT"
    # The first configure compiles OpenCV (about 25 minutes); later ones restore it from
    # vcpkg's binary cache in %LOCALAPPDATA%\vcpkg\archives (about 2 minutes for a new folder).
    cmake -S . -B "$build" -A x64 \
      -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
    cmake --build "$build" --config Release --parallel
    echo "apps: $build/apps/Release"
    ;;
  Darwin)
    cmake -S . -B "$build" -G Ninja
    cmake --build "$build"
    echo "apps: $build/apps"
    ;;
  *)
    echo "error: no build recipe for $(uname -s); see README.md" >&2
    exit 1
    ;;
esac
