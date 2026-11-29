#!/usr/bin/env bash
# Build a self-contained AppImage of the PYBEMCS-3D GUI.
#
# usage: build_appimage.sh BUILD_DIR OUT_DIR VERSION
#   Run inside the conda environment used for the build ($CONDA_PREFIX):
#   Qt, VTK and OpenCASCADE are bundled from it with linuxdeploy.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$(realpath "$1")"; out="$(realpath -m "$2")"; version="$3"
env="${CONDA_PREFIX:?activate the build environment first}"

mkdir -p "$out/tools"
fetch() {
    [[ -x "$out/tools/$1" ]] || { curl -fsSL -o "$out/tools/$1" "$2"; chmod +x "$out/tools/$1"; }
}
fetch linuxdeploy-x86_64.AppImage \
    https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-x86_64.AppImage
fetch linuxdeploy-plugin-qt-x86_64.AppImage \
    https://github.com/linuxdeploy/linuxdeploy-plugin-qt/releases/download/continuous/linuxdeploy-plugin-qt-x86_64.AppImage

app="$out/AppDir"
rm -rf "$app"
mkdir -p "$app/usr/bin" "$app/usr/share/applications" "$app/usr/share/icons/hicolor/256x256/apps"
install -m 755 "$build/PYBEMCS3D" "$app/usr/bin/PYBEMCS3D"
install -m 644 "$here/pybemcs3d.png" "$app/usr/share/icons/hicolor/256x256/apps/pybemcs3d.png"
cat > "$app/usr/share/applications/pybemcs3d.desktop" <<ENTRY
[Desktop Entry]
Type=Application
Name=PYBEMCS-3D
GenericName=Ion Optics Simulator
Comment=3D beam extraction, sputtering and grid erosion simulation
Exec=PYBEMCS3D
Icon=pybemcs3d
Terminal=false
Categories=Science;Physics;Education;
ENTRY

export LD_LIBRARY_PATH="$env/lib:${LD_LIBRARY_PATH:-}"
export QMAKE="$(command -v qmake6 || command -v qmake)"
export APPIMAGE_EXTRACT_AND_RUN=1          # no FUSE needed (CI)
export LDAI_OUTPUT="$out/PYBEMCS-3D_v${version}-linux-x86_64.AppImage"
export VERSION="$version"
cd "$out"
# Pass 1: bundle the binary, its libraries and the Qt plugins
"$out/tools/linuxdeploy-x86_64.AppImage" --appdir "$app" \
    --desktop-file "$app/usr/share/applications/pybemcs3d.desktop" \
    --icon-file "$app/usr/share/icons/hicolor/256x256/apps/pybemcs3d.png" \
    --library "$env/lib/libstdc++.so.6" --library "$env/lib/libgomp.so.1" \
    --library "$env/lib/libxcb-cursor.so.0" \
    --plugin qt
# conda-forge's Qt reads qt6.conf, not the qt.conf written by the Qt plugin;
# without it the platform plugins (xcb) are not found
cp "$app/usr/bin/qt.conf" "$app/usr/bin/qt6.conf"
# When run as an AppImage, Qt reports the .AppImage file as the application
# path ($APPIMAGE), so qt6.conf inside the image is not found either: launch
# through a small AppRun that points Qt at the bundled plugins.
rm -f "$app/AppRun"
cat > "$app/AppRun" <<'APPRUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export QT_PLUGIN_PATH="$HERE/usr/plugins"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec "$HERE/usr/bin/PYBEMCS3D" "$@"
APPRUN
chmod 755 "$app/AppRun"
# Pass 2: package
"$out/tools/linuxdeploy-x86_64.AppImage" --appdir "$app" --output appimage
echo "AppImage: $LDAI_OUTPUT"
