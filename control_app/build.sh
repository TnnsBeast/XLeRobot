#!/bin/bash
# Build "XLeRobot Control.app", the Mac app that runs teleop sessions (see
# README.md). Usage: ./build.sh [--install]   (--install also copies it to
# ~/Applications, so Spotlight and Launchpad find it)
set -euo pipefail
cd "$(dirname "$0")"
APP="XLeRobot Control.app"
BIN="$APP/Contents/MacOS/XLeRobotControl"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# -disable-sandbox: the compiler runs the @Observable macro in its own
# sandbox, which fails inside another sandbox (such as Claude's).
xcrun --sdk macosx swiftc -O -target arm64-apple-macos26.0 -swift-version 5 -parse-as-library -disable-sandbox \
    -module-name XLeRobotControl -o "$BIN" Sources/*.swift

# Pictures for the calibration page (made by tools/make_calibration_images.py).
cp -R Resources/Calibration "$APP/Contents/Resources/"

# The icon, drawn by the app itself.
ICONSET=$(mktemp -d)/AppIcon.iconset
mkdir -p "$ICONSET"
"$BIN" --icon "$ICONSET/icon_512x512@2x.png"
for size in 16 32 128 256 512; do
    sips -z $size $size "$ICONSET/icon_512x512@2x.png" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
    double=$((size * 2))
    [ $size -lt 512 ] && sips -z $double $double "$ICONSET/icon_512x512@2x.png" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>com.neilchulani.XLeRobotControl</string>
    <key>CFBundleName</key><string>XLeRobot Control</string>
    <key>CFBundleDisplayName</key><string>XLeRobot Control</string>
    <key>CFBundleExecutable</key><string>XLeRobotControl</string>
    <key>CFBundleIconFile</key><string>AppIcon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSMinimumSystemVersion</key><string>26.0</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSLocalNetworkUsageDescription</key><string>XLeRobot Control runs the teleop bridge, which the Vision Pro connects to over your network.</string>
    <key>NSBonjourServices</key><array><string>_xleteleop._tcp</string></array>
</dict>
</plist>
PLIST

# Signed with the developer certificate if there is one, so macOS remembers
# its permissions (local network) across rebuilds.
IDENTITY=$(security find-identity -v -p codesigning 2>/dev/null | awk -F'"' '/Apple Development/ {print $2; exit}')
if [ -n "$IDENTITY" ] && codesign --force --sign "$IDENTITY" --timestamp=none "$APP" 2>/dev/null; then
    echo "Signed with $IDENTITY"
else
    codesign --force --sign - --timestamp=none "$APP"
    echo "Signed ad hoc"
fi
echo "Built $(pwd)/$APP"

if [ "${1:-}" = "--install" ]; then
    mkdir -p "$HOME/Applications"
    rm -rf "$HOME/Applications/$APP"
    cp -R "$APP" "$HOME/Applications/"
    echo "Installed in ~/Applications"
fi
