#!/bin/sh
# Wrap the built mtplx-app (and mtplx-rs beside it) in a minimal macOS app
# bundle, so the window has a bundle id: Spaces, the Dock and screen tools
# then treat it as an app. Usage: tools/app/bundle.sh [debug|release] [out-dir]
set -eu
profile="${1:-debug}"
out="${2:-target/bundle}"
here="$(cd "$(dirname "$0")/../.." && pwd)"
bin="${CARGO_TARGET_DIR:-$here/target}/$profile"
app="$out/MTPLX.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$bin/mtplx-app" "$app/Contents/MacOS/mtplx-app"
if [ -f "$bin/mtplx-rs" ]; then cp "$bin/mtplx-rs" "$app/Contents/MacOS/mtplx-rs"; fi
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>dev.mtplx.rust-app</string>
  <key>CFBundleName</key><string>MTPLX</string>
  <key>CFBundleExecutable</key><string>mtplx-app</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
echo "$app"
