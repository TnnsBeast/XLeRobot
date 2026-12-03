#!/bin/bash
# Build blur_background, the tool that blurs the room behind you in demo
# videos (see main.swift). It's separate from the camera helper app, because
# rebuilding that app makes macOS ask for camera access again.
set -euo pipefail
cd "$(dirname "$0")"
xcrun --sdk macosx swiftc -O -target arm64-apple-macos14.0 -o blur_background main.swift
echo "Built $(pwd)/blur_background"
