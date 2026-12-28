#!/usr/bin/env bash
# Launch a FrameScale AI .app and check that its window comes on screen within
# 30 seconds (issue #2: the app could keep running with no window at all).
# macOS only. CGWindowListCopyWindowInfo reports a window's owner and bounds
# without Accessibility or Screen Recording permission.
set -euo pipefail
APP="${1:?usage: macos-window-check.sh <path to FrameScale AI.app>}"
BIN="$APP/Contents/MacOS/framescale"
WORK="$(mktemp -d)"

cat > "$WORK/windows.swift" <<'SWIFT'
import CoreGraphics
import Foundation

// Exit 0 if the process has a normal (layer 0) window on screen.
let pid = Int32(CommandLine.arguments[1])!
let all = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
    as? [[String: Any]] ?? []
let mine = all.filter {
    ($0[kCGWindowOwnerPID as String] as? Int32) == pid && ($0[kCGWindowLayer as String] as? Int) == 0
}
for w in mine { print("on screen:", w[kCGWindowBounds as String] ?? "?") }
exit(mine.isEmpty ? 1 : 0)
SWIFT
swiftc -O -o "$WORK/windows" "$WORK/windows.swift"

"$BIN" > "$WORK/app.log" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

for i in $(seq 1 30); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "::error::the app exited before showing a window"
    cat "$WORK/app.log"
    exit 1
  fi
  if "$WORK/windows" "$PID"; then
    echo "window on screen after ${i}s"
    # The UI should have shown it; the host's fallback doing it means the UI
    # never got to its first paint.
    if grep -q "didn't show the window in time" "$WORK/app.log"; then
      echo "::warning::the UI didn't show the window; the host's fallback did"
    fi
    exit 0
  fi
  sleep 1
done
echo "::error::no window on screen after 30 s"
cat "$WORK/app.log"
exit 1
