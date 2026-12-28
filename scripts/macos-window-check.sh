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
// With "all", list every window it owns, on screen or not, and exit 0.
let pid = Int32(CommandLine.arguments[1])!
let listAll = CommandLine.arguments.count > 2 && CommandLine.arguments[2] == "all"
let options: CGWindowListOption = listAll ? [.optionAll] : [.optionOnScreenOnly, .excludeDesktopElements]
let windows = CGWindowListCopyWindowInfo(options, kCGNullWindowID) as? [[String: Any]] ?? []
let owned = windows.filter { ($0[kCGWindowOwnerPID as String] as? Int32) == pid }
if listAll {
    if owned.isEmpty { print("(the app owns no windows)") }
    for w in owned {
        print("layer \(w[kCGWindowLayer as String] ?? "?")",
              "onscreen \(w[kCGWindowIsOnscreen as String] ?? false)",
              "alpha \(w[kCGWindowAlpha as String] ?? "?")",
              "bounds \(w[kCGWindowBounds as String] ?? "?")")
    }
    exit(0)
}
let mine = owned.filter { ($0[kCGWindowLayer as String] as? Int) == 0 }
for w in mine { print("on screen:", w[kCGWindowBounds as String] ?? "?") }
exit(mine.isEmpty ? 1 : 0)
SWIFT
swiftc -O -o "$WORK/windows" "$WORK/windows.swift"

"$BIN" > "$WORK/app.log" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

# On failure: what the app printed, which windows it owns, what macOS logged
# about it (WebKit, AppKit), and a screenshot. DIAG_DIR keeps them for upload.
DIAG="${DIAG_DIR:-$WORK/diag}"
diagnose() {
  mkdir -p "$DIAG"
  echo "--- app output"; cat "$WORK/app.log"; cp "$WORK/app.log" "$DIAG/"
  echo "--- windows the app owns"; "$WORK/windows" "$PID" all || true
  log show --last 3m --style compact --info --debug \
    --predicate "processID == $PID OR process CONTAINS[c] \"webkit\" OR process CONTAINS[c] \"WebContent\"" \
    > "$DIAG/system.log" 2>&1 || true
  echo "--- system log about the app (last 80 of $(wc -l < "$DIAG/system.log") lines)"
  grep -v -E '^Timestamp|^Filtering' "$DIAG/system.log" | tail -80 || true
  screencapture -x "$DIAG/screen.png" 2>/dev/null || true
}

for i in $(seq 1 30); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "::error::the app exited before showing a window"
    diagnose
    exit 1
  fi
  if "$WORK/windows" "$PID"; then
    echo "window on screen after ${i}s"
    echo "--- the app's output so far ($(wc -l < "$WORK/app.log") lines)"
    # Without MoltenVK's list of Vulkan extensions.
    grep -v -E '^[[:space:]]+VK_' "$WORK/app.log" | head -n 25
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
diagnose
exit 1
