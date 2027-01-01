#!/usr/bin/env bash
# Install FrameScale AI with site/install.sh on a clean Linux system, as a
# normal user and through a pipe, the way people do. Checks that the app's
# window opens, that the menu entry starts it, and that a second run updates it.
#
#   scripts/linux-install-check.sh ubuntu:24.04   in a container (docker or podman)
#   scripts/linux-install-check.sh --here         on this machine: only in CI
#
# The system gets what every desktop comes with (FUSE, Mesa, GTK 3 and a few
# libraries that AppImages expect from the system) and a virtual screen.
# APPIMAGE=<file> makes a container install that file instead of downloading
# the release's AppImage.
set -euo pipefail

if [ "${1:-}" != "--inside" ]; then
  IMAGE="${1:?usage: linux-install-check.sh <container image> | --here}"
  ROOT="$(cd "$(dirname "$0")/.." && pwd)"
  if [ "$IMAGE" = "--here" ]; then
    [ -n "${GITHUB_ACTIONS:-}" ] || { echo "--here adds packages and a user to this machine: only in CI"; exit 1; }
    sudo cp "$ROOT/site/install.sh" /install.sh
    sudo cp "$ROOT/scripts/linux-install-check.sh" /check.sh
    exec sudo bash /check.sh --inside
  fi
  if docker info >/dev/null 2>&1; then ENGINE=docker; else ENGINE=podman; fi
  # FUSE, which every AppImage needs, has to be allowed in a container.
  ARGS=(--rm --init --device /dev/fuse --cap-add SYS_ADMIN --security-opt label=disable --security-opt apparmor=unconfined
    -v "$ROOT/site/install.sh:/install.sh:ro" -v "$ROOT/scripts/linux-install-check.sh:/check.sh:ro")
  [ -z "${APPIMAGE:-}" ] || ARGS+=(-v "$(realpath "$APPIMAGE"):/local.AppImage:ro")
  exec "$ENGINE" run "${ARGS[@]}" "$IMAGE" bash /check.sh --inside
fi

fail() {
  echo "::error::$*"
  [ ! -f /tmp/app.log ] || tail -n 40 /tmp/app.log
  exit 1
}

if [ "$(id -u)" = 0 ]; then
  . /etc/os-release
  echo "== $PRETTY_NAME"
  # Only the download tool the system itself comes with: wget on Debian and
  # Ubuntu, curl elsewhere.
  if command -v Xvfb && command -v xwininfo && command -v desktop-file-validate; then
    : # an image that is already set up
  elif command -v apt-get >/dev/null; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends wget ca-certificates fuse3 procps \
      libvulkan1 mesa-vulkan-drivers libgl1-mesa-dri libegl1 libgles2 libgl1 libgbm1 libgtk-3-0 libgpg-error0 fonts-dejavu-core \
      xvfb x11-utils dbus desktop-file-utils
  elif command -v dnf >/dev/null; then
    dnf install -y -q --setopt=install_weak_deps=False curl fuse3 procps-ng \
      vulkan-loader mesa-vulkan-drivers mesa-dri-drivers mesa-libEGL mesa-libGL mesa-libgbm libglvnd-gles gtk3 dejavu-sans-fonts \
      xorg-x11-server-Xvfb xwininfo dbus-daemon desktop-file-utils
  elif command -v zypper >/dev/null; then
    zypper -q --non-interactive install --no-recommends curl fuse3 procps shadow \
      libvulkan1 Mesa-dri Mesa-libEGL1 Mesa-libGL1 libgbm1 libgtk-3-0 dejavu-fonts \
      xorg-x11-server-Xvfb xwininfo dbus-1 dbus-1-daemon desktop-file-utils
  elif command -v pacman >/dev/null; then
    pacman -Syu --noconfirm --needed -q fuse3 procps-ng vulkan-icd-loader mesa gtk3 ttf-dejavu \
      xorg-server-xvfb xorg-xwininfo dbus desktop-file-utils
  fi >/tmp/setup.log 2>&1 || { tail -n 20 /tmp/setup.log; fail "couldn't set up the test system"; }
  id tester >/dev/null 2>&1 || useradd -m -s /bin/bash tester
  if [ -e /local.AppImage ]; then
    # Hand out the local file for the AppImage's address; the rest is real.
    tool=$(command -v curl || command -v wget)
    mv "$tool" "$tool.real"
    printf '#!/bin/bash\nout=""; for a; do case "$prev" in -o|-O) out=$a ;; esac; prev=$a; done\ncase "$*" in *.AppImage*) cp /local.AppImage "$out" ;; *) exec %s.real "$@" ;; esac\n' "$tool" >"$tool"
    chmod 755 "$tool"
  fi
  # A clean environment, without what CI and sudo leave in it.
  exec runuser -u tester -- env -i HOME=/home/tester USER=tester PATH="$PATH" LANG=C.UTF-8 ${GITHUB_ACTIONS:+GITHUB_ACTIONS=true} \
    dbus-run-session -- bash /check.sh --inside
fi

cd ~
export DISPLAY=:7
Xvfb :7 -screen 0 1280x900x24 >/dev/null 2>&1 &
sleep 1
APP=~/.local/bin/framescale
MENU=~/.local/share/applications/"FrameScale AI.desktop"
window() { # wait until the app's window is on screen
  for _ in $(seq 1 45); do
    if [[ "$(xwininfo -name "FrameScale AI" 2>/dev/null)" == *IsViewable* ]]; then echo "ok: $1"; return; fi
    sleep 1
  done
  timeout 15 "$APP" >/tmp/app.log 2>&1 || true
  fail "no window after 45 seconds ($1)"
}
stop() { # only the app, as closing it does. The process that serves the AppImage's files has the same name, and ends by itself.
  local pid
  for pid in $(pgrep -u tester -x framescale); do
    [[ "$(readlink "/proc/$pid/exe")" != */.mount_*/usr/bin/framescale ]] || kill "$pid"
  done
  for _ in $(seq 1 40); do pgrep -u tester -x framescale >/dev/null || return 0; sleep 0.5; done
  pgrep -a -u tester || true
  fail "the app, or a helper program it started, is still running after 20 seconds"
}

bash </install.sh || fail "the installer failed"
window "installed, and the window opens"

[ -x "$APP" ] || fail "$APP is missing"
desktop-file-validate "$MENU" || fail "the menu entry isn't valid"
grep -qx "Exec=\"$APP\"" "$MENU" || fail "the menu entry starts something else: $(grep ^Exec "$MENU")"
[ -s ~/.local/share/icons/hicolor/128x128/apps/"$(sed -n 's/^Icon=//p' "$MENU")".png ] || fail "the menu entry's icon is missing"
echo "ok: menu entry and icon"

bash </install.sh >/tmp/second.log 2>&1 || { cat /tmp/second.log; fail "the second run, with the app open, failed"; }
pgrep -u tester -x framescale >/dev/null || fail "the second run stopped the running app"
grep -q "close it and start it again" /tmp/second.log || fail "the second run doesn't say that the old version is still open"
[ -z "$(find ~/.local/bin -name '.framescale-*')" ] || fail "leftovers in ~/.local/bin"
echo "ok: a second run updates it and leaves the running app alone"

stop
bash -c "$(sed -n 's/^Exec=//p' "$MENU")" >/tmp/app.log 2>&1 &
window "started from the menu entry"
for _ in $(seq 1 60); do ! grep -q 'usable encoders.*libx264' /tmp/app.log || break; sleep 0.5; done
grep -q 'usable encoders.*libx264' /tmp/app.log || fail "the app can't run its FFmpeg"
echo "ok: the app runs its FFmpeg"
stop
! pgrep -a -u tester '^(framescale-|fs-worker|ffmpeg|ffprobe)' || fail "helper programs left running"
echo "all good on $(. /etc/os-release; echo "$PRETTY_NAME")"
