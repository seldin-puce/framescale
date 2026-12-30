#!/bin/bash
# FrameScale AI installer for macOS and Linux:
#   curl -fsSL https://framescale.org/install.sh | bash
#   wget -qO- https://framescale.org/install.sh | bash
#
# macOS: downloads the latest release's .dmg for this Mac (Apple Silicon or
# Intel) from GitHub, copies the app into /Applications and opens it. Files
# fetched with curl aren't flagged as "downloaded from the internet", so macOS
# opens the app without the "can't be verified" prompt the browser download
# gets (the app isn't notarized: that needs a paid Apple account).
#
# Linux: downloads the latest release's AppImage, which runs on any
# distribution, into ~/.local/bin, adds it to the app menu and opens it.
# Everything stays in your home folder, so it needs no password. Run it again
# to update, or use the app's own updates.
#
# FRAMESCALE_NO_OPEN=1 installs without opening the app.
# Source: https://github.com/seldin-puce/framescale/blob/main/site/install.sh
set -euo pipefail

REPO="seldin-puce/framescale"

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf '\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# Macs and Fedora come with curl, Ubuntu and Debian only with wget.
fetch() {
  if have curl; then curl -fsSL "$1"; else wget -qO- "$1"; fi
}
download() {
  say "Downloading $(basename "$1")"
  if have curl; then curl -fL --progress-bar -o "$2" "$1"
  else wget -q --show-progress -O "$2" "$1"; fi || die "the download failed. Check your connection and disk space, and run this again"
}

# The address of a file of the latest release; its name has VERSION in place
# of the number. The number comes from the file the app's own updater reads:
# unlike GitHub's API, it has no limit of requests per hour, which shared
# networks (offices, VPNs, CI runners) run out of.
latest() {
  local version
  version=$(fetch "https://github.com/$REPO/releases/latest/download/latest.json" \
    | grep -o '"version": *"[^"]*"' | head -n 1 | cut -d '"' -f 4) || true
  case "$version" in
    [0-9]*.[0-9]*.[0-9]*) echo "https://github.com/$REPO/releases/download/v$version/${1//VERSION/$version}" ;;
    *) die "couldn't find the latest release on GitHub. Check your connection and run this again" ;;
  esac
}

install_mac() {
  local app="FrameScale AI.app" dest="/Applications" arch url
  case "$(uname -m)" in
    arm64) arch="aarch64" ;;
    x86_64)
      # Rosetta reports x86_64; prefer the native build on Apple Silicon.
      if [ "$(sysctl -in hw.optional.arm64 2>/dev/null)" = "1" ]; then arch="aarch64"; else arch="x64"; fi ;;
    *) die "unsupported CPU: $(uname -m)" ;;
  esac

  say "Finding the latest FrameScale AI release"
  url=$(latest "FrameScale.AI_VERSION_$arch.dmg")

  TMP=$(mktemp -d)
  trap 'hdiutil detach -quiet "$TMP/mnt" 2>/dev/null || true; rm -rf "$TMP"' EXIT
  download "$url" "$TMP/FrameScale.dmg"

  say "Installing into $dest (license: GPL-3.0, https://github.com/$REPO/blob/main/LICENSE)"
  mkdir -p "$TMP/mnt"
  # The disk image carries the license as an agreement, which hdiutil shows and
  # asks to accept. Through `curl | bash` nobody can answer, so the attach used
  # to fail and nothing was installed. Answer it ("q" leaves the pager, "y"
  # agrees), as Homebrew does for such images; the GPL needs no acceptance to
  # use the program anyway. Not with -quiet: that cancels the agreement.
  printf 'qy\n' | hdiutil attach -nobrowse -readonly -mountpoint "$TMP/mnt" "$TMP/FrameScale.dmg" >/dev/null
  [ -d "$TMP/mnt/$app" ] || die "the disk image has no $app"
  if pgrep -xq "FrameScale AI"; then
    say "Closing the running FrameScale AI"
    osascript -e 'quit app "FrameScale AI"' 2>/dev/null || true
    sleep 2
  fi
  local sudo=""
  if [ ! -w "$dest" ] || { [ -e "$dest/$app" ] && [ ! -w "$dest/$app" ]; }; then
    say "Your password is needed to write to $dest"
    sudo="sudo"
  fi
  $sudo rm -rf "$dest/$app"
  $sudo ditto "$TMP/mnt/$app" "$dest/$app"
  $sudo xattr -dr com.apple.quarantine "$dest/$app" 2>/dev/null || true

  if [ -n "${FRAMESCALE_NO_OPEN:-}" ]; then
    say "Done: $dest/$app"
  else
    say "Done. Opening FrameScale AI"
    open "$dest/$app"
  fi
}

install_linux() {
  local bin="$HOME/.local/bin" share="${XDG_DATA_HOME:-$HOME/.local/share}" glibc url
  local app="$bin/framescale"

  [ "$(uname -m)" = "x86_64" ] || die "the Linux version is for x86_64 PCs (Intel or AMD), and this one is $(uname -m)"
  if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ]; then
    die "run this without sudo: FrameScale AI goes into your own home folder"
  fi
  # Releases are built on Ubuntu 22.04: they need its C library or a newer one.
  glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null) || glibc=""
  glibc=${glibc#glibc }
  [ "$(printf '2.35\n%s\n' "${glibc:-0}" | sort -V | head -n 1)" = "2.35" ] \
    || die "this system is too old, or has no glibc: FrameScale AI needs glibc 2.35, as in Ubuntu 22.04, Debian 12 or Fedora 36"
  have fusermount3 || have fusermount \
    || die "AppImages need FUSE. Install the package \"fuse3\" (for example with: sudo apt install fuse3) and run this again"

  say "Finding the latest FrameScale AI release"
  url=$(latest "FrameScale.AI_VERSION_amd64.AppImage")

  # Next to its final place, so that moving it there can't fail halfway.
  mkdir -p "$bin" "$share/applications" "$share/icons"
  TMP=$(mktemp -d "$bin/.framescale-XXXXXX")
  trap 'rm -rf "$TMP"' EXIT
  download "$url" "$TMP/framescale"

  say "Installing into $bin"
  chmod +x "$TMP/framescale"
  # The menu entry and the icons are inside the AppImage.
  (cd "$TMP" && ./framescale --appimage-extract 'usr/share/applications/*' && ./framescale --appimage-extract 'usr/share/icons/*') >/dev/null \
    || die "the AppImage doesn't run on this system"
  cp -R "$TMP/squashfs-root/usr/share/icons/hicolor" "$share/icons/"
  touch "$share/icons/hicolor"
  sed "s|^Exec=.*|Exec=\"$app\"\nTryExec=$app|" "$TMP/squashfs-root/usr/share/applications/FrameScale AI.desktop" > "$share/applications/FrameScale AI.desktop"
  mv -f "$TMP/framescale" "$app"
  [ ! -e /usr/bin/framescale ] \
    || say "FrameScale AI is also installed as a system package. Remove it to keep only this one: sudo apt remove frame-scale-ai (or dnf, zypper)"

  if [ -n "${FRAMESCALE_NO_OPEN:-}" ] || [ -z "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ]; then
    say "Done: FrameScale AI is in your app menu"
  elif have pgrep && pgrep -u "$(id -u)" -x framescale >/dev/null; then
    # It keeps running the old version, so opening it again would show that.
    say "Done. FrameScale AI is open: close it and start it again to use the new version"
  else
    say "Done: FrameScale AI is in your app menu. Opening it"
    setsid "$app" </dev/null >"$TMP/start.log" 2>&1 &
    # If it can't start, show the reason: started from the menu, nobody sees it.
    local pid=$! status=0
    sleep 4
    kill -0 "$pid" 2>/dev/null || wait "$pid" || status=$?
    [ "$status" = 0 ] || die "it's installed, but it doesn't start on this system:
$(tail -n 5 "$TMP/start.log")
If you can't solve this, please report it: https://github.com/$REPO/issues"
  fi
}

# In functions and called from the last line, so that a download that breaks
# off runs nothing.
case "$(uname -s)" in
  Darwin) install_mac ;;
  Linux) install_linux ;;
  *) die "this installer is for macOS and Linux. For Windows, see https://framescale.org/#download" ;;
esac
