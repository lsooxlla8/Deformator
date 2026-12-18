#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION="${1:-0.1.0}"
BIN_DIR="${2:-$ROOT/target/release}"
DIST_DIR="$ROOT/dist"
mkdir -p "$DIST_DIR"

RPM_TOP="$(mktemp -d)"
trap 'rm -rf "$RPM_TOP"' EXIT
mkdir -p "$RPM_TOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}

cp "$BIN_DIR/deformator-app" "$RPM_TOP/SOURCES/deformator-app"
cp "$BIN_DIR/deformator" "$RPM_TOP/SOURCES/deformator"
strip --strip-unneeded "$RPM_TOP/SOURCES/deformator-app" "$RPM_TOP/SOURCES/deformator" 2>/dev/null || true
cp "$ROOT/packaging/linux/deformator.desktop" "$RPM_TOP/SOURCES/deformator.desktop"
cp "$ROOT/assets/icons/deformator.png" "$RPM_TOP/SOURCES/deformator.png"
cp "$ROOT/LICENSE" "$RPM_TOP/SOURCES/LICENSE"
cp "$ROOT/THIRD_PARTY_NOTICES.md" "$RPM_TOP/SOURCES/THIRD_PARTY_NOTICES.md"

cat > "$RPM_TOP/SPECS/deformator.spec" << SPEC
%global debug_package %{nil}

Name:           deformator
Version:        ${VERSION}
Release:        1%{?dist}
Summary:        Pure-Rust 12-stem audio and video source separation app
License:        MIT
URL:            https://github.com/lsooxlla8/Deformator
Requires:       alsa-lib
Requires:       libxkbcommon
Recommends:     vulkan-loader
Recommends:     xdg-desktop-portal

%description
Deformator is a cross-platform, zero-Python desktop application and CLI for
12-stem music and video source separation powered by Meta FAIR DeFormer on
Burn + CubeCL.

%install
mkdir -p %{buildroot}%{_bindir}
mkdir -p %{buildroot}%{_datadir}/applications
mkdir -p %{buildroot}%{_datadir}/icons/hicolor/512x512/apps
mkdir -p %{buildroot}%{_licensedir}/%{name}
install -m 0755 %{_sourcedir}/deformator-app %{buildroot}%{_bindir}/deformator-app
install -m 0755 %{_sourcedir}/deformator %{buildroot}%{_bindir}/deformator
install -m 0644 %{_sourcedir}/deformator.desktop %{buildroot}%{_datadir}/applications/deformator.desktop
install -m 0644 %{_sourcedir}/deformator.png %{buildroot}%{_datadir}/icons/hicolor/512x512/apps/deformator.png
install -m 0644 %{_sourcedir}/LICENSE %{buildroot}%{_licensedir}/%{name}/LICENSE
install -m 0644 %{_sourcedir}/THIRD_PARTY_NOTICES.md %{buildroot}%{_licensedir}/%{name}/THIRD_PARTY_NOTICES.md

%files
%{_bindir}/deformator-app
%{_bindir}/deformator
%{_datadir}/applications/deformator.desktop
%{_datadir}/icons/hicolor/512x512/apps/deformator.png
%license %{_licensedir}/%{name}/LICENSE
%license %{_licensedir}/%{name}/THIRD_PARTY_NOTICES.md
SPEC

rpmbuild --define "_topdir $RPM_TOP" -bb "$RPM_TOP/SPECS/deformator.spec"

RPM_FILE="$(find "$RPM_TOP/RPMS" -name '*.rpm' | head -n 1)"
cp "$RPM_FILE" "$DIST_DIR/deformator-${VERSION}-1.fedora.x86_64.rpm"
echo "Fedora RPM ready: $DIST_DIR/deformator-${VERSION}-1.fedora.x86_64.rpm"
ls -lh "$DIST_DIR"/*.rpm
