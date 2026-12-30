#!/bin/sh
# Download (if absent) and SHA-256-verify a prebuilt eth-xmss-vrf native archive.
# Usage: fetch_native.sh DST_PATH URL EXPECTED_SHA256
set -eu

if [ "$#" -ne 3 ]; then
    echo "usage: $0 DST_PATH URL EXPECTED_SHA256" >&2
    exit 64
fi

dst=$1
url=$2
expected=$3

verify_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum < "$1" | awk '{print $1}')
    elif command -v shasum >/dev/null 2>&1; then
        actual=$(shasum -a 256 < "$1" | awk '{print $1}')
    elif command -v openssl >/dev/null 2>&1; then
        actual=$(openssl dgst -sha256 -r < "$1" | awk '{print $1}')
    else
        echo "missing sha256sum, shasum, and openssl" >&2
        return 1
    fi
    actual=$(printf '%s' "$actual" | LC_ALL=C tr 'A-F' 'a-f')
    if [ "$actual" != "$expected" ]; then
        echo "SHA-256 mismatch for $1: expected $expected, got $actual" >&2
        return 1
    fi
}

if [ -f "$dst" ]; then
    verify_file "$dst"
    exit $?
fi

tmp="${dst}.part.$$"
set -- -fsSL --retry 3
case "$url" in
    https://*) set -- "$@" --proto =https ;;
esac

if curl "$@" --create-dirs -o "$tmp" -- "$url" && verify_file "$tmp" && mv -f "$tmp" "$dst"; then
    exit 0
else
    rm -f "$tmp"
    [ -f "$dst" ] && verify_file "$dst"
    exit $?
fi
