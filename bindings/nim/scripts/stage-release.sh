#!/bin/sh
# Stage all four Nim release archives: one pre-stripped, proved-object-verified static archive
# per supported target, named eth-xmss-vrf-native-TARGET.a as eth_xmss_vrf/abi.nim downloads it,
# plus an eth-xmss-vrf-native-SHA256SUMS manifest covering all four archives.
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 NATIVE_ROOT OUTPUT_DIRECTORY" >&2
    exit 64
fi

hash_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum < "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 < "$1" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 -r < "$1" | awk '{print $1}'
    else
        echo "ERROR: missing sha256sum, shasum, and openssl" >&2
        return 1
    fi
}

native_root=$(CDPATH= cd -- "$1" && pwd)
output=$2

if [ -e "$output" ]; then
    echo "$output already exists" >&2
    exit 1
fi
mkdir -p "$output"
output=$(CDPATH= cd -- "$output" && pwd)

sums="$output/eth-xmss-vrf-native-SHA256SUMS"
: > "$sums"

for target in x86_64-linux-gnu aarch64-linux-gnu universal-macos x86_64-windows-gnu; do
    source="$native_root/$target/libeth_xmss_vrf_native.a"
    if [ ! -f "$source" ]; then
        echo "ERROR: missing required archive $source" >&2
        exit 1
    fi
    filename="eth-xmss-vrf-native-$target.a"
    destination="$output/$filename"
    install -m 0644 "$source" "$destination"
    raw_digest=$(hash_file "$destination")
    digest=$(printf '%s' "$raw_digest" | LC_ALL=C tr 'A-F' 'a-f')
    case "$digest" in
        *[!0-9a-f]*)
            echo "ERROR: non-hex SHA-256 computed for $filename: $digest" >&2
            exit 1
            ;;
    esac
    if [ "${#digest}" -ne 64 ]; then
        echo "ERROR: invalid SHA-256 length computed for $filename: $digest" >&2
        exit 1
    fi
    printf '%s  %s\n' "$digest" "$filename" >> "$sums"
    echo "staged $target ($(wc -c < "$destination") bytes, sha256=$digest)"
done
