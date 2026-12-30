#!/bin/sh
# Embed per-target SHA-256 digests from an eth-xmss-vrf-native-SHA256SUMS manifest into
# bindings/nim/eth_xmss_vrf/abi.nim.
set -eu
export LC_ALL=C

if [ "$#" -ne 2 ]; then
    echo "usage: $0 SHA256SUMS_FILE ABI_NIM_PATH" >&2
    exit 64
fi

sums_file=$1
abi_file=$2

if [ ! -f "$sums_file" ]; then
    echo "ERROR: missing checksum manifest $sums_file" >&2
    exit 1
fi
if [ ! -f "$abi_file" ]; then
    echo "ERROR: missing abi.nim at $abi_file" >&2
    exit 1
fi

tmp="${abi_file}.pin.$$"
trap 'rm -f "$tmp" "${tmp}.next"' EXIT
cp "$abi_file" "$tmp"

for target in x86_64-linux-gnu aarch64-linux-gnu universal-macos x86_64-windows-gnu; do
    filename="eth-xmss-vrf-native-$target.a"
    digest=$(awk -v f="$filename" 'NF == 2 && $2 == f {print tolower($1)}' "$sums_file")
    count=$(printf '%s\n' "$digest" | awk 'NF {c++} END {print c+0}')
    if [ "$count" -ne 1 ]; then
        echo "ERROR: expected exactly 1 checksum entry for $filename, got $count" >&2
        exit 1
    fi
    case "$digest" in
        *[!0-9a-f]*)
            echo "ERROR: non-hex SHA-256 for $filename: $digest" >&2
            exit 1
            ;;
    esac
    if [ "${#digest}" -ne 64 ]; then
        echo "ERROR: invalid SHA-256 length for $filename: $digest" >&2
        exit 1
    fi

    marker="# eth-xmss-vrf-sha256: $target"
    if ! grep -Fq "$marker" "$tmp"; then
        echo "ERROR: missing checksum marker '$marker' in $abi_file" >&2
        exit 1
    fi

    awk -v m="$marker" -v d="$digest" '
        index($0, m) > 0 {
            if (sub(/"[0-9a-fA-F]*"/, "\"" d "\"") != 1) {
                exit 2
            }
            replaced++
        }
        { print }
        END {
            if (replaced != 1) {
                exit 1
            }
        }
    ' "$tmp" > "${tmp}.next"
    mv -f "${tmp}.next" "$tmp"
done

if grep -Eq '"" # eth-xmss-vrf-sha256:' "$tmp"; then
    echo "ERROR: unpinned checksum placeholder remains in $abi_file" >&2
    exit 1
fi

mv -f "$tmp" "$abi_file"
trap - EXIT
