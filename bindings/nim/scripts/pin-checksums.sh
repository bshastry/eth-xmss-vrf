#!/bin/sh
# Embed per-target SHA-256 digests from eth-xmss-vrf-native-SHA256SUMS into bindings/nim/eth_xmss_vrf/abi.nim.
set -eu
export LC_ALL=C

if [ "$#" -ne 2 ]; then
    echo "usage: $0 SHA256SUMS_FILE ABI_NIM_PATH" >&2
    exit 64
fi

sums_file=$1
abi_file=$2
test -s "$sums_file" || { echo "ERROR: missing or empty $sums_file" >&2; exit 1; }
test -f "$abi_file" || { echo "ERROR: missing $abi_file" >&2; exit 1; }

tmp="${abi_file}.pin.$$"
trap 'rm -f "$tmp"' EXIT

awk '
    NR == FNR {
        if (NF == 2 && $2 ~ /^eth-xmss-vrf-native-(x86_64-linux-gnu|aarch64-linux-gnu|universal-macos|x86_64-windows-gnu)\.a$/) {
            d = tolower($1)
            if (length(d) != 64 || d ~ /[^0-9a-f]/) {
                print "ERROR: invalid SHA-256 for " $2 > "/dev/stderr"; err = 1; exit 1
            }
            t = $2; sub(/^eth-xmss-vrf-native-/, "", t); sub(/\.a$/, "", t)
            if (t in sha) {
                print "ERROR: duplicate entry for " $2 > "/dev/stderr"; err = 1; exit 1
            }
            sha[t] = d
        }
        next
    }
    /# eth-xmss-vrf-sha256: / {
        t = $0; sub(/^.*# eth-xmss-vrf-sha256: /, "", t)
        if (!(t in sha) || sub(/"[0-9a-fA-F]*"/, "\"" sha[t] "\"") != 1) {
            print "ERROR: bad checksum marker line: " $0 > "/dev/stderr"; err = 1; exit 1
        }
        seen[t]++
    }
    { print }
    END {
        if (err) exit err
        split("x86_64-linux-gnu aarch64-linux-gnu universal-macos x86_64-windows-gnu", targets)
        for (i in targets) {
            if (seen[targets[i]] != 1) {
                print "ERROR: expected 1 pinned marker for " targets[i] > "/dev/stderr"; exit 1
            }
        }
    }
' "$sums_file" "$abi_file" > "$tmp"

mv -f "$tmp" "$abi_file"
trap - EXIT
