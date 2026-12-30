#!/bin/sh
# Offline CI test for bindings/nim/eth_xmss_vrf/abi.nim SHA-256 verification and pin-checksums.sh.
set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: $0 STAGED_NATIVE_DIR" >&2
    exit 64
fi

hash_file() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then shasum -a 256 < "$1" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then openssl dgst -sha256 -r < "$1" | awk '{print $1}'
    else echo "ERROR: missing sha256sum, shasum, and openssl" >&2; return 1
    fi
}

staged_dir=$(CDPATH= cd -- "$1" && pwd)
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
nim_src_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
archive="$staged_dir/libeth_xmss_vrf_native.a"
test -f "$archive" || { echo "ERROR: missing $archive" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

expect_fail_with() {
    desc=$1; expected=$2; shift 2
    if "$@" >"$work/neg.log" 2>&1; then
        echo "ERROR: $desc unexpectedly succeeded" >&2; cat "$work/neg.log" >&2; exit 1
    fi
    grep -Fq "$expected" "$work/neg.log" || {
        echo "ERROR: $desc failed without '$expected':" >&2; cat "$work/neg.log" >&2; exit 1
    }
}

case "$(uname -s):$(uname -m)" in
    Linux:x86_64) target="x86_64-linux-gnu" ;;
    Linux:aarch64|Linux:arm64) target="aarch64-linux-gnu" ;;
    Darwin:arm64|Darwin:x86_64) target="universal-macos" ;;
    *) echo "ERROR: unsupported test host $(uname -s):$(uname -m)" >&2; exit 1 ;;
esac

mkdir -p "$work/mirror" "$work/tampered"
sha=$(hash_file "$archive" | LC_ALL=C tr 'A-F' 'a-f')
sha_upper=$(printf '%s' "$sha" | LC_ALL=C tr 'a-f' 'A-F')
dummy_sha="0000000000000000000000000000000000000000000000000000000000000000"

cp "$archive" "$work/mirror/eth-xmss-vrf-native-$target.a"
printf 'tampered-native-archive' > "$work/tampered/eth-xmss-vrf-native-$target.a"

sums="$work/mirror/eth-xmss-vrf-native-SHA256SUMS"
: > "$sums"
for t in x86_64-linux-gnu aarch64-linux-gnu universal-macos x86_64-windows-gnu; do
    d=$dummy_sha; [ "$t" = "$target" ] && d=$sha
    printf '%s  eth-xmss-vrf-native-%s.a\n' "$d" "$t" >> "$sums"
done

cp -R "$nim_src_dir" "$work/pkg-unpinned"
cp -R "$nim_src_dir" "$work/pkg-pinned"
rm -rf "$work/pkg-unpinned/native" "$work/pkg-pinned/native"
sh "$script_dir/pin-checksums.sh" "$sums" "$work/pkg-pinned/eth_xmss_vrf/abi.nim"

cat > "$work/smoke.nim" <<'EOF'
import eth_xmss_vrf/abi
var seed: array[32, byte]
var key: ptr ExvXmssSecretKey
doAssert exvXmssSecretKeyFromSeed(addr seed[0], csize_t(seed.len), 2'u32, addr key) == 0'i32
doAssert not key.isNil
exvXmssSecretKeyDestroy(key)
EOF

mirror_url="file://$work/mirror"
tampered_url="file://$work/tampered"

expect_fail_with "unpinned abi.nim" "has no pinned SHA-256" \
    nim c --path:"$work/pkg-unpinned" --nimcache:"$work/c1" -o:"$work/b1" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"

expect_fail_with "non-HTTPS URL" "refuses non-HTTPS" \
    nim c --path:"$work/pkg-pinned" --nimcache:"$work/c2" -o:"$work/b2" \
    -d:ethXmssVrfNativeUrl="$mirror_url" "$work/smoke.nim"

expect_fail_with "tampered download" "SHA-256 mismatch" \
    nim c --path:"$work/pkg-pinned" --nimcache:"$work/c3" -o:"$work/b3" \
    -d:ethXmssVrfNativeUrl="$tampered_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"
if [ -d "$work/pkg-pinned/native" ] && \
    find "$work/pkg-pinned/native" \( -name 'libeth_xmss_vrf_native.a' -o -name '*.part.*' \) | grep -q .; then
    echo "ERROR: tampered download left cached or partial file behind" >&2
    exit 1
fi

# Cold download into content-addressed cache, offline cache hit, and tampered cache rejection.
nim c -r --warningAsError:UnusedImport --path:"$work/pkg-pinned" --nimcache:"$work/c4" -o:"$work/b4" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"
cached="$work/pkg-pinned/native/$target/$sha/libeth_xmss_vrf_native.a"
test -f "$cached"

nim c -r --warningAsError:UnusedImport --path:"$work/pkg-pinned" --nimcache:"$work/c5" -o:"$work/b5" \
    -d:ethXmssVrfNativeUrl="file:///nonexistent-cache-check" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"

printf 'corrupted-cache' > "$cached"
expect_fail_with "tampered cache" "SHA-256 mismatch" \
    nim c --path:"$work/pkg-pinned" --nimcache:"$work/c6" -o:"$work/b6" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"

# Explicit SHA-256 override (uppercase hex), NativeDir clean build, and NativeDir + NativeSha256 rejection.
nim c -r --warningAsError:UnusedImport --path:"$work/pkg-unpinned" --nimcache:"$work/c7" -o:"$work/b7" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl \
    -d:ethXmssVrfNativeSha256="$sha_upper" "$work/smoke.nim"

nim c -r --warningAsError:UnusedImport --path:"$work/pkg-unpinned" --nimcache:"$work/c8" -o:"$work/b8" \
    -d:ethXmssVrfNativeDir="$staged_dir" "$work/smoke.nim"

expect_fail_with "NativeDir + NativeSha256" "cannot combine" \
    nim c --path:"$work/pkg-unpinned" --nimcache:"$work/c9" -o:"$work/b9" \
    -d:ethXmssVrfNativeDir="$staged_dir" -d:ethXmssVrfNativeSha256="$sha" "$work/smoke.nim"

echo "PASS: Nim abi.nim SHA-256 verification checks passed"
