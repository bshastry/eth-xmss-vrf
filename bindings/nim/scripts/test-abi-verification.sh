#!/bin/sh
# Offline CI test for bindings/nim/eth_xmss_vrf/abi.nim SHA-256 verification and pin-checksums.sh.
# Exercises cold download verification, cache-hit re-verification, explicit -d:ethXmssVrfNativeSha256,
# and fail-closed rejection of non-HTTPS URLs, tampered downloads, tampered caches, and unpinned refs.
set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: $0 STAGED_NATIVE_DIR" >&2
    exit 64
fi

staged_dir=$(CDPATH= cd -- "$1" && pwd)
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
nim_src_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
archive="$staged_dir/libeth_xmss_vrf_native.a"

if [ ! -f "$archive" ]; then
    echo "ERROR: missing $archive" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

case "$(uname -s):$(uname -m)" in
    Linux:x86_64) target="x86_64-linux-gnu" ;;
    Linux:aarch64|Linux:arm64) target="aarch64-linux-gnu" ;;
    Darwin:arm64|Darwin:x86_64) target="universal-macos" ;;
    *) echo "ERROR: unsupported test host $(uname -s):$(uname -m)" >&2; exit 1 ;;
esac

# Stage a local mirror + 4-target SHA256SUMS (real archive for this host, dummies for the other 3).
mkdir -p "$work/mirror" "$work/tampered"
sha=$(sha256sum "$archive" | awk '{print tolower($1)}')
dummy_sha=$(printf 'dummy-target-archive' | sha256sum | awk '{print tolower($1)}')
cp "$archive" "$work/mirror/eth-xmss-vrf-native-$target.a"
printf 'tampered-native-archive' > "$work/tampered/eth-xmss-vrf-native-$target.a"

: > "$work/mirror/SHA256SUMS"
for t in x86_64-linux-gnu aarch64-linux-gnu universal-macos x86_64-windows-gnu; do
    if [ "$t" = "$target" ]; then
        printf '%s  eth-xmss-vrf-native-%s.a\n' "$sha" "$t" >> "$work/mirror/SHA256SUMS"
    else
        printf '%s  eth-xmss-vrf-native-%s.a\n' "$dummy_sha" "$t" >> "$work/mirror/SHA256SUMS"
    fi
done

# Prepare two isolated copies of bindings/nim: unpinned (as on master) and pinned (as on nim-vX.Y.Z).
cp -R "$nim_src_dir" "$work/pkg-unpinned"
cp -R "$nim_src_dir" "$work/pkg-pinned"
rm -rf "$work/pkg-unpinned/native" "$work/pkg-pinned/native"

sh "$script_dir/pin-checksums.sh" "$work/mirror/SHA256SUMS" "$work/pkg-pinned/eth_xmss_vrf/abi.nim"

cat > "$work/smoke.nim" <<'EOF'
import eth_xmss_vrf/abi

var seed: array[32, byte]
var key: ptr ExvXmssSecretKey
doAssert exvXmssSecretKeyFromSeed(addr seed[0], csize_t(seed.len), 2'u32, addr key) == 0'i32
doAssert not key.isNil
exvXmssSecretKeyDestroy(key)
echo "abi verification smoke ok"
EOF

mirror_url="file://$work/mirror"
tampered_url="file://$work/tampered"

# Negative 1: unpinned ref without -d:ethXmssVrfNativeDir or -d:ethXmssVrfNativeSha256 must fail.
if nim c --path:"$work/pkg-unpinned" --nimcache:"$work/c1" -o:"$work/bin1" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim" >/dev/null 2>&1; then
    echo "ERROR: unpinned abi.nim compiled without SHA-256" >&2
    exit 1
fi

# Negative 2: non-HTTPS URL without -d:ethXmssVrfAllowInsecureUrl must fail.
if nim c --path:"$work/pkg-pinned" --nimcache:"$work/c2" -o:"$work/bin2" \
    -d:ethXmssVrfNativeUrl="$mirror_url" "$work/smoke.nim" >/dev/null 2>&1; then
    echo "ERROR: non-HTTPS URL compiled without -d:ethXmssVrfAllowInsecureUrl" >&2
    exit 1
fi

# Negative 3: tampered downloaded archive must fail SHA-256 verification and leave no cached file.
if nim c --path:"$work/pkg-pinned" --nimcache:"$work/c3" -o:"$work/bin3" \
    -d:ethXmssVrfNativeUrl="$tampered_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim" >/dev/null 2>&1; then
    echo "ERROR: tampered download passed SHA-256 verification" >&2
    exit 1
fi
if [ -e "$work/pkg-pinned/native/$target/libeth_xmss_vrf_native.a" ]; then
    echo "ERROR: tampered download left cached archive behind" >&2
    exit 1
fi

# Positive 1: pinned abi.nim downloads, verifies SHA-256, caches, links, and executes.
nim c -r --path:"$work/pkg-pinned" --nimcache:"$work/c4" -o:"$work/bin4" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"
cached="$work/pkg-pinned/native/$target/libeth_xmss_vrf_native.a"
test -f "$cached"

# Positive 2: cache hit with nonexistent URL re-verifies SHA-256 without network access.
nim c -r --path:"$work/pkg-pinned" --nimcache:"$work/c5" -o:"$work/bin5" \
    -d:ethXmssVrfNativeUrl="file:///nonexistent-cache-check" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"

# Negative 4: tampering with the cached archive must fail closed on next compile.
printf 'corrupted-cache' > "$cached"
if nim c --path:"$work/pkg-pinned" --nimcache:"$work/c6" -o:"$work/bin6" \
    -d:ethXmssVrfNativeUrl="file:///nonexistent-cache-check" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim" >/dev/null 2>&1; then
    echo "ERROR: tampered cached archive passed re-verification" >&2
    exit 1
fi

# Positive 3: explicit -d:ethXmssVrfNativeSha256 override works on unpinned abi.nim.
nim c -r --path:"$work/pkg-unpinned" --nimcache:"$work/c7" -o:"$work/bin7" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl \
    -d:ethXmssVrfNativeSha256="$sha" "$work/smoke.nim"

echo "PASS: all Nim abi.nim SHA-256 verification positive & negative checks passed"
