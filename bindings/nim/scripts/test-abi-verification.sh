#!/bin/sh
# Offline CI test for bindings/nim/eth_xmss_vrf/abi.nim SHA-256 verification and pin-checksums.sh.
# Exercises cold download verification, cache-hit re-verification, explicit -d:ethXmssVrfNativeSha256
# (both download and -d:ethXmssVrfNativeDir modes), --warningAsError:UnusedImport, and fail-closed
# rejection of non-HTTPS URLs, tampered downloads, tampered caches, invalid digests, and unpinned refs.
set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: $0 STAGED_NATIVE_DIR" >&2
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

expect_fail_with() {
    desc=$1
    expected_msg=$2
    shift 2
    log="$work/neg.log"
    if "$@" >"$log" 2>&1; then
        echo "ERROR: $desc unexpectedly succeeded" >&2
        cat "$log" >&2
        exit 1
    fi
    if ! grep -Fq "$expected_msg" "$log"; then
        echo "ERROR: $desc failed without expected message '$expected_msg':" >&2
        cat "$log" >&2
        exit 1
    fi
}

case "$(uname -s):$(uname -m)" in
    Linux:x86_64) target="x86_64-linux-gnu" ;;
    Linux:aarch64|Linux:arm64) target="aarch64-linux-gnu" ;;
    Darwin:arm64|Darwin:x86_64) target="universal-macos" ;;
    *) echo "ERROR: unsupported test host $(uname -s):$(uname -m)" >&2; exit 1 ;;
esac

# Stage a local mirror + 4-target manifest (real archive for this host, dummies for the other 3).
mkdir -p "$work/mirror" "$work/tampered"
raw_sha=$(hash_file "$archive")
sha=$(printf '%s' "$raw_sha" | LC_ALL=C tr 'A-F' 'a-f')
sha_upper=$(printf '%s' "$sha" | LC_ALL=C tr 'a-f' 'A-F')
printf 'dummy-target-archive' > "$work/dummy.bin"
raw_dummy_sha=$(hash_file "$work/dummy.bin")
dummy_sha=$(printf '%s' "$raw_dummy_sha" | LC_ALL=C tr 'A-F' 'a-f')

cp "$archive" "$work/mirror/eth-xmss-vrf-native-$target.a"
printf 'tampered-native-archive' > "$work/tampered/eth-xmss-vrf-native-$target.a"

sums="$work/mirror/eth-xmss-vrf-native-SHA256SUMS"
: > "$sums"
for t in x86_64-linux-gnu aarch64-linux-gnu universal-macos x86_64-windows-gnu; do
    if [ "$t" = "$target" ]; then
        printf '%s  eth-xmss-vrf-native-%s.a\n' "$sha" "$t" >> "$sums"
    else
        printf '%s  eth-xmss-vrf-native-%s.a\n' "$dummy_sha" "$t" >> "$sums"
    fi
done

# Prepare two isolated copies of bindings/nim: unpinned (as on master) and pinned (as on nim-vX.Y.Z).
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
echo "abi verification smoke ok"
EOF

mirror_url="file://$work/mirror"
tampered_url="file://$work/tampered"

# Negative 1: unpinned ref without -d:ethXmssVrfNativeDir or -d:ethXmssVrfNativeSha256 must fail.
expect_fail_with "unpinned abi.nim without SHA-256" "has no pinned SHA-256" \
    nim c --path:"$work/pkg-unpinned" --nimcache:"$work/c1" -o:"$work/bin1" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"

# Negative 2: non-HTTPS URL without -d:ethXmssVrfAllowInsecureUrl must fail.
expect_fail_with "non-HTTPS URL without AllowInsecureUrl" "refuses non-HTTPS" \
    nim c --path:"$work/pkg-pinned" --nimcache:"$work/c2" -o:"$work/bin2" \
    -d:ethXmssVrfNativeUrl="$mirror_url" "$work/smoke.nim"

# Negative 3: tampered downloaded archive must fail SHA-256 verification and leave no files.
expect_fail_with "tampered downloaded archive" "SHA-256 mismatch" \
    nim c --path:"$work/pkg-pinned" --nimcache:"$work/c3" -o:"$work/bin3" \
    -d:ethXmssVrfNativeUrl="$tampered_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"
if [ -d "$work/pkg-pinned/native" ] && \
    find "$work/pkg-pinned/native" \( -name 'libeth_xmss_vrf_native.a' -o -name '*.part.*' \) | grep -q .; then
    echo "ERROR: tampered download left cached archive or partial temp file behind" >&2
    exit 1
fi

# Positive 1: pinned abi.nim downloads, verifies SHA-256, caches, links, and executes cleanly.
nim c -r --warningAsError:UnusedImport --path:"$work/pkg-pinned" --nimcache:"$work/c4" -o:"$work/bin4" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"
cached="$work/pkg-pinned/native/$target/libeth_xmss_vrf_native.a"
test -f "$cached"

# Positive 2: cache hit with nonexistent URL re-verifies SHA-256 without network access.
nim c -r --warningAsError:UnusedImport --path:"$work/pkg-pinned" --nimcache:"$work/c5" -o:"$work/bin5" \
    -d:ethXmssVrfNativeUrl="file:///nonexistent-cache-check" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"

# Negative 4: tampering with the cached archive must fail closed even with a valid mirror URL.
printf 'corrupted-cache' > "$cached"
expect_fail_with "tampered cached archive" "SHA-256 mismatch" \
    nim c --path:"$work/pkg-pinned" --nimcache:"$work/c6" -o:"$work/bin6" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl "$work/smoke.nim"

# Positive 3: explicit uppercase -d:ethXmssVrfNativeSha256 override works on unpinned abi.nim.
nim c -r --warningAsError:UnusedImport --path:"$work/pkg-unpinned" --nimcache:"$work/c7" -o:"$work/bin7" \
    -d:ethXmssVrfNativeUrl="$mirror_url" -d:ethXmssVrfAllowInsecureUrl \
    -d:ethXmssVrfNativeSha256="$sha_upper" "$work/smoke.nim"

# Positive 4: -d:ethXmssVrfNativeDir compiles cleanly with --warningAsError:UnusedImport.
nim c -r --warningAsError:UnusedImport --path:"$work/pkg-unpinned" --nimcache:"$work/c8" -o:"$work/bin8" \
    -d:ethXmssVrfNativeDir="$staged_dir" "$work/smoke.nim"

# Positive 5: -d:ethXmssVrfNativeDir + matching -d:ethXmssVrfNativeSha256 verifies and succeeds.
nim c -r --warningAsError:UnusedImport --path:"$work/pkg-unpinned" --nimcache:"$work/c9" -o:"$work/bin9" \
    -d:ethXmssVrfNativeDir="$staged_dir" -d:ethXmssVrfNativeSha256="$sha" "$work/smoke.nim"

# Negative 5: -d:ethXmssVrfNativeDir + mismatched -d:ethXmssVrfNativeSha256 must fail closed.
expect_fail_with "NativeDir with mismatched SHA-256" "SHA-256 mismatch" \
    nim c --path:"$work/pkg-unpinned" --nimcache:"$work/c10" -o:"$work/bin10" \
    -d:ethXmssVrfNativeDir="$staged_dir" -d:ethXmssVrfNativeSha256="$dummy_sha" "$work/smoke.nim"

# Negative 6: -d:ethXmssVrfNativeDir + malformed -d:ethXmssVrfNativeSha256 must fail closed.
expect_fail_with "NativeDir with invalid SHA-256" "invalid -d:ethXmssVrfNativeSha256" \
    nim c --path:"$work/pkg-unpinned" --nimcache:"$work/c11" -o:"$work/bin11" \
    -d:ethXmssVrfNativeDir="$staged_dir" -d:ethXmssVrfNativeSha256="not-hex" "$work/smoke.nim"

echo "PASS: all Nim abi.nim SHA-256 verification positive & negative checks passed"
