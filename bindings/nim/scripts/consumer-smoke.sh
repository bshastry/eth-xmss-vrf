#!/bin/sh
# Smoke-test the Nim package as an external Nimble dependency with NO Rust toolchain: a fresh
# Nimble package requires bindings/nim at tag nim-vVERSION (redirected to a local git archive with
# eth-xmss-vrf-native-SHA256SUMS pinned into abi.nim), its first build downloads and SHA-256-verifies
# the archive from NATIVE_DIR via -d:ethXmssVrfNativeUrl, runs XMSS + VRF (positive + negative)
# under both --mm:orc and --mm:refc, proves the second build re-verifies and reuses the cached
# archive without re-downloading, and verifies fail-closed rejection of tampered downloads,
# tampered caches, unpinned refs, and non-HTTPS URLs.
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 NATIVE_DIR VERSION" >&2
    exit 64
fi

# Optionally preserve the executable that passed the second smoke test (Linux only).
out=${ETH_XMSS_VRF_CONSUMER_OUT:-}
if [ -n "$out" ]; then
    case "$(uname -s):$out" in
        Linux:/*) ;;
        *) echo "ETH_XMSS_VRF_CONSUMER_OUT requires an absolute path on Linux" >&2; exit 64 ;;
    esac
fi

native_dir=$(CDPATH= cd -- "$1" && pwd)
version=$2
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/../../.." && pwd)
project=$(mktemp -d)
trap 'rm -rf "$project"' EXIT

sums_file="$native_dir/eth-xmss-vrf-native-SHA256SUMS"
if [ ! -f "$sums_file" ]; then
    echo "ERROR: missing $sums_file" >&2
    exit 1
fi

expect_fail_with() {
    desc=$1
    expected_msg=$2
    shift 2
    log="$project/neg.log"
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

git -c init.defaultBranch=master init -q "$project/repo"
git -C "$repo_dir" archive HEAD bindings/nim | tar -x -C "$project/repo"
git -C "$project/repo" add -A
git -C "$project/repo" -c user.name=consumer -c user.email=consumer@example.com commit -q -m tree
git -C "$project/repo" tag "v$version"

# Mirror release-nim.yml: publish nim-vVERSION with pinned SHA-256 digests in abi.nim.
sh "$script_dir/pin-checksums.sh" "$sums_file" "$project/repo/bindings/nim/eth_xmss_vrf/abi.nim"
git -C "$project/repo" add bindings/nim/eth_xmss_vrf/abi.nim
git -C "$project/repo" -c user.name=consumer -c user.email=consumer@example.com commit -q -m "pin nim checksums"
git -C "$project/repo" tag "nim-v$version"

# Tampered archive mirror for negative testing.
mkdir -p "$project/tampered-native"
for f in "$native_dir"/eth-xmss-vrf-native-*.a; do
    base=$(basename -- "$f")
    printf 'tampered-archive-payload' > "$project/tampered-native/$base"
done

if command -v cygpath >/dev/null 2>&1; then
    package_url="file:///$(cygpath -m "$project/repo")"
    native_url="file:///$(cygpath -m "$native_dir")"
    tampered_url="file:///$(cygpath -m "$project/tampered-native")"
    nimble_dir="$(cygpath -m "$project/nimbledir")"
    tampered_nimble_dir="$(cygpath -m "$project/nimbledir-tampered")"
    unpinned_nimble_dir="$(cygpath -m "$project/nimbledir-unpinned")"
else
    package_url="file://$project/repo"
    native_url="file://$native_dir"
    tampered_url="file://$project/tampered-native"
    nimble_dir="$project/nimbledir"
    tampered_nimble_dir="$project/nimbledir-tampered"
    unpinned_nimble_dir="$project/nimbledir-unpinned"
fi

if command -v cargo >/dev/null 2>&1 || command -v rustc >/dev/null 2>&1; then
    echo "a Rust toolchain is on PATH; this check must run without one" >&2
    exit 1
fi

nim --version | head -n 1
nimble --version | head -n 1

export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.$package_url.insteadOf"
export GIT_CONFIG_VALUE_0=https://github.com/ethereum/eth-xmss-vrf

mkdir "$project/consumer"
cd "$project/consumer"
mkdir src
cat > consumer.nimble <<EOF
version = "0.1.0"
author = "consumer"
description = "eth_xmss_vrf consumer smoke test"
license = "MIT"
srcDir = "src"
bin = @["consumer"]

requires "nim >= 2.4.4"
requires "https://github.com/ethereum/eth-xmss-vrf?subdir=bindings/nim#nim-v$version"
EOF

cat > src/consumer.nim <<'EOF'
import eth_xmss_vrf

var seed: array[SeedLen, byte]
for i in 0 ..< SeedLen: seed[i] = 7'u8
var msg: array[XmssMessageLen, byte]
for i in 0 ..< XmssMessageLen: msg[i] = 0x42'u8
var other: array[XmssMessageLen, byte]
for i in 0 ..< XmssMessageLen: other[i] = 0x43'u8

let xmss = XmssSecretKey.fromSeed(seed, 2'u32).expect("xmss key")
let xmssPk = xmss.publicKey().expect("xmss pk")
let sig = xmss.sign(msg, 0'u32).expect("xmss sign")
doAssert xmssVerify(xmssPk, msg, sig)
doAssert not xmssVerify(xmssPk, other, sig)
xmss.close()

let vrf = VrfSecretKey.fromSeed(seed, 10'u32, 20'u32).expect("vrf key")
let vrfPk = vrf.publicKey().expect("vrf pk")
let proof = vrf.prove(15'u32).expect("vrf prove")
doAssert vrfVerify(vrfPk, 15'u64, proof)
doAssert not vrfVerify(vrfPk, 16'u64, proof)
vrf.close()
echo "Nim consumer smoke test passed"
EOF

# Fetch Nimble's official package list with curl so Windows runners do not fall back to
# nim-lang.org/nimble/packages.json (which returns 404) when Nimble's HTTP client fails.
mkdir -p "$project/nimbledir" "$project/nimbledir-tampered" "$project/nimbledir-unpinned"
curl -fsSL --retry 3 -o "$project/nimbledir/packages_official.json" \
    https://raw.githubusercontent.com/nim-lang/packages/master/packages.json
cp "$project/nimbledir/packages_official.json" "$project/nimbledir-tampered/packages_official.json"
cp "$project/nimbledir/packages_official.json" "$project/nimbledir-unpinned/packages_official.json"

# Negative 1: non-HTTPS URL without -d:ethXmssVrfAllowInsecureUrl must fail closed.
expect_fail_with "non-HTTPS URL without AllowInsecureUrl" "refuses non-HTTPS" \
    nimble --nimbleDir:"$tampered_nimble_dir" -y build -d:release --mm:orc --threads:on \
    -d:ethXmssVrfNativeUrl="$native_url"

# Negative 2: tampered archive from download URL must fail SHA-256 verification and leave no files.
expect_fail_with "tampered downloaded archive" "SHA-256 mismatch" \
    nimble --nimbleDir:"$tampered_nimble_dir" -y build -d:release --mm:orc --threads:on \
    -d:ethXmssVrfNativeUrl="$tampered_url" -d:ethXmssVrfAllowInsecureUrl
if find "$project/nimbledir-tampered" \( -name 'libeth_xmss_vrf_native.a' -o -name '*.part.*' \) | grep -q .; then
    echo "ERROR: tampered archive or partial temp file was left in cache" >&2
    exit 1
fi

# Positive 1: first build downloads, verifies SHA-256, caches, links, and runs under --mm:orc.
nimble --nimbleDir:"$nimble_dir" -y build -d:release --mm:orc --threads:on \
    -d:ethXmssVrfNativeUrl="$native_url" -d:ethXmssVrfAllowInsecureUrl
cached_archive=$(find "$project/nimbledir" -name 'libeth_xmss_vrf_native.a' | head -n 1)
test -f "$cached_archive"
ls -l "$cached_archive"
if [ -f consumer.exe ]; then ./consumer.exe; else ./consumer; fi

# Positive 2: second build under --mm:refc with an invalid URL proves cache hit + SHA-256 re-verification.
nimble --nimbleDir:"$nimble_dir" -y build -d:release --mm:refc --threads:on \
    -d:ethXmssVrfNativeUrl="file:///nonexistent-cache-check" -d:ethXmssVrfAllowInsecureUrl
binary=consumer
if [ -f consumer.exe ]; then binary=consumer.exe; fi
"./$binary"
if [ -n "$out" ]; then
    install -T -m 0755 "$binary" "$out"
fi

# Negative 3: tampering with the cached archive must fail closed even when a valid URL is configured.
printf 'corrupted-cache' > "$cached_archive"
rm -f consumer consumer.exe
expect_fail_with "tampered cached archive" "SHA-256 mismatch" \
    nimble --nimbleDir:"$nimble_dir" -y build -d:release --mm:orc --threads:on \
    -d:ethXmssVrfNativeUrl="$native_url" -d:ethXmssVrfAllowInsecureUrl

# Negative 4: unpinned vVERSION tag without SHA-256 digests must fail closed.
mkdir "$project/consumer-unpinned"
cp -R "$project/consumer/src" "$project/consumer-unpinned/src"
sed "s/#nim-v$version/#v$version/" "$project/consumer/consumer.nimble" > "$project/consumer-unpinned/consumer.nimble"
cd "$project/consumer-unpinned"
expect_fail_with "unpinned v$version tag" "has no pinned SHA-256" \
    nimble --nimbleDir:"$unpinned_nimble_dir" -y build -d:release --mm:orc --threads:on \
    -d:ethXmssVrfNativeUrl="$native_url" -d:ethXmssVrfAllowInsecureUrl

echo "consumer built and verified (orc + refc + cache hit + negative SHA-256 controls) against eth_xmss_vrf nim-v$version"
