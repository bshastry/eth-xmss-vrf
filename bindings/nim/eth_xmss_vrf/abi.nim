## Declarations of the internal `exv_*` bridge ABI and the link flags for its static archive.
##
## The archive is `native/<target>/libeth_xmss_vrf_native.a` inside this package. When
## `-d:ethXmssVrfNativeDir=DIR` is not set, `abi.nim` downloads `eth-xmss-vrf-native-<target>.a`
## from the release's GitHub Release over HTTPS and verifies its SHA-256 digest against the pinned
## per-target checksum (embedded on `nim-v<version>` release tags, or overridden via
## `-d:ethXmssVrfNativeSha256=<64-hex>`) before caching and on every subsequent build before
## linking. Pass `-d:ethXmssVrfNativeUrl=URL` to override the download base URL (HTTPS required
## unless `-d:ethXmssVrfAllowInsecureUrl` is also set), or `-d:ethXmssVrfNativeDir=DIR` to link a
## local `libeth_xmss_vrf_native.a` directly (offline builds / custom targets; optionally combined
## with `-d:ethXmssVrfNativeSha256=<64-hex>` to verify the local archive before linking).

{.push raises: [], gcsafe.}

from std/os import parentDir, `/`, fileExists

const
  ethXmssVrfVersion = "0.4.1" # x-release-please-version
  ethXmssVrfNativeDir {.strdefine.} = ""
  ethXmssVrfNativeUrl {.strdefine, used.} =
    "https://github.com/ethereum/eth-xmss-vrf/releases/download/v" & ethXmssVrfVersion
  ethXmssVrfNativeSha256 {.strdefine, used.} = ""
  ethXmssVrfAllowInsecureUrl {.booldefine, used.} = false
  packageDir = currentSourcePath().parentDir().parentDir()
  exvHeader = packageDir / "include" / "eth_xmss_vrf_native.h"

when hostOS == "windows":
  from std/os import quoteShellWindows
  func quoteHostShell(s: string): string {.compileTime.} = quoteShellWindows(s)
  when ethXmssVrfNativeDir.len == 0 or ethXmssVrfNativeSha256.len > 0:
    from std/strutils import replace
    func quotePs(s: string): string {.compileTime.} = "'" & s.replace("'", "''") & "'"
else:
  from std/os import quoteShellPosix
  func quoteHostShell(s: string): string {.compileTime.} = quoteShellPosix(s)

when ethXmssVrfNativeDir.len == 0 or ethXmssVrfNativeSha256.len > 0:
  from std/strutils import strip, toLowerAscii

  func isSha256Hex(s: string): bool {.compileTime.} =
    if s.len != 64:
      return false
    for c in s:
      if c notin {'0'..'9', 'a'..'f'}:
        return false
    true

when ethXmssVrfNativeDir.len == 0:
  from std/strutils import startsWith

const
  bundledTarget {.used.} =
    when defined(linux) and not defined(musl) and not defined(android) and defined(amd64):
      "x86_64-linux-gnu"
    elif defined(linux) and not defined(musl) and not defined(android) and defined(arm64):
      "aarch64-linux-gnu"
    elif defined(macosx) and (defined(amd64) or defined(arm64)):
      "universal-macos"
    elif defined(windows) and defined(amd64) and not defined(vcc):
      "x86_64-windows-gnu"
    else:
      ""

  # Per-target SHA-256 digests of `eth-xmss-vrf-native-<target>.a`.
  # Empty on development refs and `v<version>`; populated automatically on the
  # `nim-v<version>` release tag by `bindings/nim/scripts/pin-checksums.sh`.
  bundledSha256 {.used.} =
    when bundledTarget == "x86_64-linux-gnu":
      "" # eth-xmss-vrf-sha256: x86_64-linux-gnu
    elif bundledTarget == "aarch64-linux-gnu":
      "" # eth-xmss-vrf-sha256: aarch64-linux-gnu
    elif bundledTarget == "universal-macos":
      "" # eth-xmss-vrf-sha256: universal-macos
    elif bundledTarget == "x86_64-windows-gnu":
      "" # eth-xmss-vrf-sha256: x86_64-windows-gnu
    else:
      ""

when ethXmssVrfNativeDir.len > 0:
  const nativeArchive = ethXmssVrfNativeDir / "libeth_xmss_vrf_native.a"
  when not fileExists(nativeArchive):
    {.error: "missing native archive: " & nativeArchive & " (pass -d:ethXmssVrfNativeDir=DIR)".}
  when ethXmssVrfNativeSha256.len > 0:
    const expectedSha256 = ethXmssVrfNativeSha256.strip().toLowerAscii()
    when not isSha256Hex(expectedSha256):
      {.error: "invalid -d:ethXmssVrfNativeSha256 value (expected 64 lowercase/uppercase hex characters)".}
    const
      verifyLocal =
        when hostOS == "windows":
          "powershell.exe -NoProfile -NonInteractive -Command " & quoteShellWindows(
            "$ErrorActionPreference='Stop'; " &
            "$dst=" & quotePs(nativeArchive) & "; " &
            "$expected=" & quotePs(expectedSha256) & "; " &
            "$actual=(Get-FileHash -Algorithm SHA256 -LiteralPath $dst).Hash.ToLowerInvariant(); " &
            "if ($actual -ne $expected) { " &
              "throw ('SHA-256 mismatch for ' + $dst + ': expected ' + $expected + ', got ' + $actual) " &
            "}"
          )
        else:
          "sh -c 'dst=$1; expected=$2; " &
            "if command -v sha256sum >/dev/null 2>&1; then actual=$(sha256sum < \"$dst\" | awk \"{print \\$1}\"); " &
            "elif command -v shasum >/dev/null 2>&1; then actual=$(shasum -a 256 < \"$dst\" | awk \"{print \\$1}\"); " &
            "elif command -v openssl >/dev/null 2>&1; then actual=$(openssl dgst -sha256 -r < \"$dst\" | awk \"{print \\$1}\"); " &
            "else echo \"missing sha256sum, shasum, and openssl\" >&2; exit 1; fi; " &
            "actual=$(printf \"%s\" \"$actual\" | LC_ALL=C tr \"A-F\" \"a-f\"); " &
            "if [ \"$actual\" != \"$expected\" ]; then " &
              "echo \"SHA-256 mismatch for $dst: expected $expected, got $actual\" >&2; exit 1; " &
            "fi' sh " & quoteShellPosix(nativeArchive) & " " & quoteShellPosix(expectedSha256)
      verifiedLocal = gorgeEx(verifyLocal)
    when verifiedLocal.exitCode != 0:
      {.error: "eth_xmss_vrf failed to verify " & nativeArchive & ": " & verifiedLocal.output.}
else:
  when bundledTarget.len == 0:
    {.error: "eth_xmss_vrf has no prebuilt native archive for this target; pass -d:ethXmssVrfNativeDir=DIR".}
  const
    expectedSha256 =
      (if ethXmssVrfNativeSha256.len > 0: ethXmssVrfNativeSha256 else: bundledSha256).strip().toLowerAscii()
  when not isSha256Hex(expectedSha256):
    when ethXmssVrfNativeSha256.len > 0:
      {.error: "invalid -d:ethXmssVrfNativeSha256 value (expected 64 lowercase/uppercase hex characters)".}
    else:
      {.error: "eth_xmss_vrf has no pinned SHA-256 digest for " & bundledTarget &
        " on this ref; depend on #nim-v" & ethXmssVrfVersion &
        ", pass -d:ethXmssVrfNativeSha256=<64-hex>, or pass -d:ethXmssVrfNativeDir=DIR".}
  const
    nativeArchive = packageDir / "native" / bundledTarget / "libeth_xmss_vrf_native.a"
    baseUrl = ethXmssVrfNativeUrl.strip(leading = false, chars = {'/'})
    nativeUrl = baseUrl & "/eth-xmss-vrf-native-" & bundledTarget & ".a"
  when not nativeUrl.startsWith("https://") and not ethXmssVrfAllowInsecureUrl:
    {.error: "eth_xmss_vrf refuses non-HTTPS archive URL: " & nativeUrl &
      " (pass -d:ethXmssVrfAllowInsecureUrl to override)".}
  const
    protoFlag = if nativeUrl.startsWith("https://"): "--proto =https " else: ""
    fetchAndVerify =
      when hostOS == "windows":
        "powershell.exe -NoProfile -NonInteractive -Command " & quoteShellWindows(
          "$ErrorActionPreference='Stop'; " &
          "$dst=" & quotePs(nativeArchive) & "; " &
          "$url=" & quotePs(nativeUrl) & "; " &
          "$expected=" & quotePs(expectedSha256) & "; " &
          "function Verify-File($p) { " &
            "$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLowerInvariant(); " &
            "if ($actual -ne $expected) { " &
              "throw ('SHA-256 mismatch for ' + $p + ': expected ' + $expected + ', got ' + $actual) " &
            "} " &
          "}; " &
          "if (Test-Path -LiteralPath $dst -PathType Leaf) { Verify-File $dst; exit 0 }; " &
          "$tmp=$dst + '.part.' + [IO.Path]::GetRandomFileName(); " &
          "try { " &
            "& curl.exe -fsSL --retry 3 " & protoFlag & "--create-dirs -o $tmp -- $url; " &
            "if ($LASTEXITCODE -ne 0) { throw ('curl.exe exited with code ' + $LASTEXITCODE) }; " &
            "Verify-File $tmp; " &
            "Move-Item -Force -LiteralPath $tmp -Destination $dst; " &
            "Verify-File $dst " &
          "} catch { " &
            "Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $tmp; " &
            "if (Test-Path -LiteralPath $dst -PathType Leaf) { Verify-File $dst; exit 0 }; " &
            "throw " &
          "}"
        )
      else:
        "sh -c 'dst=$1; url=$2; expected=$3; " &
          "hash_file() { " &
            "if command -v sha256sum >/dev/null 2>&1; then sha256sum < \"$1\" | awk \"{print \\$1}\"; " &
            "elif command -v shasum >/dev/null 2>&1; then shasum -a 256 < \"$1\" | awk \"{print \\$1}\"; " &
            "elif command -v openssl >/dev/null 2>&1; then openssl dgst -sha256 -r < \"$1\" | awk \"{print \\$1}\"; " &
            "else echo \"missing sha256sum, shasum, and openssl\" >&2; return 1; fi; " &
          "}; " &
          "verify_file() { " &
            "actual=$(hash_file \"$1\") || return 1; " &
            "actual=$(printf \"%s\" \"$actual\" | LC_ALL=C tr \"A-F\" \"a-f\"); " &
            "if [ \"$actual\" != \"$expected\" ]; then " &
              "echo \"SHA-256 mismatch for $1: expected $expected, got $actual\" >&2; return 1; " &
            "fi; " &
          "}; " &
          "if [ -f \"$dst\" ]; then verify_file \"$dst\"; exit $?; fi; " &
          "tmp=\"${dst}.part.$$\"; " &
          "if curl -fsSL --retry 3 " & protoFlag & "--create-dirs -o \"$tmp\" -- \"$url\" && verify_file \"$tmp\" && mv -f \"$tmp\" \"$dst\"; then " &
            "verify_file \"$dst\"; exit $?; " &
          "else " &
            "rm -f \"$tmp\"; [ -f \"$dst\" ] && verify_file \"$dst\"; exit $?; " &
          "fi' sh " & quoteShellPosix(nativeArchive) & " " & quoteShellPosix(nativeUrl) & " " & quoteShellPosix(expectedSha256)
    fetched = gorgeEx(fetchAndVerify)
  when fetched.exitCode != 0 or not fileExists(nativeArchive):
    {.error: "eth_xmss_vrf failed to fetch/verify " & nativeUrl & ": " & fetched.output &
      "; pass -d:ethXmssVrfNativeDir=DIR to link a local libeth_xmss_vrf_native.a".}

{.passl: quoteHostShell(nativeArchive).}
when defined(linux):
  {.passl: "-Wl,--no-relax -lgcc_s -lutil -lrt -lpthread -lm -ldl".}
elif defined(macosx):
  {.passl: "-lm".}
elif defined(windows):
  {.passl: "-lkernel32 -lntdll -luserenv -lws2_32 -ldbghelp -lsynchronization".}

type
  ExvBuffer* {.importc: "exv_buffer", header: exvHeader, bycopy.} = object
    data*: ptr byte
    len*: csize_t

  ExvXmssSecretKey* {.importc: "exv_xmss_secret_key", header: exvHeader, incompleteStruct.} = object
  ExvVrfSecretKey* {.importc: "exv_vrf_secret_key", header: exvHeader, incompleteStruct.} = object

proc exvLastError*(output: ptr ExvBuffer): int32 {.importc: "exv_last_error", header: exvHeader.}
proc exvBufferFree*(data: ptr byte, len: csize_t) {.importc: "exv_buffer_free", header: exvHeader.}

# XMSS
proc exvXmssSecretKeyFromSeed*(
  seed: ptr byte, seedLen: csize_t, logLifetime: uint32, output: ptr ptr ExvXmssSecretKey): int32 {.
  importc: "exv_xmss_secret_key_from_seed", header: exvHeader.}
proc exvXmssSecretKeyToBytes*(key: ptr ExvXmssSecretKey, output: ptr ExvBuffer): int32 {.
  importc: "exv_xmss_secret_key_to_bytes", header: exvHeader.}
proc exvXmssSecretKeyCacheToBytes*(key: ptr ExvXmssSecretKey, output: ptr ExvBuffer): int32 {.
  importc: "exv_xmss_secret_key_cache_to_bytes", header: exvHeader.}
proc exvXmssSecretKeyFromCacheBytes*(
  seed: ptr byte, seedLen: csize_t, publicKey: ptr byte, publicKeyLen: csize_t,
  cache: ptr byte, cacheLen: csize_t, output: ptr ptr ExvXmssSecretKey): int32 {.
  importc: "exv_xmss_secret_key_from_cache_bytes", header: exvHeader.}
proc exvXmssSecretKeyPublicKey*(key: ptr ExvXmssSecretKey, output: ptr ExvBuffer): int32 {.
  importc: "exv_xmss_secret_key_public_key", header: exvHeader.}
proc exvXmssSecretKeyLeafIndices*(key: ptr ExvXmssSecretKey, first, last: ptr uint32): int32 {.
  importc: "exv_xmss_secret_key_leaf_indices", header: exvHeader.}
proc exvXmssSecretKeySign*(
  key: ptr ExvXmssSecretKey, message: ptr byte, messageLen: csize_t, leafIndex: uint32,
  output: ptr ExvBuffer): int32 {.
  importc: "exv_xmss_secret_key_sign", header: exvHeader.}
proc exvXmssSecretKeyDestroy*(key: ptr ExvXmssSecretKey) {.
  importc: "exv_xmss_secret_key_destroy", header: exvHeader.}
proc exvXmssVerify*(
  publicKey: ptr byte, publicKeyLen: csize_t, message: ptr byte, messageLen: csize_t,
  signature: ptr byte, signatureLen: csize_t): int32 {.
  importc: "exv_xmss_verify", header: exvHeader.}

# VRF
proc exvVrfSecretKeyFromSeed*(
  seed: ptr byte, seedLen: csize_t, first, last: uint32, output: ptr ptr ExvVrfSecretKey): int32 {.
  importc: "exv_vrf_secret_key_from_seed", header: exvHeader.}
proc exvVrfSecretKeyToBytes*(key: ptr ExvVrfSecretKey, output: ptr ExvBuffer): int32 {.
  importc: "exv_vrf_secret_key_to_bytes", header: exvHeader.}
proc exvVrfSecretKeyCacheToBytes*(key: ptr ExvVrfSecretKey, output: ptr ExvBuffer): int32 {.
  importc: "exv_vrf_secret_key_cache_to_bytes", header: exvHeader.}
proc exvVrfSecretKeyFromCacheBytes*(
  seed: ptr byte, seedLen: csize_t, publicKey: ptr byte, publicKeyLen: csize_t,
  cache: ptr byte, cacheLen: csize_t, output: ptr ptr ExvVrfSecretKey): int32 {.
  importc: "exv_vrf_secret_key_from_cache_bytes", header: exvHeader.}
proc exvVrfSecretKeyPublicKey*(key: ptr ExvVrfSecretKey, output: ptr ExvBuffer): int32 {.
  importc: "exv_vrf_secret_key_public_key", header: exvHeader.}
proc exvVrfSecretKeySlots*(key: ptr ExvVrfSecretKey, first, last: ptr uint32): int32 {.
  importc: "exv_vrf_secret_key_slots", header: exvHeader.}
proc exvVrfSecretKeyProve*(
  key: ptr ExvVrfSecretKey, slot: uint32, output: ptr ExvBuffer): int32 {.
  importc: "exv_vrf_secret_key_prove", header: exvHeader.}
proc exvVrfSecretKeyDestroy*(key: ptr ExvVrfSecretKey) {.
  importc: "exv_vrf_secret_key_destroy", header: exvHeader.}
proc exvVrfVerify*(
  publicKey: ptr byte, publicKeyLen: csize_t, slot: uint64,
  proof: ptr byte, proofLen: csize_t): int32 {.
  importc: "exv_vrf_verify", header: exvHeader.}
