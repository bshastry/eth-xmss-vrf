#!/bin/sh
# Create and push the checksum-pinned nim-vX.Y.Z tag on top of the checked-out vX.Y.Z commit.
# Idempotent on retry: if origin already has nim-vX.Y.Z with the exact same base commit and
# pinned tree, exits 0; if it differs, fails closed without overwriting.
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 RELEASE_TAG SHA256SUMS_FILE" >&2
    exit 64
fi

tag=${1#refs/tags/}
sums_file=$2
nim_tag="nim-${tag}"
abi_file="bindings/nim/eth_xmss_vrf/abi.nim"
base_commit=$(git rev-parse HEAD)

sh bindings/nim/scripts/pin-checksums.sh "$sums_file" "$abi_file"
changed=$(git diff --name-only)
if [ "$changed" != "$abi_file" ]; then
    echo "ERROR: unexpected modified files while pinning checksums: $changed" >&2
    exit 1
fi

if [ -n "$(git ls-remote --tags origin "refs/tags/${nim_tag}")" ]; then
    git fetch --depth=2 origin "refs/tags/${nim_tag}:refs/tags/existing-${nim_tag}"
    existing_parent=$(git rev-parse "existing-${nim_tag}^" 2>/dev/null || true)
    if [ "$existing_parent" = "$base_commit" ] && git diff --quiet "existing-${nim_tag}"; then
        echo "tag '${nim_tag}' already exists with identical pinned checksums; skipping push"
        exit 0
    fi
    echo "ERROR: tag '${nim_tag}' already exists with different contents; refusing to overwrite" >&2
    exit 1
fi

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git commit -m "chore(nim): pin native archive SHA-256 checksums for ${tag}" -- "$abi_file"
git tag -a "${nim_tag}" -m "Nim bindings for ${tag} with pinned native archive SHA-256 checksums"
git push origin "refs/tags/${nim_tag}"
