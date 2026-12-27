//! Shared Ethereum Keccak-256 and FIPS 202 SHAKE256 primitives.
//!
//! Under `std`, backed by RustCrypto (`sha3`, `keccak`, `zeroize`) with parallel SIMD batching
//! (`hash_many`, `shake256_many`) via runtime-detected AVX-512, AVX2, or AArch64 SHA3 backends.
//! Under `no_std` (`--no-default-features`), backed by the zero-dependency scalar implementation
//! in `scalar`.

#[cfg(any(not(feature = "std"), test))]
mod scalar;
#[cfg(feature = "std")]
mod simd;
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[allow(unsafe_code, clippy::incompatible_msrv)]
// AVX-512 intrinsics require Rust 1.89+, matching the `std` dependency `keccak 0.2.4`;
// `no_std` builds remain 100% safe and compatible with MSRV 1.88.
mod x86_simd;

/// Full Keccak-256 digest length in bytes.
pub(crate) const OUT_LEN: usize = 32;
/// A 32-byte Keccak-256 digest.
pub(crate) type Hash = [u8; OUT_LEN];
/// Sponge rate in bytes for both Keccak-256 and SHAKE256: `(1600 - 2 * 256) / 8`.
pub(crate) const RATE: usize = 136;

#[cfg(not(feature = "std"))]
pub(crate) use scalar::{hash, hash_parts, shake256};
#[cfg(all(feature = "std", test))]
pub(crate) use simd::hash_many;
#[cfg(feature = "std")]
pub(crate) use simd::{
    hash, hash_parts, shake256, shake256_many, vrf_batch_subtrees, vrf_hash_leaves, vrf_hash_nodes,
    vrf_secret_batch_single, wipe, wots_leaves_fused, wots_open_batched, xmss_grind_randomizer, xmss_merkle_nodes,
};
