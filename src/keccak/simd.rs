//! RustCrypto-backed Ethereum Keccak-256 and FIPS 202 SHAKE256 primitives with parallel SIMD
//! batching (`hash_many`, `shake256_many`) and L1-fused leanXMSS / leanVRF kernels via
//! runtime-detected AVX-512, AVX2, or AArch64 SHA3 backends.

use ::keccak::{Backend, BackendClosure, Keccak, ParState1600, State1600};
use sha3::digest::{ExtendableOutput, Update, XofReader};
use sha3::{Digest as Sha3Digest, Keccak256, Shake256};
use zeroize::Zeroize;

use super::{Hash, OUT_LEN, RATE};

const RATE_LANES: usize = RATE / 8;

/// Domain separation byte for Ethereum's original Keccak-256 (not NIST SHA3-256's `0x06`).
const KECCAK_PAD: u8 = 0x01;
/// Domain separation byte for FIPS 202 SHAKE256.
const SHAKE_PAD: u8 = 0x1F;
/// Closing padding bit of both Keccak-256 and SHAKE256.
const PAD_LAST: u8 = 0x80;
/// `PAD_LAST` placed in byte 135 (high byte of lane 16).
const PAD_LAST_LANE: u64 = (PAD_LAST as u64) << 56;

/// Dispatches parallel Keccak-f\[1600\] operations to the runtime-selected RustCrypto backend
/// (`AVX-512`, `AVX2`, `AArch64 SHA3`, or scalar), monomorphized per backend.
enum ParOp<'a> {
    #[cfg(test)]
    Hash {
        data: &'a [u8],
        len: usize,
        out: &'a mut [u8],
    },
    Shake {
        data: &'a [u8],
        len: usize,
        out: &'a mut [u8],
        out_len: usize,
    },
    WotsLeaves {
        pp: &'a [u8; 20],
        seed: &'a [u8; 32],
        first: u32,
        out: &'a mut [[u8; 20]],
    },
    WotsOpen {
        pp: &'a [u8; 20],
        leaf_index: u32,
        digits: &'a [u8; 80],
        values: &'a mut [[u8; 20]; 80],
    },
    XmssNodes {
        pp: &'a [u8; 20],
        level: u32,
        first_j: u32,
        children: &'a [[u8; 20]],
        out: &'a mut [[u8; 20]],
    },
    XmssGrind {
        template: &'a [u8; 124],
        base_hi: u32,
        base_lo: u128,
        max_trials: u64,
        result: &'a mut Option<(u64, Hash)>,
    },
    VrfBatchSubtrees {
        seed: &'a [u8; 32],
        first_batch: u64,
        num_batches: usize,
        target_level: usize,
        out: &'a mut [[u8; 40]],
    },
    VrfLeaves {
        first_slot: u64,
        secrets: &'a [[u8; 40]],
        out: &'a mut [[u8; 40]],
    },
    VrfNodes {
        children: &'a [[u8; 40]],
        out: &'a mut [[u8; 40]],
    },
}

impl BackendClosure for ParOp<'_> {
    fn call_once<B: Backend>(self) {
        match self {
            #[cfg(test)]
            Self::Hash { data, len, out } => hash_many_with::<B>(data, len, out),
            Self::Shake {
                data,
                len,
                out,
                out_len,
            } => shake256_many_with::<B>(data, len, out, out_len),
            Self::WotsLeaves { pp, seed, first, out } => wots_leaves_with::<B>(pp, seed, first, out),
            Self::WotsOpen {
                pp,
                leaf_index,
                digits,
                values,
            } => wots_open_with::<B>(pp, leaf_index, digits, values),
            Self::XmssNodes {
                pp,
                level,
                first_j,
                children,
                out,
            } => xmss_merkle_nodes_with::<B>(pp, level, first_j, children, out),
            Self::XmssGrind {
                template,
                base_hi,
                base_lo,
                max_trials,
                result,
            } => *result = xmss_grind_with::<B>(template, base_hi, base_lo, max_trials),
            Self::VrfBatchSubtrees {
                seed,
                first_batch,
                num_batches,
                target_level,
                out,
            } => vrf_batch_subtrees_with::<B>(seed, first_batch, num_batches, target_level, out),
            Self::VrfLeaves {
                first_slot,
                secrets,
                out,
            } => vrf_hash_leaves_with::<B>(first_slot, secrets, out),
            Self::VrfNodes { children, out } => vrf_hash_nodes_with::<B>(children, out),
        }
    }
}

/// Zeroes `items`, best effort, using `zeroize`.
pub(crate) fn wipe<T: Zeroize>(items: &mut [T]) {
    for item in items {
        item.zeroize();
    }
}

/// Keccak-256 of `data`.
pub(crate) fn hash(data: &[u8]) -> Hash {
    Keccak256::digest(data).into()
}

/// Keccak-256 of `parts` concatenated. With `sha3`'s `zeroize` feature, the internal sponge state
/// is wiped on drop.
pub(crate) fn hash_parts(parts: &[&[u8]]) -> Hash {
    let mut hasher = Keccak256::new();
    for part in parts {
        Sha3Digest::update(&mut hasher, part);
    }
    hasher.finalize().into()
}

/// FIPS 202 SHAKE256 of `parts` concatenated, squeezed into `out`.
/// With `sha3`'s `zeroize` feature, the internal sponge state is wiped on drop.
pub(crate) fn shake256(parts: &[&[u8]], out: &mut [u8]) {
    let mut hasher = Shake256::default();
    for part in parts {
        Update::update(&mut hasher, part);
    }
    hasher.finalize_xof().read(out);
}

#[inline]
fn xor_full_block(state: &mut State1600, block: &[u8]) {
    for (lane, &chunk) in state[..RATE_LANES].iter_mut().zip(block.as_chunks::<8>().0) {
        *lane ^= u64::from_le_bytes(chunk);
    }
}

#[inline]
fn xor_padded_tail(state: &mut State1600, tail: &[u8], pad_first: u8) {
    let mut block = [0u8; RATE];
    block[..tail.len()].copy_from_slice(tail);
    block[tail.len()] ^= pad_first;
    block[RATE - 1] ^= PAD_LAST;
    xor_full_block(state, &block);
    block.zeroize();
}

#[inline]
fn read_bytes(state: &State1600, dst: &mut [u8]) {
    let (full, rem) = dst.as_chunks_mut::<8>();
    for (lane, chunk) in state.iter().zip(full.iter_mut()) {
        *chunk = lane.to_le_bytes();
    }
    if !rem.is_empty() {
        rem.copy_from_slice(&state[full.len()].to_le_bytes()[..rem.len()]);
    }
}

#[inline]
fn unpack_pp(pp: &[u8; 20]) -> (u64, u64, u64) {
    let p0 = u64::from_le_bytes(pp[0..8].try_into().unwrap());
    let p1 = u64::from_le_bytes(pp[8..16].try_into().unwrap());
    let p2 = u64::from_le_bytes([pp[16], pp[17], pp[18], pp[19], 0, 0, 0, 0]);
    (p0, p1, p2)
}

#[inline]
fn unpack_seed(seed: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes(seed[0..8].try_into().unwrap()),
        u64::from_le_bytes(seed[8..16].try_into().unwrap()),
        u64::from_le_bytes(seed[16..24].try_into().unwrap()),
        u64::from_le_bytes(seed[24..32].try_into().unwrap()),
    ]
}

#[inline]
fn write_digest20(state: &State1600, dst: &mut [u8; 20]) {
    dst[0..8].copy_from_slice(&state[0].to_le_bytes());
    dst[8..16].copy_from_slice(&state[1].to_le_bytes());
    dst[16..20].copy_from_slice(&(state[2] as u32).to_le_bytes());
}

#[inline]
fn read_digest20(src: &[u8; 20]) -> (u64, u64, u64) {
    let d0 = u64::from_le_bytes(src[0..8].try_into().unwrap());
    let d1 = u64::from_le_bytes(src[8..16].try_into().unwrap());
    let d2 = u64::from(u32::from_le_bytes(src[16..20].try_into().unwrap()));
    (d0, d1, d2)
}

#[inline]
fn write_value40(words: &[u64; 5], dst: &mut [u8; 40]) {
    for m in 0..5 {
        dst[m * 8..(m + 1) * 8].copy_from_slice(&words[m].to_le_bytes());
    }
}

#[inline]
fn read_value40(src: &[u8; 40]) -> [u64; 5] {
    core::array::from_fn(|m| u64::from_le_bytes(src[m * 8..(m + 1) * 8].try_into().unwrap()))
}

/// Batched Keccak-256 of `n = data.len() / len` equal-length inputs (`len` bytes each), writing
/// `n * OUT_LEN` bytes to `out` using RustCrypto's parallel SIMD `keccak` backend.
#[cfg(test)]
pub(crate) fn hash_many(data: &[u8], len: usize, out: &mut [u8]) {
    assert!(len > 0, "hash_many requires non-zero input length");
    let count = data.len() / len;
    assert_eq!(data.len(), count * len);
    assert_eq!(out.len(), count * OUT_LEN);
    Keccak::new().with_backend(ParOp::Hash { data, len, out });
}

#[cfg(test)]
fn hash_many_with<B: Backend>(data: &[u8], len: usize, out: &mut [u8]) {
    let par_f1600 = B::get_par_f1600();
    let mut states = ParState1600::<B>::default();
    let width = states.len();
    let count = data.len() / len;
    let full_blocks = len / RATE;
    let tail_offset = full_blocks * RATE;

    let mut i = 0;
    while i + width <= count {
        states.fill([0u64; 25]);
        for block in 0..full_blocks {
            let off = block * RATE;
            for lane in 0..width {
                let start = (i + lane) * len + off;
                xor_full_block(&mut states[lane], &data[start..start + RATE]);
            }
            par_f1600(&mut states);
        }
        for lane in 0..width {
            let start = (i + lane) * len;
            xor_padded_tail(&mut states[lane], &data[start + tail_offset..start + len], KECCAK_PAD);
        }
        par_f1600(&mut states);
        for lane in 0..width {
            let dst = (i + lane) * OUT_LEN;
            read_bytes(&states[lane], &mut out[dst..dst + OUT_LEN]);
        }
        i += width;
    }

    wipe(&mut states);

    for k in i..count {
        let digest = hash(&data[k * len..(k + 1) * len]);
        out[k * OUT_LEN..(k + 1) * OUT_LEN].copy_from_slice(&digest);
    }
}

/// Batched FIPS 202 SHAKE256 of `n = data.len() / len` equal-length one-block inputs
/// (`0 < len < RATE`), squeezing `out_len` bytes per input into `out` and wiping all intermediate
/// sponge states.
pub(crate) fn shake256_many(data: &[u8], len: usize, out: &mut [u8], out_len: usize) {
    assert!(len > 0 && len < RATE, "shake256_many expects one-block inputs");
    let count = data.len() / len;
    assert_eq!(data.len(), count * len);
    assert_eq!(out.len(), count * out_len);
    Keccak::new().with_backend(ParOp::Shake {
        data,
        len,
        out,
        out_len,
    });
}

fn shake256_many_with<B: Backend>(data: &[u8], len: usize, out: &mut [u8], out_len: usize) {
    let par_f1600 = B::get_par_f1600();
    let mut states = ParState1600::<B>::default();
    let width = states.len();
    let count = data.len() / len;

    let mut i = 0;
    while i + width <= count {
        states.fill([0u64; 25]);
        for lane in 0..width {
            let start = (i + lane) * len;
            xor_padded_tail(&mut states[lane], &data[start..start + len], SHAKE_PAD);
        }
        let mut written = 0;
        while written < out_len {
            par_f1600(&mut states);
            let take = (out_len - written).min(RATE);
            for lane in 0..width {
                let dst = (i + lane) * out_len + written;
                read_bytes(&states[lane], &mut out[dst..dst + take]);
            }
            written += take;
        }
        i += width;
    }

    wipe(&mut states);

    for k in i..count {
        shake256(
            &[&data[k * len..(k + 1) * len]],
            &mut out[k * out_len..(k + 1) * out_len],
        );
    }
}

// ---------------------------------------------------------------------------
// Fused L1 leanXMSS kernels
// ---------------------------------------------------------------------------

/// Computes `out.len()` consecutive leanXMSS WOTS+C Merkle leaves starting at `first`, streaming
/// SHAKE256 secret derivation -> 3 WOTS chain steps -> `wots_pk` compression directly in Keccak
/// lanes with zero heap allocations.
pub(crate) fn wots_leaves_fused(pp: &[u8; 20], seed: &[u8; 32], first: u32, out: &mut [[u8; 20]]) {
    if out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::x86_simd::wots_leaves_fused(pp, seed, first, out) {
        return;
    }
    wots_leaves_fallback(pp, seed, first, out);
}

pub(super) fn wots_leaves_fallback(pp: &[u8; 20], seed: &[u8; 32], first: u32, out: &mut [[u8; 20]]) {
    Keccak::new().with_backend(ParOp::WotsLeaves { pp, seed, first, out });
}

fn wots_leaves_with<B: Backend>(pp: &[u8; 20], seed: &[u8; 32], first: u32, out: &mut [[u8; 20]]) {
    const V: usize = 80;
    const ADRS_WOTS_PK: u64 = 1u64 << 40;
    const ADRS_WOTS_PRF: u64 = 5u64 << 40;

    let par_f1600 = B::get_par_f1600();
    let mut shake = ParState1600::<B>::default();
    let mut chain = ParState1600::<B>::default();
    let mut pk = ParState1600::<B>::default();
    let width = shake.len();

    let (p0, p1, p2) = unpack_pp(pp);
    let [s0, s1, s2, s3] = unpack_seed(seed);
    let prf_lane5 = s0 << 16;
    let prf_lane6 = (s0 >> 48) | (s1 << 16);
    let prf_lane7 = (s1 >> 48) | (s2 << 16);
    let prf_lane8 = (s2 >> 48) | (s3 << 16);
    let prf_lane9 = (s3 >> 48) | (u64::from(SHAKE_PAD) << 16);

    let mut lane3_chain = vec![0u64; width];
    let mut lane4_base = vec![0u64; width];
    let mut d0 = vec![0u64; width];
    let mut d1 = vec![0u64; width];
    let mut d2 = vec![0u64; width];

    let mut base = 0;
    while base < out.len() {
        let batch = (out.len() - base).min(width);

        shake.fill([0u64; 25]);
        pk.fill([0u64; 25]);

        for lane in 0..batch {
            let e = first + (base + lane) as u32;
            let e_be = e.to_be_bytes();
            let l3 = (u64::from(e_be[0]) << 48) | (u64::from(e_be[1]) << 56);
            let l4 = u64::from(e_be[2]) | (u64::from(e_be[3]) << 8);
            lane3_chain[lane] = l3;
            lane4_base[lane] = l4;

            // SHAKE256("P | ADRS_WOTS_PRF(e) | seed")
            let st = &mut shake[lane];
            st[0] = p0;
            st[1] = p1;
            st[2] = p2;
            st[3] = ADRS_WOTS_PRF | l3;
            st[4] = l4;
            st[5] = prf_lane5;
            st[6] = prf_lane6;
            st[7] = prf_lane7;
            st[8] = prf_lane8;
            st[9] = prf_lane9;
            st[16] = PAD_LAST_LANE;

            // Keccak256("P | ADRS_WOTS_PK(e) | chain_ends[0..80]")
            let pst = &mut pk[lane];
            pst[0] = p0;
            pst[1] = p1;
            pst[2] = p2;
            pst[3] = ADRS_WOTS_PK | l3;
            pst[4] = l4;
        }

        // First SHAKE256 squeeze block (bytes 0..136).
        par_f1600(&mut shake);
        let mut s_w = 0usize;
        let mut p_w = 5usize;

        for i in 0..V {
            // Pull 20-byte chain start from `shake`.
            if i & 1 == 0 {
                for lane in 0..batch {
                    d0[lane] = shake[lane][s_w];
                }
                s_w += 1;
                if s_w == RATE_LANES {
                    par_f1600(&mut shake);
                    s_w = 0;
                }
                for lane in 0..batch {
                    d1[lane] = shake[lane][s_w];
                }
                s_w += 1;
                if s_w == RATE_LANES {
                    par_f1600(&mut shake);
                    s_w = 0;
                }
                for lane in 0..batch {
                    d2[lane] = shake[lane][s_w] & 0xffff_ffff;
                }
            } else {
                for lane in 0..batch {
                    d0[lane] = shake[lane][s_w] >> 32;
                }
                s_w += 1;
                if s_w == RATE_LANES {
                    par_f1600(&mut shake);
                    s_w = 0;
                }
                for lane in 0..batch {
                    let w1 = shake[lane][s_w];
                    d0[lane] |= w1 << 32;
                    d1[lane] = w1 >> 32;
                }
                s_w += 1;
                if s_w == RATE_LANES {
                    par_f1600(&mut shake);
                    s_w = 0;
                }
                for lane in 0..batch {
                    let w2 = shake[lane][s_w];
                    d1[lane] |= w2 << 32;
                    d2[lane] = w2 >> 32;
                }
                s_w += 1;
                if s_w == RATE_LANES && i + 1 < V {
                    par_f1600(&mut shake);
                    s_w = 0;
                }
            }

            // 3 WOTS chain steps directly in Keccak lanes.
            let i_word = (i as u64) << 40;
            for step in 0u64..3 {
                let step_word = step << 8;
                for lane in 0..batch {
                    let st = &mut chain[lane];
                    *st = [0u64; 25];
                    st[0] = p0;
                    st[1] = p1;
                    st[2] = p2;
                    st[3] = lane3_chain[lane];
                    st[4] = lane4_base[lane] | i_word;
                    st[5] = step_word | (d0[lane] << 16);
                    st[6] = (d0[lane] >> 48) | (d1[lane] << 16);
                    st[7] = (d1[lane] >> 48) | (d2[lane] << 16) | (u64::from(KECCAK_PAD) << 48);
                    st[16] = PAD_LAST_LANE;
                }
                par_f1600(&mut chain);
                for lane in 0..batch {
                    d0[lane] = chain[lane][0];
                    d1[lane] = chain[lane][1];
                    d2[lane] = chain[lane][2] & 0xffff_ffff;
                }
            }

            // Stream 20-byte chain end directly into `pk` sponge.
            if i & 1 == 0 {
                for lane in 0..batch {
                    pk[lane][p_w] ^= d0[lane] << 16;
                }
                p_w += 1;
                if p_w == RATE_LANES {
                    par_f1600(&mut pk);
                    p_w = 0;
                }
                for lane in 0..batch {
                    pk[lane][p_w] ^= (d0[lane] >> 48) | (d1[lane] << 16);
                }
                p_w += 1;
                if p_w == RATE_LANES {
                    par_f1600(&mut pk);
                    p_w = 0;
                }
                for lane in 0..batch {
                    pk[lane][p_w] ^= (d1[lane] >> 48) | (d2[lane] << 16);
                }
            } else {
                for lane in 0..batch {
                    pk[lane][p_w] ^= d0[lane] << 48;
                }
                p_w += 1;
                if p_w == RATE_LANES {
                    par_f1600(&mut pk);
                    p_w = 0;
                }
                for lane in 0..batch {
                    pk[lane][p_w] ^= (d0[lane] >> 16) | (d1[lane] << 48);
                }
                p_w += 1;
                if p_w == RATE_LANES {
                    par_f1600(&mut pk);
                    p_w = 0;
                }
                for lane in 0..batch {
                    pk[lane][p_w] ^= (d1[lane] >> 16) | (d2[lane] << 48);
                }
                p_w += 1;
                if p_w == RATE_LANES {
                    par_f1600(&mut pk);
                    p_w = 0;
                }
                for lane in 0..batch {
                    pk[lane][p_w] ^= d2[lane] >> 16;
                }
            }
        }

        debug_assert_eq!(p_w, 1);
        for lane in 0..batch {
            pk[lane][1] ^= u64::from(KECCAK_PAD) << 16;
            pk[lane][16] ^= PAD_LAST_LANE;
        }
        par_f1600(&mut pk);
        for lane in 0..batch {
            write_digest20(&pk[lane], &mut out[base + lane]);
        }

        base += batch;
    }

    wipe(&mut shake);
    wipe(&mut chain);
    wipe(&mut pk);
    wipe(&mut d0);
    wipe(&mut d1);
    wipe(&mut d2);
}

/// Opens all 80 WOTS chains of a single leaf in parallel SIMD batches (`values[i]` starts at chain
/// secret `i` and is stepped `digits[i]` times in-place).
pub(crate) fn wots_open_batched(pp: &[u8; 20], leaf_index: u32, digits: &[u8; 80], values: &mut [[u8; 20]; 80]) {
    #[cfg(target_arch = "x86_64")]
    if super::x86_simd::wots_open_batched(pp, leaf_index, digits, values) {
        return;
    }
    wots_open_fallback(pp, leaf_index, digits, values);
}

pub(super) fn wots_open_fallback(pp: &[u8; 20], leaf_index: u32, digits: &[u8; 80], values: &mut [[u8; 20]; 80]) {
    Keccak::new().with_backend(ParOp::WotsOpen {
        pp,
        leaf_index,
        digits,
        values,
    });
}

fn wots_open_with<B: Backend>(pp: &[u8; 20], leaf_index: u32, digits: &[u8; 80], values: &mut [[u8; 20]; 80]) {
    let par_f1600 = B::get_par_f1600();
    let mut states = ParState1600::<B>::default();
    let width = states.len();

    let (p0, p1, p2) = unpack_pp(pp);
    let e_be = leaf_index.to_be_bytes();
    let lane3 = (u64::from(e_be[0]) << 48) | (u64::from(e_be[1]) << 56);
    let lane4_base = u64::from(e_be[2]) | (u64::from(e_be[3]) << 8);

    // Group active chains by step 0, 1, 2 so every SIMD batch executes full useful work.
    for step in 0u8..3 {
        let step_word = u64::from(step) << 8;
        let mut active = [0usize; 80];
        let mut count = 0usize;
        for i in 0..80 {
            if digits[i] > step {
                active[count] = i;
                count += 1;
            }
        }
        let mut pos = 0;
        while pos < count {
            let batch = (count - pos).min(width);
            states.fill([0u64; 25]);
            for lane in 0..batch {
                let idx = active[pos + lane];
                let (d0, d1, d2) = read_digest20(&values[idx]);
                let st = &mut states[lane];
                st[0] = p0;
                st[1] = p1;
                st[2] = p2;
                st[3] = lane3;
                st[4] = lane4_base | ((idx as u64) << 40);
                st[5] = step_word | (d0 << 16);
                st[6] = (d0 >> 48) | (d1 << 16);
                st[7] = (d1 >> 48) | (d2 << 16) | (u64::from(KECCAK_PAD) << 48);
                st[16] = PAD_LAST_LANE;
            }
            par_f1600(&mut states);
            for lane in 0..batch {
                write_digest20(&states[lane], &mut values[active[pos + lane]]);
            }
            pos += batch;
        }
    }

    wipe(&mut states);
}

/// Computes `out.len()` consecutive leanXMSS Merkle parent nodes at `(level, first_j + k)` from
/// `children` (`2 * out.len()` digests) with direct Keccak lane packing.
pub(crate) fn xmss_merkle_nodes(pp: &[u8; 20], level: u32, first_j: u32, children: &[[u8; 20]], out: &mut [[u8; 20]]) {
    assert_eq!(children.len(), out.len() * 2);
    if out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::x86_simd::xmss_merkle_nodes(pp, level, first_j, children, out) {
        return;
    }
    xmss_merkle_nodes_fallback(pp, level, first_j, children, out);
}

pub(super) fn xmss_merkle_nodes_fallback(
    pp: &[u8; 20],
    level: u32,
    first_j: u32,
    children: &[[u8; 20]],
    out: &mut [[u8; 20]],
) {
    Keccak::new().with_backend(ParOp::XmssNodes {
        pp,
        level,
        first_j,
        children,
        out,
    });
}

fn xmss_merkle_nodes_with<B: Backend>(
    pp: &[u8; 20],
    level: u32,
    first_j: u32,
    children: &[[u8; 20]],
    out: &mut [[u8; 20]],
) {
    const ADRS_TREE: u64 = 2u64 << 40;
    let par_f1600 = B::get_par_f1600();
    let mut states = ParState1600::<B>::default();
    let width = states.len();

    let (p0, p1, p2) = unpack_pp(pp);
    let level_be = level.to_be_bytes();
    let lane4_level = (u64::from(level_be[0]) << 16)
        | (u64::from(level_be[1]) << 24)
        | (u64::from(level_be[2]) << 32)
        | (u64::from(level_be[3]) << 40);

    let mut base = 0;
    while base < out.len() {
        let batch = (out.len() - base).min(width);
        states.fill([0u64; 25]);
        for lane in 0..batch {
            let idx = base + lane;
            let j_be = (first_j + idx as u32).to_be_bytes();
            let (l0, l1, l2) = read_digest20(&children[2 * idx]);
            let (r0, r1, r2) = read_digest20(&children[2 * idx + 1]);

            let st = &mut states[lane];
            st[0] = p0;
            st[1] = p1;
            st[2] = p2;
            st[3] = ADRS_TREE;
            st[4] = lane4_level | (u64::from(j_be[0]) << 48) | (u64::from(j_be[1]) << 56);
            st[5] = u64::from(j_be[2]) | (u64::from(j_be[3]) << 8) | (l0 << 16);
            st[6] = (l0 >> 48) | (l1 << 16);
            st[7] = (l1 >> 48) | (l2 << 16) | (r0 << 48);
            st[8] = (r0 >> 16) | (r1 << 48);
            st[9] = (r1 >> 16) | (r2 << 48);
            st[10] = (r2 >> 16) | (u64::from(KECCAK_PAD) << 16);
            st[16] = PAD_LAST_LANE;
        }
        par_f1600(&mut states);
        for lane in 0..batch {
            write_digest20(&states[lane], &mut out[base + lane]);
        }
        base += batch;
    }
}

/// Finds the smallest `c < max_trials` whose 124-byte message digest input (with `R = base + c`
/// in bytes `0..20`) hashes to a digest whose 80 base-4 digits sum to `160`.
pub(crate) fn xmss_grind_randomizer(
    template: &[u8; 124],
    base_hi: u32,
    base_lo: u128,
    max_trials: u64,
) -> Option<(u64, Hash)> {
    #[cfg(target_arch = "x86_64")]
    if let Some(res) = super::x86_simd::xmss_grind_randomizer(template, base_hi, base_lo, max_trials) {
        return res;
    }
    xmss_grind_fallback(template, base_hi, base_lo, max_trials)
}

pub(super) fn xmss_grind_fallback(
    template: &[u8; 124],
    base_hi: u32,
    base_lo: u128,
    max_trials: u64,
) -> Option<(u64, Hash)> {
    let mut result = None;
    Keccak::new().with_backend(ParOp::XmssGrind {
        template,
        base_hi,
        base_lo,
        max_trials,
        result: &mut result,
    });
    result
}

#[inline]
fn digit_sum_is_160(w0: u64, w1: u64, w2: u64) -> bool {
    const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;
    let w2_lo = w2 as u32;
    let sum = w0.count_ones()
        + (w0 & ODD_BITS).count_ones()
        + w1.count_ones()
        + (w1 & ODD_BITS).count_ones()
        + w2_lo.count_ones()
        + (w2_lo & (ODD_BITS as u32)).count_ones();
    sum == 160
}

fn xmss_grind_with<B: Backend>(
    template: &[u8; 124],
    base_hi: u32,
    base_lo: u128,
    max_trials: u64,
) -> Option<(u64, Hash)> {
    let par_f1600 = B::get_par_f1600();
    let mut states = ParState1600::<B>::default();
    let width = states.len();

    // Pre-unpack constant template lanes 2..16 (bytes 20..124 + Keccak padding at byte 124).
    let lane2_hi = u64::from(u32::from_le_bytes(template[20..24].try_into().unwrap())) << 32;
    let mut const_lanes = [0u64; 13];
    for k in 0..12 {
        let off = 24 + k * 8;
        const_lanes[k] = u64::from_le_bytes(template[off..off + 8].try_into().unwrap());
    }
    // Bytes 120..124 followed by KECCAK_PAD at byte 124.
    const_lanes[12] =
        u64::from(u32::from_le_bytes(template[120..124].try_into().unwrap())) | (u64::from(KECCAK_PAD) << 32);

    let mut c = 0u64;
    while c < max_trials {
        let batch = (max_trials - c).min(width as u64) as usize;
        for lane in 0..batch {
            let (lo, carry) = base_lo.overflowing_add(u128::from(c + lane as u64));
            let hi = base_hi.wrapping_add(u32::from(carry));
            let hi_be = hi.to_be_bytes();
            let lo_be = lo.to_be_bytes();
            let r0 = u64::from_le_bytes([
                hi_be[0], hi_be[1], hi_be[2], hi_be[3], lo_be[0], lo_be[1], lo_be[2], lo_be[3],
            ]);
            let r1 = u64::from_le_bytes(lo_be[4..12].try_into().unwrap());
            let r2 = u64::from(u32::from_le_bytes(lo_be[12..16].try_into().unwrap()));

            let st = &mut states[lane];
            *st = [0u64; 25];
            st[0] = r0;
            st[1] = r1;
            st[2] = r2 | lane2_hi;
            st[3..16].copy_from_slice(&const_lanes);
            st[16] = PAD_LAST_LANE;
        }
        par_f1600(&mut states);
        for lane in 0..batch {
            let st = &states[lane];
            if digit_sum_is_160(st[0], st[1], st[2]) {
                let mut digest = [0u8; OUT_LEN];
                read_bytes(st, &mut digest);
                return Some((c + lane as u64, digest));
            }
        }
        c += batch as u64;
    }
    None
}

// ---------------------------------------------------------------------------
// Fused L1 leanVRF kernels
// ---------------------------------------------------------------------------

/// Computes `num_batches` consecutive full 1,024-slot VRF secret batches starting at `first_batch`,
/// fusing SHAKE256 secret streaming -> leaf hashing -> streaming Merkle tree fold up to
/// `target_level` (`<= 10`) in L1 cache. Writes `num_batches * (1 << (10 - target_level))` values.
pub(crate) fn vrf_batch_subtrees(
    seed: &[u8; 32],
    first_batch: u64,
    num_batches: usize,
    target_level: usize,
    out: &mut [[u8; 40]],
) {
    assert!(target_level <= 10);
    let nodes_per_batch = 1usize << (10 - target_level);
    assert_eq!(out.len(), num_batches * nodes_per_batch);
    if num_batches == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::x86_simd::vrf_batch_subtrees(seed, first_batch, num_batches, target_level, out) {
        return;
    }
    vrf_batch_subtrees_fallback(seed, first_batch, num_batches, target_level, out);
}

pub(super) fn vrf_batch_subtrees_fallback(
    seed: &[u8; 32],
    first_batch: u64,
    num_batches: usize,
    target_level: usize,
    out: &mut [[u8; 40]],
) {
    Keccak::new().with_backend(ParOp::VrfBatchSubtrees {
        seed,
        first_batch,
        num_batches,
        target_level,
        out,
    });
}

fn vrf_batch_subtrees_with<B: Backend>(
    seed: &[u8; 32],
    first_batch: u64,
    num_batches: usize,
    target_level: usize,
    out: &mut [[u8; 40]],
) {
    const VRF_SECRET_L0: u64 = u64::from_le_bytes(*b"VRF_SECR");
    const VRF_SECRET_L1_LO: u64 = u64::from_le_bytes([b'E', b'T', 0, 0, 0, 0, 0, 0]);
    const VRF_LEAF_L0: u64 = u64::from_le_bytes(*b"VRF_LEAF");

    let par_f1600 = B::get_par_f1600();
    let mut shake = ParState1600::<B>::default();
    let mut work = ParState1600::<B>::default();
    let width = shake.len();
    let nodes_per_batch = 1usize << (10 - target_level);

    let [s0, s1, s2, s3] = unpack_seed(seed);
    let sec_l1 = VRF_SECRET_L1_LO | (s0 << 16);
    let sec_l2 = (s0 >> 48) | (s1 << 16);
    let sec_l3 = (s1 >> 48) | (s2 << 16);
    let sec_l4 = (s2 >> 48) | (s3 << 16);
    let sec_l5_lo = s3 >> 48;

    let mut stack = vec![[[0u64; 5]; 10]; width];
    let mut cur = vec![[0u64; 5]; width];

    let mut base = 0;
    while base < num_batches {
        let batch = (num_batches - base).min(width);
        shake.fill([0u64; 25]);
        for lane in 0..batch {
            let b = first_batch + (base + lane) as u64;
            let st = &mut shake[lane];
            st[0] = VRF_SECRET_L0;
            st[1] = sec_l1;
            st[2] = sec_l2;
            st[3] = sec_l3;
            st[4] = sec_l4;
            st[5] = sec_l5_lo | (b << 16);
            st[6] = (b >> 48) | (u64::from(SHAKE_PAD) << 16);
            st[16] = PAD_LAST_LANE;
        }
        par_f1600(&mut shake);
        let mut s_w = 0usize;

        for k in 0..1024usize {
            // Pull 5 u64 words (40 bytes) of secret `k` per batch directly into `work` leaf state.
            work.fill([0u64; 25]);
            for m in 0..5 {
                if s_w == RATE_LANES {
                    par_f1600(&mut shake);
                    s_w = 0;
                }
                for lane in 0..batch {
                    work[lane][1 + m] = shake[lane][s_w];
                }
                s_w += 1;
            }
            for lane in 0..batch {
                let b = first_batch + (base + lane) as u64;
                let st = &mut work[lane];
                st[0] = VRF_LEAF_L0;
                st[6] = (b << 10) | (k as u64);
                st[7] = u64::from(SHAKE_PAD);
                st[16] = PAD_LAST_LANE;
            }
            par_f1600(&mut work);
            for lane in 0..batch {
                cur[lane].copy_from_slice(&work[lane][0..5]);
            }

            // Streaming Merkle stack fold up to `target_level`.
            let mut h = 0usize;
            let mut idx = k;
            while h < target_level && (idx & 1) == 1 {
                work.fill([0u64; 25]);
                for lane in 0..batch {
                    let st = &mut work[lane];
                    st[0..5].copy_from_slice(&stack[lane][h]);
                    st[5..10].copy_from_slice(&cur[lane]);
                    st[10] = u64::from(SHAKE_PAD);
                    st[16] = PAD_LAST_LANE;
                }
                par_f1600(&mut work);
                for lane in 0..batch {
                    cur[lane].copy_from_slice(&work[lane][0..5]);
                }
                idx >>= 1;
                h += 1;
            }
            if h == target_level {
                let node_off = k >> target_level;
                for lane in 0..batch {
                    let dst_idx = (base + lane) * nodes_per_batch + node_off;
                    write_value40(&cur[lane], &mut out[dst_idx]);
                }
            } else {
                for lane in 0..batch {
                    stack[lane][h] = cur[lane];
                }
            }
        }

        base += batch;
    }

    wipe(&mut shake);
    wipe(&mut work);
    for s in &mut stack {
        for v in s {
            wipe(v);
        }
    }
    for v in &mut cur {
        wipe(v);
    }
}

/// Batched VRF leaf hashing: `out[k] = SHAKE256_40("VRF_LEAF" | secrets[k] | LE64(first_slot + k))`.
pub(crate) fn vrf_hash_leaves(first_slot: u64, secrets: &[[u8; 40]], out: &mut [[u8; 40]]) {
    assert_eq!(secrets.len(), out.len());
    if out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::x86_simd::vrf_hash_leaves(first_slot, secrets, out) {
        return;
    }
    vrf_hash_leaves_fallback(first_slot, secrets, out);
}

pub(super) fn vrf_hash_leaves_fallback(first_slot: u64, secrets: &[[u8; 40]], out: &mut [[u8; 40]]) {
    Keccak::new().with_backend(ParOp::VrfLeaves {
        first_slot,
        secrets,
        out,
    });
}

fn vrf_hash_leaves_with<B: Backend>(first_slot: u64, secrets: &[[u8; 40]], out: &mut [[u8; 40]]) {
    const VRF_LEAF_L0: u64 = u64::from_le_bytes(*b"VRF_LEAF");
    let par_f1600 = B::get_par_f1600();
    let mut states = ParState1600::<B>::default();
    let width = states.len();

    let mut base = 0;
    while base < out.len() {
        let batch = (out.len() - base).min(width);
        states.fill([0u64; 25]);
        for lane in 0..batch {
            let idx = base + lane;
            let sec = read_value40(&secrets[idx]);
            let st = &mut states[lane];
            st[0] = VRF_LEAF_L0;
            st[1..6].copy_from_slice(&sec);
            st[6] = first_slot + idx as u64;
            st[7] = u64::from(SHAKE_PAD);
            st[16] = PAD_LAST_LANE;
        }
        par_f1600(&mut states);
        for lane in 0..batch {
            let words: [u64; 5] = states[lane][0..5].try_into().unwrap();
            write_value40(&words, &mut out[base + lane]);
        }
        base += batch;
    }

    wipe(&mut states);
}

/// Squeezes the first `out.len()` 40-byte secrets of VRF secret batch `batch_idx`.
pub(crate) fn vrf_secret_batch_single(seed: &[u8; 32], batch_idx: u64, out: &mut [[u8; 40]]) {
    if out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::x86_simd::vrf_secret_batch_single(seed, batch_idx, out) {
        return;
    }
    shake256(&[b"VRF_SECRET", seed, &batch_idx.to_le_bytes()], out.as_flattened_mut());
}

/// Batched VRF internal Merkle node hashing: `out[k] = SHAKE256_40(children[2k] | children[2k+1])`.
pub(crate) fn vrf_hash_nodes(children: &[[u8; 40]], out: &mut [[u8; 40]]) {
    assert_eq!(children.len(), out.len() * 2);
    if out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::x86_simd::vrf_hash_nodes(children, out) {
        return;
    }
    vrf_hash_nodes_fallback(children, out);
}

pub(super) fn vrf_hash_nodes_fallback(children: &[[u8; 40]], out: &mut [[u8; 40]]) {
    Keccak::new().with_backend(ParOp::VrfNodes { children, out });
}

fn vrf_hash_nodes_with<B: Backend>(children: &[[u8; 40]], out: &mut [[u8; 40]]) {
    let par_f1600 = B::get_par_f1600();
    let mut states = ParState1600::<B>::default();
    let width = states.len();

    let mut base = 0;
    while base < out.len() {
        let batch = (out.len() - base).min(width);
        states.fill([0u64; 25]);
        for lane in 0..batch {
            let idx = base + lane;
            let left = read_value40(&children[2 * idx]);
            let right = read_value40(&children[2 * idx + 1]);
            let st = &mut states[lane];
            st[0..5].copy_from_slice(&left);
            st[5..10].copy_from_slice(&right);
            st[10] = u64::from(SHAKE_PAD);
            st[16] = PAD_LAST_LANE;
        }
        par_f1600(&mut states);
        for lane in 0..batch {
            let words: [u64; 5] = states[lane][0..5].try_into().unwrap();
            write_value40(&words, &mut out[base + lane]);
        }
        base += batch;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_hash_matches_one_shot() {
        for len in [1, 32, 62, 135, 136, 137, 272, 300] {
            for count in [0, 1, 3, 4, 5, 9] {
                let data: Vec<u8> = (0..count * len).map(|i| (i * 37 + 13) as u8).collect();
                let mut got = vec![0u8; count * OUT_LEN];
                hash_many(&data, len, &mut got);
                for i in 0..count {
                    assert_eq!(
                        &got[i * OUT_LEN..(i + 1) * OUT_LEN],
                        &hash(&data[i * len..(i + 1) * len])[..],
                        "len={len} count={count} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn batched_shake_matches_one_shot() {
        for len in [1, 32, 74, 135] {
            for out_len in [20, 40, 136, 137, 1600] {
                for count in [0, 1, 3, 4, 5, 9] {
                    let data: Vec<u8> = (0..count * len).map(|i| (i * 19 + 5) as u8).collect();
                    let mut got = vec![0u8; count * out_len];
                    shake256_many(&data, len, &mut got, out_len);
                    for i in 0..count {
                        let mut want = vec![0u8; out_len];
                        shake256(&[&data[i * len..(i + 1) * len]], &mut want);
                        assert_eq!(
                            &got[i * out_len..(i + 1) * out_len],
                            &want[..],
                            "len={len} out_len={out_len} count={count} i={i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn wipe_zeroes() {
        let mut buf = [0xA5u8; 32];
        wipe(&mut buf);
        assert_eq!(buf, [0u8; 32]);
    }
}
