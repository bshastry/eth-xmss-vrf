//! Register-resident Structure-of-Arrays (SoA) x86-64 SIMD Keccak-f\[1600\] kernels for
//! leanXMSS and leanVRF with runtime CPU feature dispatch:
//!
//! - **AVX-512F (8-way `__m512i`)**: Keeps all 25 Keccak lanes resident in `zmm0..zmm31` with
//!   single-instruction `vpternlogq` (`theta` 3-way XOR and `chi`) and `vprolq` (`rho` rotations),
//!   processing 8 independent sponges with zero AoS<->SoA transpose between consecutive steps.
//! - **AVX2 (4-way `__m256i`)**: Keeps 4 independent sponges natively transposed across SHAKE256
//!   squeezes, WOTS chain steps, `wots_pk` absorption, Merkle folding, and randomizer grinding.
//!
//! All `unsafe` code in the crate is strictly isolated to this module (only compiled under
//! `feature = "std"` on `x86_64`). Verification (`no_std`), scalar Keccak, and all non-x86-64
//! targets remain 100% safe Rust.

use core::arch::x86_64::*;

use super::{Hash, OUT_LEN};

const RATE_LANES: usize = 17;
const KECCAK_PAD: u64 = 0x01;
const SHAKE_PAD: u64 = 0x1F;
const PAD_LAST_LANE: u64 = 0x80u64 << 56;

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

#[inline(never)]
fn wipe_slice<T: Copy>(slice: &mut [T], zero: T) {
    for slot in slice.iter_mut() {
        // SAFETY: `slot` is a valid, aligned, writable reference within `slice`.
        unsafe { core::ptr::write_volatile(slot, zero) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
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
fn read_digest20(src: &[u8; 20]) -> (u64, u64, u64) {
    let d0 = u64::from_le_bytes(src[0..8].try_into().unwrap());
    let d1 = u64::from_le_bytes(src[8..16].try_into().unwrap());
    let d2 = u64::from(u32::from_le_bytes(src[16..20].try_into().unwrap()));
    (d0, d1, d2)
}

#[inline]
fn write_digest20_words(d0: u64, d1: u64, d2: u64, dst: &mut [u8; 20]) {
    dst[0..8].copy_from_slice(&d0.to_le_bytes());
    dst[8..16].copy_from_slice(&d1.to_le_bytes());
    dst[16..20].copy_from_slice(&(d2 as u32).to_le_bytes());
}

#[inline]
fn read_value40(src: &[u8; 40]) -> [u64; 5] {
    core::array::from_fn(|m| u64::from_le_bytes(src[m * 8..(m + 1) * 8].try_into().unwrap()))
}

#[inline]
fn write_value40_words(words: [u64; 5], dst: &mut [u8; 40]) {
    for m in 0..5 {
        dst[m * 8..(m + 1) * 8].copy_from_slice(&words[m].to_le_bytes());
    }
}

/// Generates a full suite of register-resident SoA Keccak-f\[1600\] kernels for a given SIMD width
/// (`WIDTH` = 8 for AVX-512F, 4 for AVX2) using module-local vector primitives.
macro_rules! define_soa_kernels {
    ($mod_name:ident, $feature:literal, $vec:ty, $width:expr) => {
        mod $mod_name {
            use super::*;

            const WIDTH: usize = $width;

            #[inline(always)]
            fn digit_sum_is_160_fast(w0: u64, w1: u64, w2: u64) -> bool {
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

            #[target_feature(enable = $feature)]
            #[inline]
            pub(super) unsafe fn keccak_f1600(a: &mut [$vec; 25]) {
                for &rc in &RC {
                    // Theta parity columns `C[0..5]`.
                    let c0 = vxor5(a[0], a[5], a[10], a[15], a[20]);
                    let c1 = vxor5(a[1], a[6], a[11], a[16], a[21]);
                    let c2 = vxor5(a[2], a[7], a[12], a[17], a[22]);
                    let c3 = vxor5(a[3], a[8], a[13], a[18], a[23]);
                    let c4 = vxor5(a[4], a[9], a[14], a[19], a[24]);

                    // Theta `D[x] = C[x-1] ^ ROL1(C[x+1])`, applied column-by-column to minimize
                    // live registers.
                    let d0 = vxor(c4, vrol::<1, 63>(c1));
                    a[0] = vxor(a[0], d0);
                    a[5] = vxor(a[5], d0);
                    a[10] = vxor(a[10], d0);
                    a[15] = vxor(a[15], d0);
                    a[20] = vxor(a[20], d0);

                    let d1 = vxor(c0, vrol::<1, 63>(c2));
                    a[1] = vxor(a[1], d1);
                    a[6] = vxor(a[6], d1);
                    a[11] = vxor(a[11], d1);
                    a[16] = vxor(a[16], d1);
                    a[21] = vxor(a[21], d1);

                    let d2 = vxor(c1, vrol::<1, 63>(c3));
                    a[2] = vxor(a[2], d2);
                    a[7] = vxor(a[7], d2);
                    a[12] = vxor(a[12], d2);
                    a[17] = vxor(a[17], d2);
                    a[22] = vxor(a[22], d2);

                    let d3 = vxor(c2, vrol::<1, 63>(c4));
                    a[3] = vxor(a[3], d3);
                    a[8] = vxor(a[8], d3);
                    a[13] = vxor(a[13], d3);
                    a[18] = vxor(a[18], d3);
                    a[23] = vxor(a[23], d3);

                    let d4 = vxor(c3, vrol::<1, 63>(c0));
                    a[4] = vxor(a[4], d4);
                    a[9] = vxor(a[9], d4);
                    a[14] = vxor(a[14], d4);
                    a[19] = vxor(a[19], d4);
                    a[24] = vxor(a[24], d4);

                    // Rho + Pi in-place along the 24-cycle (compile-time immediate rotations).
                    let mut last = a[1];
                    macro_rules! rho_pi {
                        ($j:expr, $l:expr, $r:expr) => {{
                            let tmp = a[$j];
                            a[$j] = vrol::<$l, $r>(last);
                            last = tmp;
                        }};
                    }
                    rho_pi!(10, 1, 63);
                    rho_pi!(7, 3, 61);
                    rho_pi!(11, 6, 58);
                    rho_pi!(17, 10, 54);
                    rho_pi!(18, 15, 49);
                    rho_pi!(3, 21, 43);
                    rho_pi!(5, 28, 36);
                    rho_pi!(16, 36, 28);
                    rho_pi!(8, 45, 19);
                    rho_pi!(21, 55, 9);
                    rho_pi!(24, 2, 62);
                    rho_pi!(4, 14, 50);
                    rho_pi!(15, 27, 37);
                    rho_pi!(23, 41, 23);
                    rho_pi!(19, 56, 8);
                    rho_pi!(13, 8, 56);
                    rho_pi!(12, 25, 39);
                    rho_pi!(2, 43, 21);
                    rho_pi!(20, 62, 2);
                    rho_pi!(14, 18, 46);
                    rho_pi!(22, 39, 25);
                    rho_pi!(9, 61, 3);
                    rho_pi!(6, 20, 44);
                    a[1] = vrol::<44, 20>(last);

                    // Chi row-by-row (uses only 5 temporary registers per row).
                    macro_rules! chi_row {
                        ($y:expr) => {{
                            let b0 = a[$y];
                            let b1 = a[$y + 1];
                            let b2 = a[$y + 2];
                            let b3 = a[$y + 3];
                            let b4 = a[$y + 4];
                            a[$y] = vchi(b0, b1, b2);
                            a[$y + 1] = vchi(b1, b2, b3);
                            a[$y + 2] = vchi(b2, b3, b4);
                            a[$y + 3] = vchi(b3, b4, b0);
                            a[$y + 4] = vchi(b4, b0, b1);
                        }};
                    }
                    chi_row!(0);
                    chi_row!(5);
                    chi_row!(10);
                    chi_row!(15);
                    chi_row!(20);

                    // Iota.
                    a[0] = vxor(a[0], vset1(rc));
                }
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn wots_leaves_fused(pp: &[u8; 20], seed: &[u8; 32], first: u32, out: &mut [[u8; 20]]) {
                const V: usize = 80;
                const ADRS_WOTS_PK: u64 = 1u64 << 40;
                const ADRS_WOTS_PRF: u64 = 5u64 << 40;

                let zero = vzero();
                let (p0_s, p1_s, p2_s) = unpack_pp(pp);
                let p0 = vset1(p0_s);
                let p1 = vset1(p1_s);
                let p2 = vset1(p2_s);
                let mask32 = vset1(0xffff_ffff);
                let keccak_pad_48 = vset1(KECCAK_PAD << 48);
                let keccak_pad_16 = vset1(KECCAK_PAD << 16);
                let pad_last = vset1(PAD_LAST_LANE);

                let [s0, s1, s2, s3] = unpack_seed(seed);
                let prf_l5 = vset1(s0 << 16);
                let prf_l6 = vset1((s0 >> 48) | (s1 << 16));
                let prf_l7 = vset1((s1 >> 48) | (s2 << 16));
                let prf_l8 = vset1((s2 >> 48) | (s3 << 16));
                let prf_l9 = vset1((s3 >> 48) | (SHAKE_PAD << 16));
                let adrs_prf = vset1(ADRS_WOTS_PRF);
                let adrs_pk = vset1(ADRS_WOTS_PK);

                // 1. Pre-load constants once before the batch loop.
                let mut shake = [zero; 25];
                let mut chain = [zero; 25];
                let mut pk = [zero; 25];

                let mut base = 0;
                while base < out.len() {
                    let batch = (out.len() - base).min(WIDTH);
                    let mut l3_arr = [0u64; WIDTH];
                    let mut l4_arr = [0u64; WIDTH];
                    for lane in 0..batch {
                        let e = first + (base + lane) as u32;
                        let e_be = e.to_be_bytes();
                        l3_arr[lane] = (u64::from(e_be[0]) << 48) | (u64::from(e_be[1]) << 56);
                        l4_arr[lane] = u64::from(e_be[2]) | (u64::from(e_be[3]) << 8);
                    }
                    let lane3_chain = vload(&l3_arr);
                    let lane4_base = vload(&l4_arr);

                    // 1. Initialize SHAKE256("P | ADRS_WOTS_PRF(e) | seed") in SoA registers.
                    shake[0] = p0;
                    shake[1] = p1;
                    shake[2] = p2;
                    shake[3] = vor(adrs_prf, lane3_chain);
                    shake[4] = lane4_base;
                    shake[5] = prf_l5;
                    shake[6] = prf_l6;
                    shake[7] = prf_l7;
                    shake[8] = prf_l8;
                    shake[9] = prf_l9;
                    for lane in 10..16 {
                        shake[lane] = zero;
                    }
                    shake[16] = pad_last;
                    for lane in 17..25 {
                        shake[lane] = zero;
                    }
                    // SAFETY: CPU feature guaranteed by caller (`#[target_feature]`).
                    unsafe { keccak_f1600(&mut shake) };

                    // 2. Initialize Keccak256("P | ADRS_WOTS_PK(e) | chain_ends[0..80]").
                    pk[0] = p0;
                    pk[1] = p1;
                    pk[2] = p2;
                    pk[3] = vor(adrs_pk, lane3_chain);
                    pk[4] = lane4_base;
                    for lane in 5..25 {
                        pk[lane] = zero;
                    }

                    let mut s_w = 0usize;
                    let mut p_w = 5usize;

                    for i in 0..V {
                        // Pull 20-byte chain start (d0, d1, d2) directly in SoA registers.
                        let (mut d0, mut d1, mut d2);
                        if i & 1 == 0 {
                            d0 = shake[s_w];
                            s_w += 1;
                            if s_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut shake) };
                                s_w = 0;
                            }
                            d1 = shake[s_w];
                            s_w += 1;
                            if s_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut shake) };
                                s_w = 0;
                            }
                            d2 = vand(shake[s_w], mask32);
                        } else {
                            let prev_hi = vsrli::<32>(shake[s_w]);
                            s_w += 1;
                            if s_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut shake) };
                                s_w = 0;
                            }
                            let w1 = shake[s_w];
                            s_w += 1;
                            if s_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut shake) };
                                s_w = 0;
                            }
                            let w2 = shake[s_w];
                            s_w += 1;
                            d0 = vor(prev_hi, vslli::<32>(w1));
                            d1 = vor(vsrli::<32>(w1), vslli::<32>(w2));
                            d2 = vsrli::<32>(w2);
                            if s_w == RATE_LANES && i + 1 < V {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut shake) };
                                s_w = 0;
                            }
                        }

                        // Run all 3 WOTS chain steps completely register-resident in SoA!
                        let l4 = vor(lane4_base, vset1((i as u64) << 40));
                        for step in 0u64..3 {
                            let step_v = vset1(step << 8);
                            chain[0] = p0;
                            chain[1] = p1;
                            chain[2] = p2;
                            chain[3] = lane3_chain;
                            chain[4] = l4;
                            chain[5] = vor(step_v, vslli::<16>(d0));
                            chain[6] = vor(vsrli::<48>(d0), vslli::<16>(d1));
                            chain[7] = vor(vor(vsrli::<48>(d1), vslli::<16>(d2)), keccak_pad_48);
                            chain[8] = zero;
                            chain[9] = zero;
                            chain[10] = zero;
                            chain[11] = zero;
                            chain[12] = zero;
                            chain[13] = zero;
                            chain[14] = zero;
                            chain[15] = zero;
                            chain[16] = pad_last;
                            chain[17] = zero;
                            chain[18] = zero;
                            chain[19] = zero;
                            chain[20] = zero;
                            chain[21] = zero;
                            chain[22] = zero;
                            chain[23] = zero;
                            chain[24] = zero;
                            // SAFETY: CPU feature guaranteed by caller.
                            unsafe { keccak_f1600(&mut chain) };
                            d0 = chain[0];
                            d1 = chain[1];
                            d2 = vand(chain[2], mask32);
                        }

                        // Stream 20-byte chain end directly into `pk` SoA sponge.
                        if i & 1 == 0 {
                            pk[p_w] = vxor(pk[p_w], vslli::<16>(d0));
                            p_w += 1;
                            if p_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut pk) };
                                p_w = 0;
                            }
                            pk[p_w] = vxor(pk[p_w], vor(vsrli::<48>(d0), vslli::<16>(d1)));
                            p_w += 1;
                            if p_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut pk) };
                                p_w = 0;
                            }
                            pk[p_w] = vxor(pk[p_w], vor(vsrli::<48>(d1), vslli::<16>(d2)));
                        } else {
                            pk[p_w] = vxor(pk[p_w], vslli::<48>(d0));
                            p_w += 1;
                            if p_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut pk) };
                                p_w = 0;
                            }
                            pk[p_w] = vxor(pk[p_w], vor(vsrli::<16>(d0), vslli::<48>(d1)));
                            p_w += 1;
                            if p_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut pk) };
                                p_w = 0;
                            }
                            pk[p_w] = vxor(pk[p_w], vor(vsrli::<16>(d1), vslli::<48>(d2)));
                            p_w += 1;
                            if p_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut pk) };
                                p_w = 0;
                            }
                            pk[p_w] = vxor(pk[p_w], vsrli::<16>(d2));
                        }
                    }

                    debug_assert_eq!(p_w, 1);
                    pk[1] = vxor(pk[1], keccak_pad_16);
                    pk[16] = vxor(pk[16], pad_last);
                    // SAFETY: CPU feature guaranteed by caller.
                    unsafe { keccak_f1600(&mut pk) };

                    let o0 = vstore(pk[0]);
                    let o1 = vstore(pk[1]);
                    let o2 = vstore(pk[2]);
                    for lane in 0..batch {
                        write_digest20_words(o0[lane], o1[lane], o2[lane], &mut out[base + lane]);
                    }
                    base += batch;
                }

                wipe_slice(&mut shake, zero);
                wipe_slice(&mut chain, zero);
                wipe_slice(&mut pk, zero);
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn wots_open_batched(
                pp: &[u8; 20],
                leaf_index: u32,
                digits: &[u8; 80],
                values: &mut [[u8; 20]; 80],
            ) {
                let zero = vzero();
                let (p0_s, p1_s, p2_s) = unpack_pp(pp);
                let p0 = vset1(p0_s);
                let p1 = vset1(p1_s);
                let p2 = vset1(p2_s);
                let e_be = leaf_index.to_be_bytes();
                let lane3 = vset1((u64::from(e_be[0]) << 48) | (u64::from(e_be[1]) << 56));
                let lane4_base = u64::from(e_be[2]) | (u64::from(e_be[3]) << 8);
                let keccak_pad_48 = vset1(KECCAK_PAD << 48);
                let pad_last = vset1(PAD_LAST_LANE);

                let mut state = [zero; 25];

                for step in 0u8..3 {
                    let step_v = vset1(u64::from(step) << 8);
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
                        let batch = (count - pos).min(WIDTH);
                        let mut l4_arr = [0u64; WIDTH];
                        let mut d0_arr = [0u64; WIDTH];
                        let mut d1_arr = [0u64; WIDTH];
                        let mut d2_arr = [0u64; WIDTH];
                        for lane in 0..batch {
                            let idx = active[pos + lane];
                            let (d0, d1, d2) = read_digest20(&values[idx]);
                            l4_arr[lane] = lane4_base | ((idx as u64) << 40);
                            d0_arr[lane] = d0;
                            d1_arr[lane] = d1;
                            d2_arr[lane] = d2;
                        }
                        let d0 = vload(&d0_arr);
                        let d1 = vload(&d1_arr);
                        let d2 = vload(&d2_arr);

                        state = [zero; 25];
                        state[0] = p0;
                        state[1] = p1;
                        state[2] = p2;
                        state[3] = lane3;
                        state[4] = vload(&l4_arr);
                        state[5] = vor(step_v, vslli::<16>(d0));
                        state[6] = vor(vsrli::<48>(d0), vslli::<16>(d1));
                        state[7] = vor(vor(vsrli::<48>(d1), vslli::<16>(d2)), keccak_pad_48);
                        state[16] = pad_last;
                        // SAFETY: CPU feature guaranteed by caller.
                        unsafe { keccak_f1600(&mut state) };

                        let o0 = vstore(state[0]);
                        let o1 = vstore(state[1]);
                        let o2 = vstore(state[2]);
                        for lane in 0..batch {
                            write_digest20_words(o0[lane], o1[lane], o2[lane], &mut values[active[pos + lane]]);
                        }
                        pos += batch;
                    }
                }

                wipe_slice(&mut state, zero);
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn xmss_merkle_nodes(
                pp: &[u8; 20],
                level: u32,
                first_j: u32,
                children: &[[u8; 20]],
                out: &mut [[u8; 20]],
            ) {
                const ADRS_TREE: u64 = 2u64 << 40;
                let zero = vzero();
                let (p0_s, p1_s, p2_s) = unpack_pp(pp);
                let p0 = vset1(p0_s);
                let p1 = vset1(p1_s);
                let p2 = vset1(p2_s);
                let adrs_tree = vset1(ADRS_TREE);
                let level_be = level.to_be_bytes();
                let lane4_level = (u64::from(level_be[0]) << 16)
                    | (u64::from(level_be[1]) << 24)
                    | (u64::from(level_be[2]) << 32)
                    | (u64::from(level_be[3]) << 40);
                let keccak_pad_16 = vset1(KECCAK_PAD << 16);
                let pad_last = vset1(PAD_LAST_LANE);

                let mut base = 0;
                while base < out.len() {
                    let batch = (out.len() - base).min(WIDTH);
                    let mut l4 = [0u64; WIDTH];
                    let mut l5 = [0u64; WIDTH];
                    let mut l6 = [0u64; WIDTH];
                    let mut l7 = [0u64; WIDTH];
                    let mut l8 = [0u64; WIDTH];
                    let mut l9 = [0u64; WIDTH];
                    let mut l10 = [0u64; WIDTH];

                    for lane in 0..batch {
                        let idx = base + lane;
                        let j_be = (first_j + idx as u32).to_be_bytes();
                        let (a0, a1, a2) = read_digest20(&children[2 * idx]);
                        let (b0, b1, b2) = read_digest20(&children[2 * idx + 1]);
                        l4[lane] = lane4_level | (u64::from(j_be[0]) << 48) | (u64::from(j_be[1]) << 56);
                        l5[lane] = u64::from(j_be[2]) | (u64::from(j_be[3]) << 8) | (a0 << 16);
                        l6[lane] = (a0 >> 48) | (a1 << 16);
                        l7[lane] = (a1 >> 48) | (a2 << 16) | (b0 << 48);
                        l8[lane] = (b0 >> 16) | (b1 << 48);
                        l9[lane] = (b1 >> 16) | (b2 << 48);
                        l10[lane] = b2 >> 16;
                    }

                    let mut state = [zero; 25];
                    state[0] = p0;
                    state[1] = p1;
                    state[2] = p2;
                    state[3] = adrs_tree;
                    state[4] = vload(&l4);
                    state[5] = vload(&l5);
                    state[6] = vload(&l6);
                    state[7] = vload(&l7);
                    state[8] = vload(&l8);
                    state[9] = vload(&l9);
                    state[10] = vor(vload(&l10), keccak_pad_16);
                    state[16] = pad_last;
                    // SAFETY: CPU feature guaranteed by caller.
                    unsafe { keccak_f1600(&mut state) };

                    let o0 = vstore(state[0]);
                    let o1 = vstore(state[1]);
                    let o2 = vstore(state[2]);
                    for lane in 0..batch {
                        write_digest20_words(o0[lane], o1[lane], o2[lane], &mut out[base + lane]);
                    }
                    base += batch;
                }
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn xmss_grind_randomizer(
                template: &[u8; 124],
                base_hi: u32,
                base_lo: u128,
                max_trials: u64,
            ) -> Option<(u64, Hash)> {
                let zero = vzero();
                let lane2_hi = u64::from(u32::from_le_bytes(template[20..24].try_into().unwrap())) << 32;
                let mut const_v = [zero; 13];
                for k in 0..12 {
                    let off = 24 + k * 8;
                    const_v[k] = vset1(u64::from_le_bytes(template[off..off + 8].try_into().unwrap()));
                }
                const_v[12] =
                    vset1(u64::from(u32::from_le_bytes(template[120..124].try_into().unwrap())) | (KECCAK_PAD << 32));
                let pad_last = vset1(PAD_LAST_LANE);

                let mut state = [zero; 25];
                let mut c = 0u64;
                while c < max_trials {
                    let batch = (max_trials - c).min(WIDTH as u64) as usize;
                    let mut r0 = [0u64; WIDTH];
                    let mut r1 = [0u64; WIDTH];
                    let mut r2 = [0u64; WIDTH];
                    for lane in 0..batch {
                        let (lo, carry) = base_lo.overflowing_add(u128::from(c + lane as u64));
                        let hi = base_hi.wrapping_add(u32::from(carry));
                        let hi_be = hi.to_be_bytes();
                        let lo_be = lo.to_be_bytes();
                        r0[lane] = u64::from_le_bytes([
                            hi_be[0], hi_be[1], hi_be[2], hi_be[3], lo_be[0], lo_be[1], lo_be[2], lo_be[3],
                        ]);
                        r1[lane] = u64::from_le_bytes(lo_be[4..12].try_into().unwrap());
                        r2[lane] = u64::from(u32::from_le_bytes(lo_be[12..16].try_into().unwrap())) | lane2_hi;
                    }

                    state[0] = vload(&r0);
                    state[1] = vload(&r1);
                    state[2] = vload(&r2);
                    state[3..16].copy_from_slice(&const_v);
                    state[16] = pad_last;
                    state[17] = zero;
                    state[18] = zero;
                    state[19] = zero;
                    state[20] = zero;
                    state[21] = zero;
                    state[22] = zero;
                    state[23] = zero;
                    state[24] = zero;
                    // SAFETY: CPU feature guaranteed by caller.
                    unsafe { keccak_f1600(&mut state) };

                    let o0 = vstore(state[0]);
                    let o1 = vstore(state[1]);
                    let o2 = vstore(state[2]);
                    for lane in 0..batch {
                        if digit_sum_is_160_fast(o0[lane], o1[lane], o2[lane]) {
                            let o3 = vstore(state[3]);
                            let mut digest = [0u8; OUT_LEN];
                            digest[0..8].copy_from_slice(&o0[lane].to_le_bytes());
                            digest[8..16].copy_from_slice(&o1[lane].to_le_bytes());
                            digest[16..24].copy_from_slice(&o2[lane].to_le_bytes());
                            digest[24..32].copy_from_slice(&o3[lane].to_le_bytes());
                            return Some((c + lane as u64, digest));
                        }
                    }
                    c += batch as u64;
                }
                None
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn vrf_batch_subtrees(
                seed: &[u8; 32],
                first_batch: u64,
                num_batches: usize,
                target_level: usize,
                out: &mut [[u8; 40]],
            ) {
                const VRF_SECRET_L0: u64 = u64::from_le_bytes(*b"VRF_SECR");
                const VRF_SECRET_L1_LO: u64 = u64::from_le_bytes([b'E', b'T', 0, 0, 0, 0, 0, 0]);
                const VRF_LEAF_L0: u64 = u64::from_le_bytes(*b"VRF_LEAF");

                let zero = vzero();
                let nodes_per_batch = 1usize << (10 - target_level);
                let [s0, s1, s2, s3] = unpack_seed(seed);
                let sec_l0 = vset1(VRF_SECRET_L0);
                let sec_l1 = vset1(VRF_SECRET_L1_LO | (s0 << 16));
                let sec_l2 = vset1((s0 >> 48) | (s1 << 16));
                let sec_l3 = vset1((s1 >> 48) | (s2 << 16));
                let sec_l4 = vset1((s2 >> 48) | (s3 << 16));
                let sec_l5_lo = s3 >> 48;
                let leaf_l0 = vset1(VRF_LEAF_L0);
                let shake_pad = vset1(SHAKE_PAD);
                let pad_last = vset1(PAD_LAST_LANE);

                let mut shake = [zero; 25];
                let mut work = [zero; 25];
                let mut stack = [[zero; 5]; 10];
                let mut cur = [zero; 5];

                let mut base = 0;
                while base < num_batches {
                    let batch = (num_batches - base).min(WIDTH);
                    let mut l5 = [0u64; WIDTH];
                    let mut l6 = [0u64; WIDTH];
                    let mut slot_base = [0u64; WIDTH];
                    for lane in 0..batch {
                        let b = first_batch + (base + lane) as u64;
                        l5[lane] = sec_l5_lo | (b << 16);
                        l6[lane] = (b >> 48) | (SHAKE_PAD << 16);
                        slot_base[lane] = b << 10;
                    }
                    let slot_base_v = vload(&slot_base);

                    shake = [zero; 25];
                    shake[0] = sec_l0;
                    shake[1] = sec_l1;
                    shake[2] = sec_l2;
                    shake[3] = sec_l3;
                    shake[4] = sec_l4;
                    shake[5] = vload(&l5);
                    shake[6] = vload(&l6);
                    shake[16] = pad_last;
                    // SAFETY: CPU feature guaranteed by caller.
                    unsafe { keccak_f1600(&mut shake) };
                    let mut s_w = 0usize;

                    for k in 0..1024usize {
                        work[0] = leaf_l0;
                        for m in 0..5 {
                            if s_w == RATE_LANES {
                                // SAFETY: CPU feature guaranteed by caller.
                                unsafe { keccak_f1600(&mut shake) };
                                s_w = 0;
                            }
                            work[1 + m] = shake[s_w];
                            s_w += 1;
                        }
                        work[6] = vor(slot_base_v, vset1(k as u64));
                        work[7] = shake_pad;
                        work[8] = zero;
                        work[9] = zero;
                        work[10] = zero;
                        work[11] = zero;
                        work[12] = zero;
                        work[13] = zero;
                        work[14] = zero;
                        work[15] = zero;
                        work[16] = pad_last;
                        work[17] = zero;
                        work[18] = zero;
                        work[19] = zero;
                        work[20] = zero;
                        work[21] = zero;
                        work[22] = zero;
                        work[23] = zero;
                        work[24] = zero;
                        // SAFETY: CPU feature guaranteed by caller.
                        unsafe { keccak_f1600(&mut work) };
                        cur[0] = work[0];
                        cur[1] = work[1];
                        cur[2] = work[2];
                        cur[3] = work[3];
                        cur[4] = work[4];

                        let mut h = 0usize;
                        let mut idx = k;
                        while h < target_level && (idx & 1) == 1 {
                            work[0] = stack[h][0];
                            work[1] = stack[h][1];
                            work[2] = stack[h][2];
                            work[3] = stack[h][3];
                            work[4] = stack[h][4];
                            work[5] = cur[0];
                            work[6] = cur[1];
                            work[7] = cur[2];
                            work[8] = cur[3];
                            work[9] = cur[4];
                            work[10] = shake_pad;
                            work[11] = zero;
                            work[12] = zero;
                            work[13] = zero;
                            work[14] = zero;
                            work[15] = zero;
                            work[16] = pad_last;
                            work[17] = zero;
                            work[18] = zero;
                            work[19] = zero;
                            work[20] = zero;
                            work[21] = zero;
                            work[22] = zero;
                            work[23] = zero;
                            work[24] = zero;
                            // SAFETY: CPU feature guaranteed by caller.
                            unsafe { keccak_f1600(&mut work) };
                            cur[0] = work[0];
                            cur[1] = work[1];
                            cur[2] = work[2];
                            cur[3] = work[3];
                            cur[4] = work[4];
                            idx >>= 1;
                            h += 1;
                        }
                        if h == target_level {
                            let node_off = k >> target_level;
                            let o0 = vstore(cur[0]);
                            let o1 = vstore(cur[1]);
                            let o2 = vstore(cur[2]);
                            let o3 = vstore(cur[3]);
                            let o4 = vstore(cur[4]);
                            for lane in 0..batch {
                                let dst_idx = (base + lane) * nodes_per_batch + node_off;
                                write_value40_words(
                                    [o0[lane], o1[lane], o2[lane], o3[lane], o4[lane]],
                                    &mut out[dst_idx],
                                );
                            }
                        } else {
                            stack[h] = cur;
                        }
                    }

                    base += batch;
                }

                wipe_slice(&mut shake, zero);
                wipe_slice(&mut work, zero);
                for s in &mut stack {
                    wipe_slice(s, zero);
                }
                wipe_slice(&mut cur, zero);
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn vrf_hash_leaves(first_slot: u64, secrets: &[[u8; 40]], out: &mut [[u8; 40]]) {
                const VRF_LEAF_L0: u64 = u64::from_le_bytes(*b"VRF_LEAF");
                let zero = vzero();
                let leaf_l0 = vset1(VRF_LEAF_L0);
                let shake_pad = vset1(SHAKE_PAD);
                let pad_last = vset1(PAD_LAST_LANE);

                let mut state = [zero; 25];
                let mut base = 0;
                while base < out.len() {
                    let batch = (out.len() - base).min(WIDTH);
                    let mut sec = [[0u64; WIDTH]; 5];
                    let mut slot = [0u64; WIDTH];
                    for lane in 0..batch {
                        let idx = base + lane;
                        let words = read_value40(&secrets[idx]);
                        for m in 0..5 {
                            sec[m][lane] = words[m];
                        }
                        slot[lane] = first_slot + idx as u64;
                    }
                    state = [zero; 25];
                    state[0] = leaf_l0;
                    for m in 0..5 {
                        state[1 + m] = vload(&sec[m]);
                    }
                    state[6] = vload(&slot);
                    state[7] = shake_pad;
                    state[16] = pad_last;
                    // SAFETY: CPU feature guaranteed by caller.
                    unsafe { keccak_f1600(&mut state) };

                    let o0 = vstore(state[0]);
                    let o1 = vstore(state[1]);
                    let o2 = vstore(state[2]);
                    let o3 = vstore(state[3]);
                    let o4 = vstore(state[4]);
                    for lane in 0..batch {
                        write_value40_words(
                            [o0[lane], o1[lane], o2[lane], o3[lane], o4[lane]],
                            &mut out[base + lane],
                        );
                    }
                    base += batch;
                }

                wipe_slice(&mut state, zero);
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn vrf_hash_nodes(children: &[[u8; 40]], out: &mut [[u8; 40]]) {
                let zero = vzero();
                let shake_pad = vset1(SHAKE_PAD);
                let pad_last = vset1(PAD_LAST_LANE);

                let mut base = 0;
                while base < out.len() {
                    let batch = (out.len() - base).min(WIDTH);
                    let mut left = [[0u64; WIDTH]; 5];
                    let mut right = [[0u64; WIDTH]; 5];
                    for lane in 0..batch {
                        let idx = base + lane;
                        let l = read_value40(&children[2 * idx]);
                        let r = read_value40(&children[2 * idx + 1]);
                        for m in 0..5 {
                            left[m][lane] = l[m];
                            right[m][lane] = r[m];
                        }
                    }
                    let mut state = [zero; 25];
                    for m in 0..5 {
                        state[m] = vload(&left[m]);
                        state[5 + m] = vload(&right[m]);
                    }
                    state[10] = shake_pad;
                    state[16] = pad_last;
                    // SAFETY: CPU feature guaranteed by caller.
                    unsafe { keccak_f1600(&mut state) };

                    let o0 = vstore(state[0]);
                    let o1 = vstore(state[1]);
                    let o2 = vstore(state[2]);
                    let o3 = vstore(state[3]);
                    let o4 = vstore(state[4]);
                    for lane in 0..batch {
                        write_value40_words(
                            [o0[lane], o1[lane], o2[lane], o3[lane], o4[lane]],
                            &mut out[base + lane],
                        );
                    }
                    base += batch;
                }
            }

            // ISA-specific vector primitives injected below via submodule inclusion.
            include_isa_ops!($mod_name);
        }
    };
}

macro_rules! include_isa_ops {
    (avx512) => {
        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vzero() -> __m512i {
            _mm512_setzero_si512()
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vset1(x: u64) -> __m512i {
            _mm512_set1_epi64(x as i64)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vload(arr: &[u64; 8]) -> __m512i {
            // SAFETY: `arr` is a valid 64-byte (`8 * u64`) stack array; `_mm512_loadu_si512`
            // accepts unaligned pointers.
            unsafe { _mm512_loadu_si512(arr.as_ptr().cast()) }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vstore(v: __m512i) -> [u64; 8] {
            let mut out = [0u64; 8];
            // SAFETY: `out` is a valid 64-byte writable array; `_mm512_storeu_si512` accepts
            // unaligned pointers.
            unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), v) };
            out
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vxor(a: __m512i, b: __m512i) -> __m512i {
            _mm512_xor_si512(a, b)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vor(a: __m512i, b: __m512i) -> __m512i {
            _mm512_or_si512(a, b)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vand(a: __m512i, b: __m512i) -> __m512i {
            _mm512_and_si512(a, b)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vslli<const N: u32>(a: __m512i) -> __m512i {
            _mm512_slli_epi64::<N>(a)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vsrli<const N: u32>(a: __m512i) -> __m512i {
            _mm512_srli_epi64::<N>(a)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vrol<const L: i32, const R: i32>(a: __m512i) -> __m512i {
            _mm512_rol_epi64::<L>(a)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vxor5(a: __m512i, b: __m512i, c: __m512i, d: __m512i, e: __m512i) -> __m512i {
            let t = _mm512_ternarylogic_epi64::<0x96>(a, b, c);
            _mm512_ternarylogic_epi64::<0x96>(t, d, e)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn vchi(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
            _mm512_ternarylogic_epi64::<0xD2>(a, b, c)
        }
    };
    (avx2) => {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn vzero() -> __m256i {
            _mm256_setzero_si256()
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vset1(x: u64) -> __m256i {
            _mm256_set1_epi64x(x as i64)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vload(arr: &[u64; 4]) -> __m256i {
            // SAFETY: `arr` is a valid 32-byte (`4 * u64`) stack array; `_mm256_loadu_si256`
            // accepts unaligned pointers.
            unsafe { _mm256_loadu_si256(arr.as_ptr().cast()) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vstore(v: __m256i) -> [u64; 4] {
            let mut out = [0u64; 4];
            // SAFETY: `out` is a valid 32-byte writable array; `_mm256_storeu_si256` accepts
            // unaligned pointers.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
            out
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vxor(a: __m256i, b: __m256i) -> __m256i {
            _mm256_xor_si256(a, b)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vor(a: __m256i, b: __m256i) -> __m256i {
            _mm256_or_si256(a, b)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vand(a: __m256i, b: __m256i) -> __m256i {
            _mm256_and_si256(a, b)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vslli<const N: i32>(a: __m256i) -> __m256i {
            _mm256_slli_epi64::<N>(a)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vsrli<const N: i32>(a: __m256i) -> __m256i {
            _mm256_srli_epi64::<N>(a)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vrol<const L: i32, const R: i32>(a: __m256i) -> __m256i {
            _mm256_or_si256(_mm256_slli_epi64::<L>(a), _mm256_srli_epi64::<R>(a))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vxor5(a: __m256i, b: __m256i, c: __m256i, d: __m256i, e: __m256i) -> __m256i {
            _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d)),
                e,
            )
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn vchi(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
            _mm256_xor_si256(a, _mm256_andnot_si256(b, c))
        }
    };
}

define_soa_kernels!(avx512, "avx512f,popcnt", __m512i, 8);
define_soa_kernels!(avx2, "avx2,popcnt", __m256i, 4);

// ---------------------------------------------------------------------------
// Runtime CPU dispatch entrypoints
// ---------------------------------------------------------------------------

#[inline]
fn has_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("popcnt")
}

#[inline]
fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt")
}

pub(super) fn wots_leaves_fused(pp: &[u8; 20], seed: &[u8; 32], first: u32, out: &mut [[u8; 20]]) -> bool {
    if has_avx512() {
        // SAFETY: `avx512f` and `popcnt` checked at runtime above.
        unsafe { avx512::wots_leaves_fused(pp, seed, first, out) };
        true
    } else if has_avx2() {
        // SAFETY: `avx2` and `popcnt` checked at runtime above.
        unsafe { avx2::wots_leaves_fused(pp, seed, first, out) };
        true
    } else {
        false
    }
}

pub(super) fn wots_open_batched(
    pp: &[u8; 20],
    leaf_index: u32,
    digits: &[u8; 80],
    values: &mut [[u8; 20]; 80],
) -> bool {
    if has_avx512() {
        // SAFETY: `avx512f` and `popcnt` checked at runtime above.
        unsafe { avx512::wots_open_batched(pp, leaf_index, digits, values) };
        true
    } else if has_avx2() {
        // SAFETY: `avx2` and `popcnt` checked at runtime above.
        unsafe { avx2::wots_open_batched(pp, leaf_index, digits, values) };
        true
    } else {
        false
    }
}

pub(super) fn xmss_merkle_nodes(
    pp: &[u8; 20],
    level: u32,
    first_j: u32,
    children: &[[u8; 20]],
    out: &mut [[u8; 20]],
) -> bool {
    if has_avx512() {
        // SAFETY: `avx512f` and `popcnt` checked at runtime above.
        unsafe { avx512::xmss_merkle_nodes(pp, level, first_j, children, out) };
        true
    } else if has_avx2() {
        // SAFETY: `avx2` and `popcnt` checked at runtime above.
        unsafe { avx2::xmss_merkle_nodes(pp, level, first_j, children, out) };
        true
    } else {
        false
    }
}

pub(super) fn xmss_grind_randomizer(
    template: &[u8; 124],
    base_hi: u32,
    base_lo: u128,
    max_trials: u64,
) -> Option<Option<(u64, Hash)>> {
    if has_avx512() {
        // SAFETY: `avx512f` and `popcnt` checked at runtime above.
        Some(unsafe { avx512::xmss_grind_randomizer(template, base_hi, base_lo, max_trials) })
    } else if has_avx2() {
        // SAFETY: `avx2` and `popcnt` checked at runtime above.
        Some(unsafe { avx2::xmss_grind_randomizer(template, base_hi, base_lo, max_trials) })
    } else {
        None
    }
}

pub(super) fn vrf_batch_subtrees(
    seed: &[u8; 32],
    first_batch: u64,
    num_batches: usize,
    target_level: usize,
    out: &mut [[u8; 40]],
) -> bool {
    if has_avx512() {
        // SAFETY: `avx512f` and `popcnt` checked at runtime above.
        unsafe { avx512::vrf_batch_subtrees(seed, first_batch, num_batches, target_level, out) };
        true
    } else if has_avx2() {
        // SAFETY: `avx2` and `popcnt` checked at runtime above.
        unsafe { avx2::vrf_batch_subtrees(seed, first_batch, num_batches, target_level, out) };
        true
    } else {
        false
    }
}

pub(super) fn vrf_hash_leaves(first_slot: u64, secrets: &[[u8; 40]], out: &mut [[u8; 40]]) -> bool {
    if has_avx512() {
        // SAFETY: `avx512f` and `popcnt` checked at runtime above.
        unsafe { avx512::vrf_hash_leaves(first_slot, secrets, out) };
        true
    } else if has_avx2() {
        // SAFETY: `avx2` and `popcnt` checked at runtime above.
        unsafe { avx2::vrf_hash_leaves(first_slot, secrets, out) };
        true
    } else {
        false
    }
}

/// Fast single-batch VRF secret squeezing using 128-bit AVX-512VL (`xmm0..xmm31`, zero register
/// spills, `vpternlogq` + `vprolq`), keeping all 25 lanes resident across all 302 squeezes.
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn vrf_secret_batch_avx512vl(seed: &[u8; 32], batch_idx: u64, out: &mut [[u8; 40]]) {
    const VRF_SECRET_L0: u64 = u64::from_le_bytes(*b"VRF_SECR");
    const VRF_SECRET_L1_LO: u64 = u64::from_le_bytes([b'E', b'T', 0, 0, 0, 0, 0, 0]);
    let [s0, s1, s2, s3] = unpack_seed(seed);
    let zero = _mm_setzero_si128();
    let mut a = [zero; 25];
    a[0] = _mm_cvtsi64_si128(VRF_SECRET_L0 as i64);
    a[1] = _mm_cvtsi64_si128((VRF_SECRET_L1_LO | (s0 << 16)) as i64);
    a[2] = _mm_cvtsi64_si128(((s0 >> 48) | (s1 << 16)) as i64);
    a[3] = _mm_cvtsi64_si128(((s1 >> 48) | (s2 << 16)) as i64);
    a[4] = _mm_cvtsi64_si128(((s2 >> 48) | (s3 << 16)) as i64);
    a[5] = _mm_cvtsi64_si128(((s3 >> 48) | (batch_idx << 16)) as i64);
    a[6] = _mm_cvtsi64_si128(((batch_idx >> 48) | (SHAKE_PAD << 16)) as i64);
    a[16] = _mm_cvtsi64_si128(PAD_LAST_LANE as i64);

    #[target_feature(enable = "avx512f,avx512vl")]
    #[inline]
    unsafe fn f1600_xmm(a: &mut [__m128i; 25]) {
        for &rc in &RC {
            let c0 = _mm_ternarylogic_epi64::<0x96>(_mm_ternarylogic_epi64::<0x96>(a[0], a[5], a[10]), a[15], a[20]);
            let c1 = _mm_ternarylogic_epi64::<0x96>(_mm_ternarylogic_epi64::<0x96>(a[1], a[6], a[11]), a[16], a[21]);
            let c2 = _mm_ternarylogic_epi64::<0x96>(_mm_ternarylogic_epi64::<0x96>(a[2], a[7], a[12]), a[17], a[22]);
            let c3 = _mm_ternarylogic_epi64::<0x96>(_mm_ternarylogic_epi64::<0x96>(a[3], a[8], a[13]), a[18], a[23]);
            let c4 = _mm_ternarylogic_epi64::<0x96>(_mm_ternarylogic_epi64::<0x96>(a[4], a[9], a[14]), a[19], a[24]);

            let d0 = _mm_xor_si128(c4, _mm_rol_epi64::<1>(c1));
            let d1 = _mm_xor_si128(c0, _mm_rol_epi64::<1>(c2));
            let d2 = _mm_xor_si128(c1, _mm_rol_epi64::<1>(c3));
            let d3 = _mm_xor_si128(c2, _mm_rol_epi64::<1>(c4));
            let d4 = _mm_xor_si128(c3, _mm_rol_epi64::<1>(c0));
            for y in 0..5 {
                a[5 * y] = _mm_xor_si128(a[5 * y], d0);
                a[5 * y + 1] = _mm_xor_si128(a[5 * y + 1], d1);
                a[5 * y + 2] = _mm_xor_si128(a[5 * y + 2], d2);
                a[5 * y + 3] = _mm_xor_si128(a[5 * y + 3], d3);
                a[5 * y + 4] = _mm_xor_si128(a[5 * y + 4], d4);
            }

            let mut last = a[1];
            macro_rules! rp {
                ($j:expr, $r:expr) => {{
                    let tmp = a[$j];
                    a[$j] = _mm_rol_epi64::<$r>(last);
                    last = tmp;
                }};
            }
            rp!(10, 1);
            rp!(7, 3);
            rp!(11, 6);
            rp!(17, 10);
            rp!(18, 15);
            rp!(3, 21);
            rp!(5, 28);
            rp!(16, 36);
            rp!(8, 45);
            rp!(21, 55);
            rp!(24, 2);
            rp!(4, 14);
            rp!(15, 27);
            rp!(23, 41);
            rp!(19, 56);
            rp!(13, 8);
            rp!(12, 25);
            rp!(2, 43);
            rp!(20, 62);
            rp!(14, 18);
            rp!(22, 39);
            rp!(9, 61);
            rp!(6, 20);
            a[1] = _mm_rol_epi64::<44>(last);

            for y in 0..5 {
                let b = 5 * y;
                let (b0, b1, b2, b3, b4) = (a[b], a[b + 1], a[b + 2], a[b + 3], a[b + 4]);
                a[b] = _mm_ternarylogic_epi64::<0xD2>(b0, b1, b2);
                a[b + 1] = _mm_ternarylogic_epi64::<0xD2>(b1, b2, b3);
                a[b + 2] = _mm_ternarylogic_epi64::<0xD2>(b2, b3, b4);
                a[b + 3] = _mm_ternarylogic_epi64::<0xD2>(b3, b4, b0);
                a[b + 4] = _mm_ternarylogic_epi64::<0xD2>(b4, b0, b1);
            }
            a[0] = _mm_xor_si128(a[0], _mm_cvtsi64_si128(rc as i64));
        }
    }

    // SAFETY: `avx512f,avx512vl` guaranteed by caller.
    unsafe { f1600_xmm(&mut a) };
    let mut s_w = 0usize;
    for slot in out.iter_mut() {
        let mut words = [0u64; 5];
        for w in &mut words {
            if s_w == RATE_LANES {
                // SAFETY: `avx512f,avx512vl` guaranteed by caller.
                unsafe { f1600_xmm(&mut a) };
                s_w = 0;
            }
            *w = _mm_cvtsi128_si64(a[s_w]) as u64;
            s_w += 1;
        }
        write_value40_words(words, slot);
    }
    wipe_slice(&mut a, zero);
}

pub(super) fn vrf_secret_batch_single(seed: &[u8; 32], batch_idx: u64, out: &mut [[u8; 40]]) -> bool {
    if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vl") {
        // SAFETY: `avx512f` and `avx512vl` checked at runtime above.
        unsafe { vrf_secret_batch_avx512vl(seed, batch_idx, out) };
        true
    } else {
        false
    }
}

pub(super) fn vrf_hash_nodes(children: &[[u8; 40]], out: &mut [[u8; 40]]) -> bool {
    if has_avx512() {
        // SAFETY: `avx512f` and `popcnt` checked at runtime above.
        unsafe { avx512::vrf_hash_nodes(children, out) };
        true
    } else if has_avx2() {
        // SAFETY: `avx2` and `popcnt` checked at runtime above.
        unsafe { avx2::vrf_hash_nodes(children, out) };
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::simd;
    use super::*;

    #[test]
    fn avx512_and_avx2_wots_leaves_match_fallback() {
        let pp: [u8; 20] = core::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(3));
        let seed: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(31).wrapping_add(9));
        for count in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
            let first = 0x0001_0003u32;
            let mut want = vec![[0u8; 20]; count];
            simd::wots_leaves_fallback(&pp, &seed, first, &mut want);

            if has_avx2() {
                let mut got = vec![[0u8; 20]; count];
                // SAFETY: `avx2` checked above.
                unsafe { avx2::wots_leaves_fused(&pp, &seed, first, &mut got) };
                assert_eq!(got, want, "avx2 wots_leaves count={count}");
            }
            if has_avx512() {
                let mut got = vec![[0u8; 20]; count];
                // SAFETY: `avx512f` checked above.
                unsafe { avx512::wots_leaves_fused(&pp, &seed, first, &mut got) };
                assert_eq!(got, want, "avx512 wots_leaves count={count}");
            }
        }
    }

    #[test]
    fn avx512_and_avx2_wots_open_match_fallback() {
        let pp: [u8; 20] = core::array::from_fn(|i| i as u8 + 1);
        let digits: [u8; 80] = core::array::from_fn(|i| (i % 4) as u8);
        let start: [[u8; 20]; 80] = core::array::from_fn(|i| core::array::from_fn(|j| (i.wrapping_mul(13) + j) as u8));

        let mut want = start;
        simd::wots_open_fallback(&pp, 0x1234_5678, &digits, &mut want);

        if has_avx2() {
            let mut got = start;
            // SAFETY: `avx2` checked above.
            unsafe { avx2::wots_open_batched(&pp, 0x1234_5678, &digits, &mut got) };
            assert_eq!(got, want, "avx2 wots_open");
        }
        if has_avx512() {
            let mut got = start;
            // SAFETY: `avx512f` checked above.
            unsafe { avx512::wots_open_batched(&pp, 0x1234_5678, &digits, &mut got) };
            assert_eq!(got, want, "avx512 wots_open");
        }
    }

    #[test]
    fn avx512_and_avx2_xmss_nodes_match_fallback() {
        let pp: [u8; 20] = core::array::from_fn(|i| (i as u8) ^ 0x5A);
        for count in [1usize, 3, 4, 5, 7, 8, 9, 17] {
            let children: Vec<[u8; 20]> = (0..count * 2)
                .map(|i| core::array::from_fn(|j| (i * 23 + j * 7) as u8))
                .collect();
            let mut want = vec![[0u8; 20]; count];
            simd::xmss_merkle_nodes_fallback(&pp, 5, 0x0102_0304, &children, &mut want);

            if has_avx2() {
                let mut got = vec![[0u8; 20]; count];
                // SAFETY: `avx2` checked above.
                unsafe { avx2::xmss_merkle_nodes(&pp, 5, 0x0102_0304, &children, &mut got) };
                assert_eq!(got, want, "avx2 xmss_nodes count={count}");
            }
            if has_avx512() {
                let mut got = vec![[0u8; 20]; count];
                // SAFETY: `avx512f` checked above.
                unsafe { avx512::xmss_merkle_nodes(&pp, 5, 0x0102_0304, &children, &mut got) };
                assert_eq!(got, want, "avx512 xmss_nodes count={count}");
            }
        }
    }

    #[test]
    fn avx512_and_avx2_xmss_grind_match_fallback() {
        let template: [u8; 124] = core::array::from_fn(|i| (i * 11 + 5) as u8);
        let base_hi = 0xFFFF_FFFFu32;
        let base_lo = u128::MAX - 3; // exercises 128->160-bit carry boundary!
        let want = simd::xmss_grind_fallback(&template, base_hi, base_lo, 1 << 20);
        assert!(want.is_some());

        if has_avx2() {
            // SAFETY: `avx2` checked above.
            let got = unsafe { avx2::xmss_grind_randomizer(&template, base_hi, base_lo, 1 << 20) };
            assert_eq!(got, want, "avx2 xmss_grind");
        }
        if has_avx512() {
            // SAFETY: `avx512f` checked above.
            let got = unsafe { avx512::xmss_grind_randomizer(&template, base_hi, base_lo, 1 << 20) };
            assert_eq!(got, want, "avx512 xmss_grind");
        }
    }

    #[test]
    fn avx512_and_avx2_vrf_kernels_match_fallback() {
        let seed: [u8; 32] = core::array::from_fn(|i| (i * 41 + 3) as u8);
        for target_level in [0usize, 4, 8, 10] {
            let nodes_per_batch = 1usize << (10 - target_level);
            for num_batches in [1usize, 3, 4, 5, 8, 9] {
                let mut want = vec![[0u8; 40]; num_batches * nodes_per_batch];
                simd::vrf_batch_subtrees_fallback(&seed, 17, num_batches, target_level, &mut want);

                if has_avx2() {
                    let mut got = vec![[0u8; 40]; num_batches * nodes_per_batch];
                    // SAFETY: `avx2` checked above.
                    unsafe {
                        avx2::vrf_batch_subtrees(&seed, 17, num_batches, target_level, &mut got);
                    }
                    assert_eq!(got, want, "avx2 vrf_batch_subtrees lvl={target_level} n={num_batches}");
                }
                if has_avx512() {
                    let mut got = vec![[0u8; 40]; num_batches * nodes_per_batch];
                    // SAFETY: `avx512f` checked above.
                    unsafe {
                        avx512::vrf_batch_subtrees(&seed, 17, num_batches, target_level, &mut got);
                    }
                    assert_eq!(
                        got, want,
                        "avx512 vrf_batch_subtrees lvl={target_level} n={num_batches}"
                    );
                }
            }
        }

        // Test vrf_hash_leaves and vrf_hash_nodes across edge counts.
        for count in [1usize, 3, 4, 5, 7, 8, 9, 17] {
            let secrets: Vec<[u8; 40]> = (0..count)
                .map(|i| core::array::from_fn(|j| (i * 19 + j * 3) as u8))
                .collect();
            let mut want_l = vec![[0u8; 40]; count];
            simd::vrf_hash_leaves_fallback(1024, &secrets, &mut want_l);

            let children: Vec<[u8; 40]> = (0..count * 2)
                .map(|i| core::array::from_fn(|j| (i * 29 + j * 5) as u8))
                .collect();
            let mut want_n = vec![[0u8; 40]; count];
            simd::vrf_hash_nodes_fallback(&children, &mut want_n);

            if has_avx2() {
                let mut got_l = vec![[0u8; 40]; count];
                let mut got_n = vec![[0u8; 40]; count];
                // SAFETY: `avx2` checked above.
                unsafe {
                    avx2::vrf_hash_leaves(1024, &secrets, &mut got_l);
                    avx2::vrf_hash_nodes(&children, &mut got_n);
                }
                assert_eq!(got_l, want_l, "avx2 vrf_hash_leaves count={count}");
                assert_eq!(got_n, want_n, "avx2 vrf_hash_nodes count={count}");
            }
            if has_avx512() {
                let mut got_l = vec![[0u8; 40]; count];
                let mut got_n = vec![[0u8; 40]; count];
                // SAFETY: `avx512f` checked above.
                unsafe {
                    avx512::vrf_hash_leaves(1024, &secrets, &mut got_l);
                    avx512::vrf_hash_nodes(&children, &mut got_n);
                }
                assert_eq!(got_l, want_l, "avx512 vrf_hash_leaves count={count}");
                assert_eq!(got_n, want_n, "avx512 vrf_hash_nodes count={count}");
            }
        }
    }

    #[test]
    fn avx512vl_vrf_secret_batch_single_matches_shake256() {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vl") {
            let seed: [u8; 32] = core::array::from_fn(|i| (i * 53 + 7) as u8);
            for count in [1usize, 3, 17, 1024] {
                let mut want = vec![[0u8; 40]; count];
                simd::shake256(&[b"VRF_SECRET", &seed, &42u64.to_le_bytes()], want.as_flattened_mut());
                let mut got = vec![[0u8; 40]; count];
                // SAFETY: `avx512f` and `avx512vl` checked above.
                unsafe { vrf_secret_batch_avx512vl(&seed, 42, &mut got) };
                assert_eq!(got, want, "vrf_secret_batch_avx512vl count={count}");
            }
        }
    }
}
