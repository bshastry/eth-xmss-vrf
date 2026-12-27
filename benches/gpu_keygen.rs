use std::hint::black_box;
use std::time::Instant;

use eth_xmss_vrf::{GpuKeygen, SEED_LEN, vrf, xmss};

fn measure<T>(iters: usize, mut f: impl FnMut() -> T) -> f64 {
    let mut total = 0.0;
    for _ in 0..iters {
        let start = Instant::now();
        let out = f();
        total += start.elapsed().as_secs_f64();
        black_box(out);
    }
    total / iters as f64
}

fn main() {
    let gpu = GpuKeygen::new().expect("GPU adapter");
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    println!(
        "Keygen benchmark: CPU ({threads} threads) vs GPU ({} via {}) vs Hybrid CPU+GPU",
        gpu.adapter_name(),
        gpu.backend_name()
    );
    let seed = [0x11u8; SEED_LEN];

    println!("\nleanXMSS:");
    // Warmup CPU, GPU, and hybrid pipelines.
    black_box(xmss::SecretKey::from_seed(&seed, 12).unwrap());
    black_box(xmss::SecretKey::from_seed_gpu(&gpu, &seed, 12).unwrap());
    black_box(xmss::SecretKey::from_seed_hybrid(&gpu, &seed, 12).unwrap());

    for b in [16u32, 20, 24, 27] {
        let iters = match b {
            16 => 3,
            20 => 2,
            _ => 1,
        };
        let cpu_s = measure(iters, || {
            xmss::SecretKey::from_seed(black_box(&seed), b).unwrap()
        });
        let gpu_s = measure(iters, || {
            xmss::SecretKey::from_seed_gpu(&gpu, black_box(&seed), b).unwrap()
        });
        let hyb_s = measure(iters, || {
            xmss::SecretKey::from_seed_hybrid(&gpu, black_box(&seed), b).unwrap()
        });

        let leaves = (1u64 << b) as f64;
        for (label, mean_s) in [("CPU   ", cpu_s), ("GPU   ", gpu_s), ("Hybrid", hyb_s)] {
            let leaves_per_s = leaves / mean_s;
            let gperms_s = leaves_per_s * 266.0 / 1e9;
            let est_b30_s = mean_s * ((1u64 << 30) as f64 / leaves);
            let est_b32_s = mean_s * ((1u64 << 32) as f64 / leaves);
            println!(
                "  xmss b={b:<2} {label}  {:9.3} ms  ({:10.0} leaves/s, {:5.2} Gperms/s)  est b=30: {:6.1} s  est b=32: {:6.1} s",
                mean_s * 1e3,
                leaves_per_s,
                gperms_s,
                est_b30_s,
                est_b32_s
            );
        }
        println!(
            "    -> Hybrid vs GPU: {:+.1}% ({:.2}x) | Hybrid vs CPU: {:.2}x",
            (gpu_s / hyb_s - 1.0) * 100.0,
            gpu_s / hyb_s,
            cpu_s / hyb_s
        );
    }

    println!("\nleanVRF:");
    // Warmup CPU, GPU, and hybrid pipelines.
    black_box(vrf::SecretKey::from_seed(&seed, 0..=(1 << 20) - 1).unwrap());
    black_box(vrf::SecretKey::from_seed_gpu(&gpu, &seed, 0..=(1 << 20) - 1).unwrap());
    black_box(vrf::SecretKey::from_seed_hybrid(&gpu, &seed, 0..=(1 << 20) - 1).unwrap());

    for bits in [24u32, 28, 32] {
        let last = ((1u64 << bits) - 1) as u32;
        let iters = match bits {
            24 => 2,
            _ => 1,
        };
        let cpu_s = measure(iters, || {
            vrf::SecretKey::from_seed(black_box(&seed), 0..=last).unwrap()
        });
        let gpu_s = measure(iters, || {
            vrf::SecretKey::from_seed_gpu(&gpu, black_box(&seed), 0..=last).unwrap()
        });
        let hyb_s = measure(iters, || {
            vrf::SecretKey::from_seed_hybrid(&gpu, black_box(&seed), 0..=last).unwrap()
        });

        let slots = (1u64 << bits) as f64;
        for (label, mean_s) in [("CPU   ", cpu_s), ("GPU   ", gpu_s), ("Hybrid", hyb_s)] {
            let slots_per_s = slots / mean_s;
            let gperms_s = slots_per_s * (2350.0 / 1024.0) / 1e9;
            let est_full_s = mean_s * ((1u64 << 32) as f64 / slots);
            println!(
                "  vrf  2^{bits:<2} {label}  {:9.3} ms  ({:12.0} slots/s, {:5.2} Gperms/s)  est 2^32: {:5.2} s",
                mean_s * 1e3,
                slots_per_s,
                gperms_s,
                est_full_s
            );
        }
        println!(
            "    -> Hybrid vs GPU: {:+.1}% ({:.2}x) | Hybrid vs CPU: {:.2}x",
            (gpu_s / hyb_s - 1.0) * 100.0,
            gpu_s / hyb_s,
            cpu_s / hyb_s
        );
    }
}
