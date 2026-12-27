//! Cross-platform GPU key generation via `wgpu` (Vulkan, Metal, DX12) for both leanXMSS and
//! leanVRF.
//!
//! One reusable [`GpuKeygen`] context compiles both compute pipelines once and executes bounded
//! GPU submissions so individual dispatches stay well below OS GPU watchdog timeouts.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use zeroize::Zeroizing;

use crate::vrf::VALUE_LEN as VRF_VALUE_LEN;
use crate::{Error, Seed};

/// Maximum XMSS level-10 subtrees dispatched in one GPU submission (`512 * 1,024 = 2^19` leaves,
/// `2,048` level-8 workgroups, ~139.5M Keccak permutations). Kept bounded so each submission
/// finishes well below OS display-GPU 2 s TDR watchdogs even on modest GPUs, while ping-pong
/// double buffering keeps high-end GPUs saturated.
const MAX_XMSS_BATCH_NODES: u32 = 512;

/// Minimum XMSS GPU slab size when tail-shrinking in hybrid CPU+GPU mode (`32` level-10 nodes =
/// `128` level-8 workgroups).
const MIN_XMSS_GPU_SLAB: usize = 32;

/// Maximum VRF level-10 subtrees (secret batches) dispatched in one GPU submission
/// (`65,536 * 1,024 = 2^26` slots, ~154M Keccak permutations = 1,024 level-16 cached nodes,
/// 512 workgroups). Kept well below the 65,535 workgroup limit and short enough to avoid OS GPU
/// watchdog timeouts while ping-pong double buffering sustains peak GPU throughput.
const MAX_VRF_BATCH_SUBTREES: u32 = 65_536;

/// Level-10 subtrees (1,024-slot batches) computed per VRF workgroup (`128` threads x 1 subtree).
const VRF_SUBTREES_PER_WG: u32 = 128;

/// Zero-`unsafe`, zero-copy disjoint slice work-stealer shared between one dedicated GPU driver
/// thread and `cpu_threads` CPU worker threads.
struct SliceClaimer<'a, T> {
    state: Mutex<(usize, &'a mut [T])>,
    aborted: AtomicBool,
    gpu_ns_per_node: AtomicU64,
    cpu_ns_per_node: AtomicU64,
    cpu_threads: usize,
}

impl<'a, T> SliceClaimer<'a, T> {
    fn new(slice: &'a mut [T], cpu_threads: usize) -> Self {
        Self {
            state: Mutex::new((0, slice)),
            aborted: AtomicBool::new(false),
            gpu_ns_per_node: AtomicU64::new(0),
            cpu_ns_per_node: AtomicU64::new(0),
            cpu_threads: cpu_threads.max(1),
        }
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }

    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    fn record_gpu_sample(&self, nodes: usize, elapsed_ns: u64) {
        if nodes > 0 {
            let sample = (elapsed_ns / nodes as u64).max(1);
            let prev = self.gpu_ns_per_node.load(Ordering::Relaxed);
            let next = if prev == 0 {
                sample
            } else {
                (prev * 3 + sample) / 4
            };
            self.gpu_ns_per_node.store(next.max(1), Ordering::Relaxed);
        }
    }

    fn record_cpu_sample(&self, nodes: usize, elapsed_ns: u64) {
        if nodes > 0 {
            let sample = (elapsed_ns / nodes as u64).max(1);
            let prev = self.cpu_ns_per_node.load(Ordering::Relaxed);
            let next = if prev == 0 {
                sample
            } else {
                (prev * 3 + sample) / 4
            };
            self.cpu_ns_per_node.store(next.max(1), Ordering::Relaxed);
        }
    }

    fn claim_with(&self, choose_len: impl FnOnce(usize) -> usize) -> Option<(usize, &'a mut [T])> {
        if self.is_aborted() {
            return None;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let remaining = guard.1.len();
        if remaining == 0 {
            return None;
        }
        let take = choose_len(remaining).min(remaining);
        if take == 0 {
            return None;
        }
        let offset = guard.0;
        let full = std::mem::take(&mut guard.1);
        let (mine, rest) = full.split_at_mut(take);
        guard.0 = offset + take;
        guard.1 = rest;
        Some((offset, mine))
    }

    /// Claims a GPU-sized slab from the remaining slice, shrinking gracefully near the tail so
    /// the GPU and CPU threads converge to finish together.
    ///
    /// When `in_flight > 0` (ping-pong overlap) and the remaining work is small enough that CPU
    /// workers can absorb it before the in-flight GPU batch finishes, returns `None` so the GPU
    /// drains its in-flight batch first and then re-checks with `in_flight == 0`.
    fn claim_gpu(
        &self,
        max_gpu: usize,
        min_gpu: usize,
        in_flight: usize,
    ) -> Option<(usize, &'a mut [T])> {
        let min_gpu = min_gpu.max(1).min(max_gpu.max(1));
        self.claim_with(|remaining| {
            if remaining >= max_gpu.saturating_mul(2) {
                return max_gpu;
            }
            if in_flight == 0 && remaining <= min_gpu {
                return remaining;
            }
            let gpu_ns = self.gpu_ns_per_node.load(Ordering::Relaxed);
            let cpu_ns = self.cpu_ns_per_node.load(Ordering::Relaxed);
            if gpu_ns > 0 && cpu_ns > 0 {
                let cpu_term = (remaining as u128) * (cpu_ns as u128);
                let in_flight_term =
                    (in_flight as u128) * (self.cpu_threads as u128) * (gpu_ns as u128);
                if in_flight > 0 && cpu_term <= in_flight_term {
                    return 0;
                }
                let den = (cpu_ns as u128) + (self.cpu_threads as u128) * (gpu_ns as u128);
                let target = (cpu_term.saturating_sub(in_flight_term) / den) as usize;
                if in_flight > 0 && target < min_gpu && remaining > min_gpu {
                    return 0;
                }
                target.clamp(min_gpu, max_gpu).min(remaining)
            } else if in_flight > 0 {
                // Before throughput samples are available on a short (<2-batch) job, finish the
                // in-flight batch first rather than fragmenting the tail into extra GPU waves.
                0
            } else {
                (remaining * 2 / 3).clamp(min_gpu, max_gpu).min(remaining)
            }
        })
    }

    /// Claims a small CPU-sized chunk from the remaining slice, stepping aside near the very end
    /// when the GPU alone can finish all remaining nodes faster than one CPU chunk takes.
    fn claim_cpu(&self, chunk_nodes: usize) -> Option<(usize, &'a mut [T])> {
        self.claim_with(|remaining| {
            let take = chunk_nodes.max(1).min(remaining);
            let gpu_ns = self.gpu_ns_per_node.load(Ordering::Relaxed);
            let cpu_ns = self.cpu_ns_per_node.load(Ordering::Relaxed);
            if gpu_ns > 0 && cpu_ns > 0 {
                let gpu_rem_ns = (remaining as u128) * (gpu_ns as u128);
                let cpu_chunk_ns = (take as u128) * (cpu_ns as u128);
                // Keep a 1.25x margin so CPU workers finish before the GPU drains the tail.
                if gpu_rem_ns * 4 < cpu_chunk_ns * 5 {
                    return 0;
                }
            }
            take
        })
    }
}

/// Calls `claimer.abort()` on drop if not disarmed, preventing CPU workers from continuing if the
/// GPU driver thread exits unexpectedly.
struct AbortOnDrop<'a, T>(&'a SliceClaimer<'a, T>, bool);

impl<T> Drop for AbortOnDrop<'_, T> {
    fn drop(&mut self) {
        if self.1 {
            self.0.abort();
        }
    }
}

/// In-flight GPU submission awaiting asynchronous readback into its disjoint output slice.
struct PendingReadback<'a, const N: usize> {
    slot_idx: usize,
    copy_bytes: u64,
    submission: Option<wgpu::SubmissionIndex>,
    dst: &'a mut [[u8; N]],
}

/// Size in bytes of the XMSS `Params` uniform buffer (`16 * u32`).
const XMSS_PARAMS_BYTES: usize = 16 * 4;

/// Size in bytes of the VRF `Params` uniform buffer (`12 * u32`).
const VRF_PARAMS_BYTES: usize = 12 * 4;

const MAX_PARAMS_BYTES: usize = XMSS_PARAMS_BYTES;
const _: () = assert!(VRF_PARAMS_BYTES <= MAX_PARAMS_BYTES);

/// Best-effort wipe of a GPU `Params` uniform buffer holding secret seed material on every exit
/// path (including errors and unwinds), without panicking if the device was lost.
struct GpuBufWipe<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    buf: &'a wgpu::Buffer,
    len: usize,
    device_error: &'a Mutex<Option<String>>,
}

impl Drop for GpuBufWipe<'_> {
    fn drop(&mut self) {
        const ZEROS: [u8; MAX_PARAMS_BYTES] = [0u8; MAX_PARAMS_BYTES];
        if self.device_error.lock().is_ok_and(|g| g.is_some()) {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            self.queue.write_buffer(self.buf, 0, &ZEROS[..self.len]);
            let idx = self.queue.submit(std::iter::empty());
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: idx,
                timeout: None,
            });
        }));
    }
}

/// Reusable `wgpu` compute context for leanXMSS and leanVRF key generation.
pub struct GpuKeygen {
    adapter_name: String,
    backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bind_group_layout: wgpu::BindGroupLayout,
    xmss_level8_bgl: wgpu::BindGroupLayout,
    xmss_pipeline: wgpu::ComputePipeline,
    xmss_fold_pipeline: wgpu::ComputePipeline,
    vrf_pipeline: wgpu::ComputePipeline,
    device_error: Arc<Mutex<Option<String>>>,
}

impl GpuKeygen {
    /// Initializes a high-performance GPU adapter and compiles the leanXMSS and leanVRF keygen
    /// compute shaders.
    ///
    /// # Errors
    ///
    /// Fails with [`Error::Gpu`] if no suitable GPU adapter or device can be initialized.
    pub fn new() -> Result<Self, Error> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, Error> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Gpu(format!("no suitable GPU adapter found: {e}")))?;

        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("eth-xmss-vrf-gpu"),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Gpu(format!("failed to create GPU device: {e}")))?;

        let device_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        {
            let slot = Arc::clone(&device_error);
            device.on_uncaptured_error(Arc::new(move |err| {
                if let Ok(mut guard) = slot.lock() {
                    guard.get_or_insert_with(|| err.to_string());
                }
            }));
        }

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eth-xmss-vrf-keygen-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let xmss_level8_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eth-xmss-level8-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eth-xmss-vrf-keygen-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let xmss_fold_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eth-xmss-fold-layout"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&xmss_level8_bgl)],
            immediate_size: 0,
        });

        let xmss_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eth-xmss-keygen-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("xmss.wgsl").into()),
        });
        let xmss_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eth-xmss-keygen-pipeline"),
            layout: Some(&pipeline_layout),
            module: &xmss_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let xmss_fold_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eth-xmss-fold-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("xmss_fold.wgsl").into()),
        });
        let xmss_fold_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eth-xmss-fold-pipeline"),
            layout: Some(&xmss_fold_layout),
            module: &xmss_fold_shader,
            entry_point: Some("fold_level8_to_10"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let vrf_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eth-vrf-keygen-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("vrf.wgsl").into()),
        });
        let vrf_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eth-vrf-keygen-pipeline"),
            layout: Some(&pipeline_layout),
            module: &vrf_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let gpu = Self {
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            device,
            queue,
            bind_group_layout,
            xmss_level8_bgl,
            xmss_pipeline,
            xmss_fold_pipeline,
            vrf_pipeline,
            device_error,
        };
        gpu.check_device_error()?;
        Ok(gpu)
    }

    fn check_device_error(&self) -> Result<(), Error> {
        if let Ok(guard) = self.device_error.lock()
            && let Some(msg) = guard.as_deref()
        {
            return Err(Error::Gpu(format!("GPU device error: {msg}")));
        }
        Ok(())
    }

    /// Name of the active GPU device (e.g. `"NVIDIA GeForce RTX 5090"`).
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Active `wgpu` backend name (e.g. `"Vulkan"`, `"Metal"`, `"Dx12"`).
    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Computes all `count = 2^(b - 10)` leanXMSS level-10 Merkle tree nodes for `b >= 10`.
    pub(crate) fn compute_xmss_cached_level<const N: usize>(
        &self,
        pp: &[u8; N],
        seed: &Seed,
        count: usize,
    ) -> Result<Vec<[u8; N]>, Error> {
        debug_assert_eq!(N, 20);
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut cached = vec![[0u8; N]; count];
        let batch_cap = count.min(MAX_XMSS_BATCH_NODES as usize);
        let mut rest = cached.as_mut_slice();
        let mut offset = 0usize;
        self.run_xmss_gpu_loop(
            pp,
            seed,
            batch_cap,
            |_| {
                if rest.is_empty() {
                    return None;
                }
                let take = rest.len().min(batch_cap);
                let full = std::mem::take(&mut rest);
                let (mine, tail) = full.split_at_mut(take);
                rest = tail;
                let base = offset;
                offset += take;
                Some((base, mine))
            },
            |_, _| {},
        )?;
        Ok(cached)
    }

    /// Computes leanXMSS level-10 Merkle tree nodes directly into `out` using hybrid CPU+GPU
    /// work-stealing: one dedicated GPU driver thread feeds the ping-pong double-buffered GPU
    /// pipeline while `(available_parallelism - 1).max(1)` CPU worker threads compute disjoint
    /// 1-node chunks with the L1-fused SIMD kernel.
    pub(crate) fn compute_xmss_cached_level_hybrid<const N: usize, F>(
        &self,
        pp: &[u8; N],
        seed: &Seed,
        out: &mut [[u8; N]],
        cpu_compute_chunk: F,
    ) -> Result<(), Error>
    where
        F: Fn(usize, &mut [[u8; N]]) + Sync,
    {
        self.compute_xmss_cached_level_hybrid_with_cap(
            pp,
            seed,
            out,
            MAX_XMSS_BATCH_NODES as usize,
            cpu_compute_chunk,
        )
    }

    fn compute_xmss_cached_level_hybrid_with_cap<const N: usize, F>(
        &self,
        pp: &[u8; N],
        seed: &Seed,
        out: &mut [[u8; N]],
        max_batch_nodes: usize,
        cpu_compute_chunk: F,
    ) -> Result<(), Error>
    where
        F: Fn(usize, &mut [[u8; N]]) + Sync,
    {
        debug_assert_eq!(N, 20);
        if out.is_empty() {
            return Ok(());
        }
        self.check_device_error()?;

        let count = out.len();
        let batch_cap = count.min(max_batch_nodes.max(1));
        // When the entire tree fits in a single GPU batch, dispatching it in one submission
        // avoids wave fragmentation and single-node CPU tail latency.
        if count <= max_batch_nodes {
            let mut slot = Some(out);
            return self.run_xmss_gpu_loop(
                pp,
                seed,
                batch_cap,
                |_| slot.take().map(|dst| (0, dst)),
                |_, _| {},
            );
        }

        let min_gpu_slab = MIN_XMSS_GPU_SLAB.min((batch_cap / 2).max(1));
        let avail = std::thread::available_parallelism().map_or(1, usize::from);
        let cpu_threads = avail.saturating_sub(1).max(1).min(count);

        let claimer = SliceClaimer::new(out, cpu_threads);
        let gpu_err: Mutex<Option<Error>> = Mutex::new(None);
        let cpu_fn = &cpu_compute_chunk;

        std::thread::scope(|scope| {
            for _ in 0..cpu_threads {
                let claimer_ref = &claimer;
                scope.spawn(move || {
                    while let Some((offset, dst)) = claimer_ref.claim_cpu(1) {
                        let start = Instant::now();
                        cpu_fn(offset, dst);
                        let elapsed_ns = start.elapsed().as_nanos() as u64;
                        claimer_ref.record_cpu_sample(dst.len(), elapsed_ns);
                    }
                });
            }

            let mut abort_guard = AbortOnDrop(&claimer, true);
            let res = self.run_xmss_gpu_loop(
                pp,
                seed,
                batch_cap,
                |in_flight| claimer.claim_gpu(batch_cap, min_gpu_slab, in_flight),
                |nodes, elapsed_ns| claimer.record_gpu_sample(nodes, elapsed_ns),
            );
            match res {
                Ok(()) => {
                    abort_guard.1 = false;
                }
                Err(err) => {
                    if let Ok(mut guard) = gpu_err.lock() {
                        *guard = Some(err);
                    }
                    claimer.abort();
                    abort_guard.1 = false;
                }
            }
        });

        if let Some(err) = gpu_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        Ok(())
    }

    fn run_xmss_gpu_loop<'a, const N: usize>(
        &self,
        pp: &[u8; N],
        seed: &Seed,
        batch_cap: usize,
        mut claim: impl FnMut(usize) -> Option<(usize, &'a mut [[u8; N]])>,
        mut on_batch_done: impl FnMut(usize, u64),
    ) -> Result<(), Error> {
        debug_assert_eq!(N, 20);
        debug_assert!(batch_cap > 0);
        self.check_device_error()?;

        let out_buf_bytes = (batch_cap * N) as u64;
        // 4 level-8 nodes per level-10 node, each stored bit-interleaved as 6 u32s (24 B).
        let level8_buf_bytes = (batch_cap * 4 * 24) as u64;

        let make_slot = |idx: usize| {
            let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "eth-xmss-params-0"
                } else {
                    "eth-xmss-params-1"
                }),
                size: XMSS_PARAMS_BYTES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let level8_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "eth-xmss-level8-0"
                } else {
                    "eth-xmss-level8-1"
                }),
                size: level8_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let storage_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "eth-xmss-level10-0"
                } else {
                    "eth-xmss-level10-1"
                }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "eth-xmss-readback-0"
                } else {
                    "eth-xmss-readback-1"
                }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let pass1_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if idx == 0 {
                    "eth-xmss-pass1-bg-0"
                } else {
                    "eth-xmss-pass1-bg-1"
                }),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: level8_buf.as_entire_binding(),
                    },
                ],
            });
            let pass2_bg0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if idx == 0 {
                    "eth-xmss-pass2-bg0-0"
                } else {
                    "eth-xmss-pass2-bg0-1"
                }),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: storage_buf.as_entire_binding(),
                    },
                ],
            });
            let pass2_bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if idx == 0 {
                    "eth-xmss-pass2-bg1-0"
                } else {
                    "eth-xmss-pass2-bg1-1"
                }),
                layout: &self.xmss_level8_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: level8_buf.as_entire_binding(),
                }],
            });
            (
                params_buf,
                storage_buf,
                readback_buf,
                pass1_bg,
                pass2_bg0,
                pass2_bg1,
            )
        };

        let slots = [make_slot(0), make_slot(1)];
        let _wipe0 = GpuBufWipe {
            device: &self.device,
            queue: &self.queue,
            buf: &slots[0].0,
            len: XMSS_PARAMS_BYTES,
            device_error: &self.device_error,
        };
        let _wipe1 = GpuBufWipe {
            device: &self.device,
            queue: &self.queue,
            buf: &slots[1].0,
            len: XMSS_PARAMS_BYTES,
            device_error: &self.device_error,
        };

        let mut params_bytes = Zeroizing::new([0u8; XMSS_PARAMS_BYTES]);
        params_bytes[0..20].copy_from_slice(pp);
        params_bytes[32..64].copy_from_slice(seed);

        let mut pending: Option<PendingReadback<'a, N>> = None;
        let mut slot_idx = 0usize;
        let mut last_done = Instant::now();

        loop {
            let in_flight = pending.as_ref().map_or(0, |p| p.dst.len());
            let Some((base, dst)) = claim(in_flight) else {
                if let Some(prev) = pending.take() {
                    let prev_nodes = prev.dst.len();
                    self.readback_into_slice(
                        &slots[prev.slot_idx].2,
                        prev.copy_bytes,
                        prev.submission,
                        prev.dst,
                    )?;
                    let now = Instant::now();
                    on_batch_done(prev_nodes, now.duration_since(last_done).as_nanos() as u64);
                    last_done = now;
                    continue;
                }
                break;
            };

            if pending.is_none() {
                last_done = Instant::now();
            }

            let batch = dst.len();
            debug_assert!(batch > 0 && batch <= batch_cap);
            let batch_u32 = batch as u32;
            params_bytes[20..24].copy_from_slice(&(base as u32).to_le_bytes());
            params_bytes[24..28].copy_from_slice(&batch_u32.to_le_bytes());

            let (params_buf, storage_buf, readback_buf, pass1_bg, pass2_bg0, pass2_bg1) =
                &slots[slot_idx];
            self.queue.write_buffer(params_buf, 0, &*params_bytes);

            let copy_bytes = (batch * N) as u64;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("eth-xmss-keygen-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("eth-xmss-level8-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.xmss_pipeline);
                pass.set_bind_group(0, pass1_bg, &[]);
                pass.dispatch_workgroups(batch_u32 << 2, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("eth-xmss-fold-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.xmss_fold_pipeline);
                pass.set_bind_group(0, pass2_bg0, &[]);
                pass.set_bind_group(1, pass2_bg1, &[]);
                pass.dispatch_workgroups(batch_u32.div_ceil(64), 1, 1);
            }
            encoder.copy_buffer_to_buffer(storage_buf, 0, readback_buf, 0, copy_bytes);
            let submission = self.queue.submit(Some(encoder.finish()));

            // Overlap this batch's GPU execution with readback of the previous batch.
            if let Some(prev) = pending.replace(PendingReadback {
                slot_idx,
                copy_bytes,
                submission,
                dst,
            }) {
                let prev_nodes = prev.dst.len();
                self.readback_into_slice(
                    &slots[prev.slot_idx].2,
                    prev.copy_bytes,
                    prev.submission,
                    prev.dst,
                )?;
                let now = Instant::now();
                on_batch_done(prev_nodes, now.duration_since(last_done).as_nanos() as u64);
                last_done = now;
            }

            slot_idx ^= 1;
        }

        Ok(())
    }

    /// Computes `count` full leanVRF Merkle nodes at height `10 + fold_steps` (`fold_steps <= 6`),
    /// starting at node index `first_node`.
    pub(crate) fn compute_vrf_cached_level(
        &self,
        seed: &Seed,
        first_node: u64,
        count: usize,
        fold_steps: usize,
    ) -> Result<Vec<[u8; VRF_VALUE_LEN]>, Error> {
        assert!(fold_steps <= 6, "VRF GPU fold_steps {fold_steps} exceeds max 6");
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut cached = vec![[0u8; VRF_VALUE_LEN]; count];
        let max_nodes_per_batch = (MAX_VRF_BATCH_SUBTREES as usize) >> fold_steps;
        let batch_cap = count.min(max_nodes_per_batch);
        let mut rest = cached.as_mut_slice();
        let mut offset = 0usize;
        self.run_vrf_gpu_loop(
            seed,
            first_node,
            fold_steps,
            batch_cap,
            |_| {
                if rest.is_empty() {
                    return None;
                }
                let take = rest.len().min(batch_cap);
                let full = std::mem::take(&mut rest);
                let (mine, tail) = full.split_at_mut(take);
                rest = tail;
                let base = offset;
                offset += take;
                Some((base, mine))
            },
            |_, _| {},
        )?;
        Ok(cached)
    }

    /// Computes full leanVRF Merkle nodes at height `10 + fold_steps` (`fold_steps <= 6`) starting
    /// at `first_node` directly into `out` using hybrid CPU+GPU work-stealing.
    pub(crate) fn compute_vrf_cached_level_hybrid<F>(
        &self,
        seed: &Seed,
        first_node: u64,
        fold_steps: usize,
        out: &mut [[u8; VRF_VALUE_LEN]],
        cpu_compute_chunk: F,
    ) -> Result<(), Error>
    where
        F: Fn(u64, &mut [[u8; VRF_VALUE_LEN]]) + Sync,
    {
        self.compute_vrf_cached_level_hybrid_with_cap(
            seed,
            first_node,
            fold_steps,
            out,
            MAX_VRF_BATCH_SUBTREES as usize,
            cpu_compute_chunk,
        )
    }

    fn compute_vrf_cached_level_hybrid_with_cap<F>(
        &self,
        seed: &Seed,
        first_node: u64,
        fold_steps: usize,
        out: &mut [[u8; VRF_VALUE_LEN]],
        max_batch_subtrees: usize,
        cpu_compute_chunk: F,
    ) -> Result<(), Error>
    where
        F: Fn(u64, &mut [[u8; VRF_VALUE_LEN]]) + Sync,
    {
        assert!(fold_steps <= 6, "VRF GPU fold_steps {fold_steps} exceeds max 6");
        if out.is_empty() {
            return Ok(());
        }
        self.check_device_error()?;

        let count = out.len();
        let max_nodes_per_batch = (max_batch_subtrees >> fold_steps).max(1);
        let batch_cap = count.min(max_nodes_per_batch);
        // When the entire range fits in a single GPU batch, dispatching it in one submission
        // avoids splitting a single SM wave into multiple waves.
        if count <= max_nodes_per_batch {
            let mut slot = Some(out);
            return self.run_vrf_gpu_loop(
                seed,
                first_node,
                fold_steps,
                batch_cap,
                |_| slot.take().map(|dst| (0, dst)),
                |_, _| {},
            );
        }

        let nodes_per_wg = (VRF_SUBTREES_PER_WG >> fold_steps) as usize;
        let min_gpu_slab = (nodes_per_wg * 32).min((batch_cap / 2).max(1)).max(1);
        // Pick a CPU chunk size so each claim fills an 8-way AVX-512 batch of secret subtrees
        // (8 nodes at fold_steps=0, 4 at fold_steps=1, 2 at fold_steps=2, 1 at fold_steps>=3).
        let cpu_chunk = (8usize >> fold_steps).max(1);

        let avail = std::thread::available_parallelism().map_or(1, usize::from);
        let cpu_threads = avail.saturating_sub(1).max(1).min(count.div_ceil(cpu_chunk));

        let claimer = SliceClaimer::new(out, cpu_threads);
        let gpu_err: Mutex<Option<Error>> = Mutex::new(None);
        let cpu_fn = &cpu_compute_chunk;

        std::thread::scope(|scope| {
            for _ in 0..cpu_threads {
                let claimer_ref = &claimer;
                scope.spawn(move || {
                    while let Some((offset, dst)) = claimer_ref.claim_cpu(cpu_chunk) {
                        let start = Instant::now();
                        cpu_fn(first_node + offset as u64, dst);
                        let elapsed_ns = start.elapsed().as_nanos() as u64;
                        claimer_ref.record_cpu_sample(dst.len(), elapsed_ns);
                    }
                });
            }

            let mut abort_guard = AbortOnDrop(&claimer, true);
            let res = self.run_vrf_gpu_loop(
                seed,
                first_node,
                fold_steps,
                batch_cap,
                |in_flight| claimer.claim_gpu(batch_cap, min_gpu_slab, in_flight),
                |nodes, elapsed_ns| claimer.record_gpu_sample(nodes, elapsed_ns),
            );
            match res {
                Ok(()) => {
                    abort_guard.1 = false;
                }
                Err(err) => {
                    if let Ok(mut guard) = gpu_err.lock() {
                        *guard = Some(err);
                    }
                    claimer.abort();
                    abort_guard.1 = false;
                }
            }
        });

        if let Some(err) = gpu_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        Ok(())
    }

    fn run_vrf_gpu_loop<'a>(
        &self,
        seed: &Seed,
        first_node: u64,
        fold_steps: usize,
        batch_cap: usize,
        mut claim: impl FnMut(usize) -> Option<(usize, &'a mut [[u8; VRF_VALUE_LEN]])>,
        mut on_batch_done: impl FnMut(usize, u64),
    ) -> Result<(), Error> {
        debug_assert!(fold_steps <= 6 && batch_cap > 0);
        self.check_device_error()?;

        let out_buf_bytes = (batch_cap * VRF_VALUE_LEN) as u64;
        let nodes_per_wg = VRF_SUBTREES_PER_WG >> fold_steps;

        let make_slot = |idx: usize| {
            let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "eth-vrf-params-0"
                } else {
                    "eth-vrf-params-1"
                }),
                size: VRF_PARAMS_BYTES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let storage_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "eth-vrf-cached-0"
                } else {
                    "eth-vrf-cached-1"
                }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 {
                    "eth-vrf-readback-0"
                } else {
                    "eth-vrf-readback-1"
                }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if idx == 0 {
                    "eth-vrf-keygen-bg-0"
                } else {
                    "eth-vrf-keygen-bg-1"
                }),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: storage_buf.as_entire_binding(),
                    },
                ],
            });
            (params_buf, storage_buf, readback_buf, bind_group)
        };

        let slots = [make_slot(0), make_slot(1)];
        let _wipe0 = GpuBufWipe {
            device: &self.device,
            queue: &self.queue,
            buf: &slots[0].0,
            len: VRF_PARAMS_BYTES,
            device_error: &self.device_error,
        };
        let _wipe1 = GpuBufWipe {
            device: &self.device,
            queue: &self.queue,
            buf: &slots[1].0,
            len: VRF_PARAMS_BYTES,
            device_error: &self.device_error,
        };

        let mut params_bytes = Zeroizing::new([0u8; VRF_PARAMS_BYTES]);
        params_bytes[0..32].copy_from_slice(seed);
        params_bytes[40..44].copy_from_slice(&(fold_steps as u32).to_le_bytes());

        let mut pending: Option<PendingReadback<'a, VRF_VALUE_LEN>> = None;
        let mut slot_idx = 0usize;
        let mut last_done = Instant::now();

        loop {
            let in_flight = pending.as_ref().map_or(0, |p| p.dst.len());
            let Some((offset, dst)) = claim(in_flight) else {
                if let Some(prev) = pending.take() {
                    let prev_nodes = prev.dst.len();
                    self.readback_into_slice(
                        &slots[prev.slot_idx].2,
                        prev.copy_bytes,
                        prev.submission,
                        prev.dst,
                    )?;
                    let now = Instant::now();
                    on_batch_done(prev_nodes, now.duration_since(last_done).as_nanos() as u64);
                    last_done = now;
                    continue;
                }
                break;
            };

            if pending.is_none() {
                last_done = Instant::now();
            }

            let batch_nodes = dst.len();
            debug_assert!(batch_nodes > 0 && batch_nodes <= batch_cap);
            let base_batch = ((first_node + offset as u64) << fold_steps) as u32;
            let out_count = batch_nodes as u32;
            let workgroups = out_count.div_ceil(nodes_per_wg);

            params_bytes[32..36].copy_from_slice(&base_batch.to_le_bytes());
            params_bytes[36..40].copy_from_slice(&out_count.to_le_bytes());

            let (params_buf, storage_buf, readback_buf, bind_group) = &slots[slot_idx];
            self.queue.write_buffer(params_buf, 0, &*params_bytes);

            let copy_bytes = (batch_nodes * VRF_VALUE_LEN) as u64;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("eth-vrf-keygen-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("eth-vrf-keygen-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.vrf_pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(storage_buf, 0, readback_buf, 0, copy_bytes);
            let submission = self.queue.submit(Some(encoder.finish()));

            // Overlap this batch's GPU execution with readback of the previous batch.
            if let Some(prev) = pending.replace(PendingReadback {
                slot_idx,
                copy_bytes,
                submission,
                dst,
            }) {
                let prev_nodes = prev.dst.len();
                self.readback_into_slice(
                    &slots[prev.slot_idx].2,
                    prev.copy_bytes,
                    prev.submission,
                    prev.dst,
                )?;
                let now = Instant::now();
                on_batch_done(prev_nodes, now.duration_since(last_done).as_nanos() as u64);
                last_done = now;
            }

            slot_idx ^= 1;
        }

        Ok(())
    }

    fn readback_into_slice<const N: usize>(
        &self,
        readback_buf: &wgpu::Buffer,
        copy_bytes: u64,
        submission: Option<wgpu::SubmissionIndex>,
        out: &mut [[u8; N]],
    ) -> Result<(), Error> {
        self.check_device_error()?;
        let slice = readback_buf.slice(0..copy_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            })
            .map_err(|e| Error::Gpu(format!("GPU poll failed: {e}")))?;
        self.check_device_error()?;
        rx.recv()
            .map_err(|_| Error::Gpu("GPU readback channel closed".to_owned()))?
            .map_err(|e| Error::Gpu(format!("GPU buffer map failed: {e}")))?;

        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| Error::Gpu(format!("GPU mapped range failed: {e}")))?;
            let chunks = mapped.as_chunks::<N>().0;
            let got = chunks.len();
            if got != out.len() {
                drop(mapped);
                readback_buf.unmap();
                return Err(Error::Gpu(format!(
                    "GPU readback size mismatch: got {got} nodes, expected {}",
                    out.len()
                )));
            }
            out.copy_from_slice(chunks);
        }
        readback_buf.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::GpuKeygen;
    use crate::{Error, SEED_LEN, vrf, xmss};

    fn shared_gpu() -> &'static GpuKeygen {
        static GPU: OnceLock<GpuKeygen> = OnceLock::new();
        GPU.get_or_init(|| GpuKeygen::new().expect("GPU adapter"))
    }

    #[test]
    fn xmss_gpu_keygen_matches_cpu_bit_for_bit() {
        let gpu = shared_gpu();
        let seed = [0x3au8; SEED_LEN];
        let message = [0x42u8; 40];

        for b in [4u32, 10, 11, 12, 14] {
            let cpu_sk = xmss::SecretKey::from_seed(&seed, b).unwrap();
            let gpu_sk = xmss::SecretKey::from_seed_gpu(gpu, &seed, b).unwrap();
            assert_eq!(gpu_sk.public_key(), cpu_sk.public_key(), "pk mismatch at b={b}");
            assert_eq!(
                gpu_sk.cache_to_bytes(),
                cpu_sk.cache_to_bytes(),
                "cache mismatch at b={b}"
            );
            let sig = gpu_sk.sign(&message, (1u32 << b) - 1).unwrap();
            gpu_sk.public_key().verify(&message, &sig).unwrap();
        }
    }

    #[test]
    fn xmss_hybrid_keygen_matches_cpu_and_gpu_bit_for_bit() {
        let gpu = shared_gpu();
        let seed = [0x6bu8; SEED_LEN];
        let message = [0x99u8; 40];

        assert_eq!(
            xmss::SecretKey::from_seed_hybrid(gpu, &seed, 33).unwrap_err(),
            Error::InvalidLogLifetime { log_lifetime: 33 }
        );

        for b in [4u32, 10, 12, 14, 16] {
            let cpu_sk = xmss::SecretKey::from_seed(&seed, b).unwrap();
            let gpu_sk = xmss::SecretKey::from_seed_gpu(gpu, &seed, b).unwrap();
            let hyb_sk = xmss::SecretKey::from_seed_hybrid(gpu, &seed, b).unwrap();

            assert_eq!(hyb_sk.public_key(), cpu_sk.public_key(), "hybrid vs cpu pk mismatch at b={b}");
            assert_eq!(hyb_sk.public_key(), gpu_sk.public_key(), "hybrid vs gpu pk mismatch at b={b}");
            assert_eq!(
                hyb_sk.cache_to_bytes(),
                cpu_sk.cache_to_bytes(),
                "hybrid vs cpu cache mismatch at b={b}"
            );
            assert_eq!(
                hyb_sk.cache_to_bytes(),
                gpu_sk.cache_to_bytes(),
                "hybrid vs gpu cache mismatch at b={b}"
            );

            let sig0 = hyb_sk.sign(&message, 0).unwrap();
            hyb_sk.public_key().verify(&message, &sig0).unwrap();
            let sig_last = hyb_sk.sign(&message, (1u32 << b) - 1).unwrap();
            hyb_sk.public_key().verify(&message, &sig_last).unwrap();
        }

        // Exercise real multi-batch hybrid CPU+GPU execution (b=20 -> 1,024 nodes > MAX_XMSS_BATCH_NODES=512).
        let gpu_20 = xmss::SecretKey::from_seed_gpu(gpu, &seed, 20).unwrap();
        let hyb_20 = xmss::SecretKey::from_seed_hybrid(gpu, &seed, 20).unwrap();
        assert_eq!(hyb_20.public_key(), gpu_20.public_key(), "b=20 pk mismatch");
        assert_eq!(
            hyb_20.cache_to_bytes(),
            gpu_20.cache_to_bytes(),
            "b=20 cache mismatch"
        );
    }

    #[test]
    fn hybrid_forced_multibatch_cpu_and_gpu_both_contribute() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let gpu = shared_gpu();
        let seed = [0x4eu8; SEED_LEN];

        // Force multi-batch hybrid for XMSS (64 nodes with max_batch=8) and verify both CPU and
        // GPU produce identical nodes to pure GPU.
        let pp = [0x12u8; 20];
        let expected_xmss = gpu.compute_xmss_cached_level(&pp, &seed, 64).unwrap();
        let mut actual_xmss = vec![[0u8; 20]; 64];
        let xmss_cpu_nodes = AtomicUsize::new(0);
        gpu.compute_xmss_cached_level_hybrid_with_cap(&pp, &seed, &mut actual_xmss, 8, |off, dst| {
            xmss_cpu_nodes.fetch_add(dst.len(), Ordering::Relaxed);
            dst.copy_from_slice(&expected_xmss[off..off + dst.len()]);
        })
        .unwrap();
        assert_eq!(actual_xmss, expected_xmss);
        assert!(
            xmss_cpu_nodes.load(Ordering::Relaxed) > 0,
            "expected CPU workers to claim XMSS chunks in multi-batch hybrid mode"
        );

        // Force multi-batch hybrid for VRF across fold_steps=0, 1, 2 (max_batch_subtrees=256).
        for fold_steps in [0usize, 1, 2] {
            let count = 1024usize >> fold_steps;
            let expected_vrf = gpu
                .compute_vrf_cached_level(&seed, 17, count, fold_steps)
                .unwrap();
            let mut actual_vrf = vec![[0u8; super::VRF_VALUE_LEN]; count];
            let vrf_cpu_nodes = AtomicUsize::new(0);
            gpu.compute_vrf_cached_level_hybrid_with_cap(
                &seed,
                17,
                fold_steps,
                &mut actual_vrf,
                256,
                |node_idx, dst| {
                    let off = (node_idx - 17) as usize;
                    vrf_cpu_nodes.fetch_add(dst.len(), Ordering::Relaxed);
                    dst.copy_from_slice(&expected_vrf[off..off + dst.len()]);
                },
            )
            .unwrap();
            assert_eq!(actual_vrf, expected_vrf, "VRF fold_steps={fold_steps}");
            assert!(
                vrf_cpu_nodes.load(Ordering::Relaxed) > 0,
                "expected CPU workers to claim VRF chunks at fold_steps={fold_steps}"
            );
        }
    }

    #[test]
    fn vrf_gpu_keygen_matches_cpu_bit_for_bit() {
        let gpu = shared_gpu();
        let seed = [0x5cu8; SEED_LEN];

        // Empty range must return InvalidVrfRange.
        assert_eq!(
            vrf::SecretKey::from_seed_gpu(gpu, &seed, core::ops::RangeInclusive::new(10, 5))
                .unwrap_err(),
            Error::InvalidVrfRange { first: 10, last: 5 }
        );

        let ranges = [
            // Small subrange (CPU fallback, level < 10)
            0..=0,
            100..=1_999,
            0..=(1 << 16) - 1,
            // Aligned multi-subtree ranges hitting GPU at level=10 (fold_steps=0)
            0..=(1 << 19) - 1,
            0..=(1 << 20) - 1,
            // Unaligned subrange crossing cached-subtree boundaries on both ends (level=10)
            37..=(1 << 19) + 123,
            // Unaligned subrange near u32::MAX (level=10, exercises high batch indices)
            (u32::MAX - 300_000)..=u32::MAX,
            // Range with 2^20 + 1 slots -> level=11 (fold_steps=1), unaligned right boundary
            0..=(1 << 20),
            // Unaligned on both ends at level=11 (fold_steps=1)
            5_000..=(1 << 20) + 7_777,
        ];

        for slots in ranges {
            let cpu_sk = vrf::SecretKey::from_seed(&seed, slots.clone()).unwrap();
            let gpu_sk = vrf::SecretKey::from_seed_gpu(gpu, &seed, slots.clone()).unwrap();
            assert_eq!(
                gpu_sk.public_key(),
                cpu_sk.public_key(),
                "pk mismatch for {slots:?}"
            );
            assert_eq!(
                gpu_sk.cache_to_bytes(),
                cpu_sk.cache_to_bytes(),
                "cache mismatch for {slots:?}"
            );

            // Round-trip through from_cache_bytes and verify boundary + interior slots.
            let pk = gpu_sk.public_key();
            let reloaded =
                vrf::SecretKey::from_cache_bytes(&seed, &pk, &gpu_sk.cache_to_bytes()).unwrap();
            let first = *slots.start();
            let last = *slots.end();
            let mid = first + (last - first) / 2;
            for slot in [first, mid, last] {
                let proof = reloaded.prove(slot).unwrap();
                let out = pk.verify(slot.into(), &proof).unwrap();
                assert_eq!(out, proof.output());
            }
        }
    }

    #[test]
    fn vrf_hybrid_keygen_matches_cpu_and_gpu_bit_for_bit() {
        let gpu = shared_gpu();
        let seed = [0x8du8; SEED_LEN];

        // Empty range must return InvalidVrfRange.
        assert_eq!(
            vrf::SecretKey::from_seed_hybrid(gpu, &seed, core::ops::RangeInclusive::new(10, 5))
                .unwrap_err(),
            Error::InvalidVrfRange { first: 10, last: 5 }
        );

        let ranges = [
            // Small subrange (CPU fallback, level < 10)
            0..=0,
            100..=1_999,
            0..=(1 << 16) - 1,
            // Aligned level=10 (fold_steps=0)
            0..=(1 << 19) - 1,
            0..=(1 << 20) - 1,
            // Unaligned boundary range at level=10
            37..=(1 << 19) + 123,
            // High u32::MAX range (level=10)
            (u32::MAX - 300_000)..=u32::MAX,
            // level=11 (fold_steps=1) unaligned on both ends
            5_000..=(1 << 20) + 7_777,
            // level=12 (fold_steps=2) multi-batch hybrid range (2^22 + 1 slots)
            0..=(1 << 22),
            // level=12 (fold_steps=2) aligned 2^23 slots
            0..=(1 << 23) - 1,
        ];

        for slots in ranges {
            let cpu_sk = vrf::SecretKey::from_seed(&seed, slots.clone()).unwrap();
            let gpu_sk = vrf::SecretKey::from_seed_gpu(gpu, &seed, slots.clone()).unwrap();
            let hyb_sk = vrf::SecretKey::from_seed_hybrid(gpu, &seed, slots.clone()).unwrap();

            assert_eq!(
                hyb_sk.public_key(),
                cpu_sk.public_key(),
                "hybrid vs cpu pk mismatch for {slots:?}"
            );
            assert_eq!(
                hyb_sk.public_key(),
                gpu_sk.public_key(),
                "hybrid vs gpu pk mismatch for {slots:?}"
            );
            assert_eq!(
                hyb_sk.cache_to_bytes(),
                cpu_sk.cache_to_bytes(),
                "hybrid vs cpu cache mismatch for {slots:?}"
            );
            assert_eq!(
                hyb_sk.cache_to_bytes(),
                gpu_sk.cache_to_bytes(),
                "hybrid vs gpu cache mismatch for {slots:?}"
            );

            let pk = hyb_sk.public_key();
            let reloaded =
                vrf::SecretKey::from_cache_bytes(&seed, &pk, &hyb_sk.cache_to_bytes()).unwrap();
            let first = *slots.start();
            let last = *slots.end();
            let mid = first + (last - first) / 2;
            for slot in [first, mid, last] {
                let proof = reloaded.prove(slot).unwrap();
                let out = pk.verify(slot.into(), &proof).unwrap();
                assert_eq!(out, proof.output());
            }
        }
    }

    #[test]
    fn vrf_gpu_fold_steps_zero_through_six_match_cpu() {
        let gpu = shared_gpu();
        let seed = [0xa7u8; SEED_LEN];

        // Build a 2^17-slot CPU tree (covering two level-16 subtrees: indices 0 and 1).
        let cpu_sk = vrf::SecretKey::from_seed(&seed, 0..=(1 << 17) - 1).unwrap();
        let proof_zero = cpu_sk.prove(0).unwrap().to_bytes();
        let proof_high = cpu_sk.prove(1 << 16).unwrap().to_bytes();

        for fold_steps in 0..=6usize {
            let level = 10 + fold_steps;
            let nodes = gpu
                .compute_vrf_cached_level(&seed, 0, 2, fold_steps)
                .unwrap();
            assert_eq!(nodes.len(), 2);

            // Proof layout: 40-byte secret followed by 32 x 40-byte siblings bottom-up.
            // Sibling of slot 0 at `level` is node `(level, 1)`.
            let cpu_node1 = &proof_zero[(level + 1) * 40..(level + 2) * 40];
            assert_eq!(
                nodes[1].as_slice(),
                cpu_node1,
                "node 1 mismatch at fold_steps={fold_steps} (level={level})"
            );

            if fold_steps == 6 {
                // Sibling of slot 2^16 at level 16 is node `(16, 0)`.
                let cpu_node0 = &proof_high[(level + 1) * 40..(level + 2) * 40];
                assert_eq!(
                    nodes[0].as_slice(),
                    cpu_node0,
                    "node 0 mismatch at fold_steps=6 (level=16)"
                );
            }
        }
    }

    #[test]
    fn slice_claimer_partitions_disjointly_and_aborts_cleanly() {
        let mut buf = vec![0usize; 1_000];
        let claimer = super::SliceClaimer::new(&mut buf, 4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                let c = &claimer;
                s.spawn(move || {
                    while let Some((off, dst)) = c.claim_cpu(3) {
                        for (k, slot) in dst.iter_mut().enumerate() {
                            assert_eq!(*slot, 0, "duplicate claim at {}", off + k);
                            *slot = off + k + 1;
                        }
                        c.record_cpu_sample(dst.len(), 3_000_000);
                    }
                });
            }
            while let Some((off, dst)) = claimer.claim_gpu(128, 16, 0) {
                for (k, slot) in dst.iter_mut().enumerate() {
                    assert_eq!(*slot, 0, "duplicate claim at {}", off + k);
                    *slot = off + k + 1;
                }
                claimer.record_gpu_sample(dst.len(), 500_000);
            }
        });
        for (i, &val) in buf.iter().enumerate() {
            assert_eq!(val, i + 1, "missing or corrupted element at {i}");
        }

        // Aborting prevents any further claims.
        let mut buf2 = vec![0usize; 32];
        let claimer2 = super::SliceClaimer::new(&mut buf2, 2);
        claimer2.abort();
        assert!(claimer2.claim_cpu(1).is_none());
        assert!(claimer2.claim_gpu(16, 4, 0).is_none());
    }
}
