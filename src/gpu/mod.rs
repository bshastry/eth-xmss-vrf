//! Cross-platform GPU key generation via `wgpu` (Vulkan, Metal, DX12) for both leanXMSS and
//! leanVRF.
//!
//! One reusable [`GpuKeygen`] context compiles both compute pipelines once and executes bounded
//! GPU submissions so individual dispatches stay well below OS GPU watchdog timeouts.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, mpsc};

use zeroize::Zeroizing;

use crate::vrf::VALUE_LEN as VRF_VALUE_LEN;
use crate::{Error, Seed};

/// Maximum XMSS level-10 subtrees dispatched in one GPU submission (`2,048 * 1,024 = 2^21`
/// leaves, `8,192` level-8 workgroups, ~558M Keccak permutations). Kept bounded so each
/// submission finishes well below OS display-GPU 2 s TDR watchdogs.
const MAX_XMSS_BATCH_NODES: u32 = 2048;

/// Maximum VRF level-10 subtrees (secret batches) dispatched in one GPU submission
/// (`262,144 * 1,024 = 2^28` slots, ~616M Keccak permutations = 4,096 level-16 cached nodes).
/// Kept well below the 65,535 workgroup limit and short enough to avoid OS GPU watchdog timeouts.
const MAX_VRF_BATCH_SUBTREES: u32 = 262_144;

/// Level-10 subtrees (1,024-slot batches) computed per VRF workgroup (`128` threads x 1 subtree).
const VRF_SUBTREES_PER_WG: u32 = 128;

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
        self.check_device_error()?;
        let batch_cap = count.min(MAX_XMSS_BATCH_NODES as usize);
        let out_buf_bytes = (batch_cap * N) as u64;
        // 4 level-8 nodes per level-10 node, each stored bit-interleaved as 6 u32s (24 B).
        let level8_buf_bytes = (batch_cap * 4 * 24) as u64;

        let make_slot = |idx: usize| {
            let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 { "eth-xmss-params-0" } else { "eth-xmss-params-1" }),
                size: XMSS_PARAMS_BYTES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let level8_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 { "eth-xmss-level8-0" } else { "eth-xmss-level8-1" }),
                size: level8_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let storage_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 { "eth-xmss-level10-0" } else { "eth-xmss-level10-1" }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 { "eth-xmss-readback-0" } else { "eth-xmss-readback-1" }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let pass1_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if idx == 0 { "eth-xmss-pass1-bg-0" } else { "eth-xmss-pass1-bg-1" }),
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
                label: Some(if idx == 0 { "eth-xmss-pass2-bg0-0" } else { "eth-xmss-pass2-bg0-1" }),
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
                label: Some(if idx == 0 { "eth-xmss-pass2-bg1-0" } else { "eth-xmss-pass2-bg1-1" }),
                layout: &self.xmss_level8_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: level8_buf.as_entire_binding(),
                }],
            });
            (params_buf, storage_buf, readback_buf, pass1_bg, pass2_bg0, pass2_bg1)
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

        let mut cached = Vec::with_capacity(count);
        let mut pending: Option<(usize, u64, Option<wgpu::SubmissionIndex>)> = None;
        let mut base = 0usize;
        let mut slot_idx = 0usize;

        while base < count {
            let batch = (count - base).min(batch_cap);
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
            if let Some((prev_slot, prev_bytes, prev_sub)) =
                pending.replace((slot_idx, copy_bytes, submission))
            {
                self.readback_chunks(&slots[prev_slot].2, prev_bytes, prev_sub, &mut cached)?;
            }

            base += batch;
            slot_idx ^= 1;
        }

        if let Some((prev_slot, prev_bytes, prev_sub)) = pending {
            self.readback_chunks(&slots[prev_slot].2, prev_bytes, prev_sub, &mut cached)?;
        }

        Ok(cached)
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
        self.check_device_error()?;
        let max_nodes_per_batch = (MAX_VRF_BATCH_SUBTREES as usize) >> fold_steps;
        let batch_cap = count.min(max_nodes_per_batch);
        let out_buf_bytes = (batch_cap * VRF_VALUE_LEN) as u64;
        let nodes_per_wg = VRF_SUBTREES_PER_WG >> fold_steps;

        let make_slot = |idx: usize| {
            let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 { "eth-vrf-params-0" } else { "eth-vrf-params-1" }),
                size: VRF_PARAMS_BYTES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let storage_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 { "eth-vrf-cached-0" } else { "eth-vrf-cached-1" }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if idx == 0 { "eth-vrf-readback-0" } else { "eth-vrf-readback-1" }),
                size: out_buf_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(if idx == 0 { "eth-vrf-keygen-bg-0" } else { "eth-vrf-keygen-bg-1" }),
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

        let mut cached = Vec::with_capacity(count);
        let mut pending: Option<(usize, u64, Option<wgpu::SubmissionIndex>)> = None;
        let mut offset = 0usize;
        let mut slot_idx = 0usize;

        while offset < count {
            let batch_nodes = (count - offset).min(batch_cap);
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
            if let Some((prev_slot, prev_bytes, prev_sub)) = pending.replace((slot_idx, copy_bytes, submission)) {
                self.readback_chunks(&slots[prev_slot].2, prev_bytes, prev_sub, &mut cached)?;
            }

            offset += batch_nodes;
            slot_idx ^= 1;
        }

        if let Some((prev_slot, prev_bytes, prev_sub)) = pending {
            self.readback_chunks(&slots[prev_slot].2, prev_bytes, prev_sub, &mut cached)?;
        }

        Ok(cached)
    }

    fn readback_chunks<const N: usize>(
        &self,
        readback_buf: &wgpu::Buffer,
        copy_bytes: u64,
        submission: Option<wgpu::SubmissionIndex>,
        out: &mut Vec<[u8; N]>,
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
            for chunk in mapped.as_chunks::<N>().0 {
                out.push(*chunk);
            }
        }
        readback_buf.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::GpuKeygen;
    use crate::{Error, SEED_LEN, vrf, xmss};

    #[test]
    fn xmss_gpu_keygen_matches_cpu_bit_for_bit() {
        let gpu = GpuKeygen::new().expect("GPU adapter");
        let seed = [0x3au8; SEED_LEN];
        let message = [0x42u8; 40];

        for b in [4u32, 10, 11, 12, 14] {
            let cpu_sk = xmss::SecretKey::from_seed(&seed, b).unwrap();
            let gpu_sk = xmss::SecretKey::from_seed_gpu(&gpu, &seed, b).unwrap();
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
    fn vrf_gpu_keygen_matches_cpu_bit_for_bit() {
        let gpu = GpuKeygen::new().expect("GPU adapter");
        let seed = [0x5cu8; SEED_LEN];

        // Empty range must return InvalidVrfRange.
        assert_eq!(
            vrf::SecretKey::from_seed_gpu(&gpu, &seed, core::ops::RangeInclusive::new(10, 5))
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
            let gpu_sk = vrf::SecretKey::from_seed_gpu(&gpu, &seed, slots.clone()).unwrap();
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
    fn vrf_gpu_fold_steps_zero_through_six_match_cpu() {
        let gpu = GpuKeygen::new().expect("GPU adapter");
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
}
