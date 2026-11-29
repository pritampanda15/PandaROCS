//! Hardware-Accelerated GPU Screening Engine via `wgpu` (Apple Metal / Vulkan / DirectX 12).
//!
//! Executes exact Grant & Pickup (1996) Gaussian shape + Mills-Dean pharmacophore overlap and
//! analytical SO(3) Lie-algebra rigid-body optimization across thousands of conformers in parallel
//! directly on the GPU — bringing OpenEye FastROCS-class GPU screening to workstation GPUs.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use crate::error::{PandaRocsError, Result};
use crate::gaussian::ConformerRep;
use crate::math::{quat_normalize, RigidTransform};
use crate::molecule::ColorForceField;
use crate::optimizer::{OptMode, SimilarityScores};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuAtom {
    x: f32,
    y: f32,
    z: f32,
    alpha: f32,
    amp: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuColor {
    x: f32,
    y: f32,
    z: f32,
    alpha: f32,
    weight: f32,
    ctype: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConformerHeader {
    atom_offset: u32,
    num_atoms: u32,
    color_offset: u32,
    num_colors: u32,
    self_shape: f32,
    self_color: f32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QueryParams {
    num_atoms: u32,
    num_colors: u32,
    num_conformers: u32,
    opt_mode: u32,
    refine_starts: u32,
    max_iters: u32,
    self_shape: f32,
    self_color: f32,
    color_scale: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RawGpuResult {
    shape_overlap: f32,
    color_overlap: f32,
    shape_tanimoto: f32,
    color_tanimoto: f32,
    tanimoto_combo: f32,
    qw: f32,
    qx: f32,
    qy: f32,
    qz: f32,
    tx: f32,
    ty: f32,
    tz: f32,
}

/// Summary of the detected hardware GPU adapter.
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

/// Single conformer alignment result produced on the GPU.
#[derive(Debug, Clone)]
pub struct GpuHit {
    pub conf_index: usize,
    pub scores: SimilarityScores,
    pub transform: RigidTransform,
}

/// GPU screening / benchmark execution report.
#[derive(Debug, Clone)]
pub struct GpuScreenReport {
    pub device: GpuDeviceInfo,
    pub total_conformers: usize,
    pub gpu_compute_secs: f64,
    pub total_secs: f64,
    pub compute_conformers_per_sec: f64,
    pub end_to_end_conformers_per_sec: f64,
    pub hits: Vec<GpuHit>,
}

/// Reusable GPU compute context (Metal on macOS, Vulkan on Linux, DX12 on Windows).
pub struct GpuScreener {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    pub info: GpuDeviceInfo,
}

impl GpuScreener {
    /// Probes the host for a high-performance GPU adapter (Metal / Vulkan / DX12) and compiles the WGSL shader.
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| {
            PandaRocsError::Gpu(
                "No hardware GPU adapter (Metal/Vulkan/DX12) detected on this machine".to_string(),
            )
        })?;

        let raw_info = adapter.get_info();
        let info = GpuDeviceInfo {
            name: raw_info.name.clone(),
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
        };

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("PandaROCS GPU Compute"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| PandaRocsError::Gpu(format!("GPU device init failed: {e}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PandaROCS WGSL Kernel"),
            source: wgpu::ShaderSource::Wgsl(include_str!("rocs_gpu.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("PandaROCS BGL"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("PandaROCS Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("PandaROCS Compute Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            info,
        })
    }

    /// Screens a slice of canonical `ConformerRep`s against a query on the GPU.
    ///
    /// Automatically chunks batches safely within GPU storage buffer limits and measures both
    /// pure GPU compute throughput (excluding host packing) and full end-to-end throughput.
    pub fn screen_slice(
        &self,
        query: &ConformerRep,
        conformers: &[ConformerRep],
        opt_mode: OptMode,
        cff: &ColorForceField,
        refine_starts: u32,
        max_iters: u32,
    ) -> Result<GpuScreenReport> {
        let t_total = Instant::now();
        if conformers.is_empty() {
            return Ok(GpuScreenReport {
                device: self.info.clone(),
                total_conformers: 0,
                gpu_compute_secs: 0.0,
                total_secs: 0.0,
                compute_conformers_per_sec: 0.0,
                end_to_end_conformers_per_sec: 0.0,
                hits: Vec::new(),
            });
        }

        // Pack query atoms & colors once
        let q_atoms: Vec<GpuAtom> = (0..query.num_atoms)
            .map(|i| GpuAtom {
                x: query.atom_x[i],
                y: query.atom_y[i],
                z: query.atom_z[i],
                alpha: query.atom_alpha[i],
                amp: query.atom_amp[i],
                _pad: [0.0; 3],
            })
            .collect();

        let mut q_colors: Vec<GpuColor> = (0..query.num_colors)
            .map(|i| {
                let ct = query.color_type[i] as usize;
                let type_w = cff.weights.get(ct).copied().unwrap_or(1.0);
                GpuColor {
                    x: query.color_x[i],
                    y: query.color_y[i],
                    z: query.color_z[i],
                    alpha: query.color_alpha[i],
                    weight: query.color_weight[i] * type_w,
                    ctype: ct as u32,
                    _pad: [0; 2],
                }
            })
            .collect();
        if q_colors.is_empty() {
            q_colors.push(GpuColor::zeroed());
        }

        let color_scale = if query.self_color_overlap > 1e-6 {
            query.self_shape_overlap / query.self_color_overlap
        } else {
            1.0
        };

        let q_atom_buf = self.create_buffer_init(
            "q_atoms",
            bytemuck::cast_slice(&q_atoms),
            wgpu::BufferUsages::STORAGE,
        );
        let q_color_buf = self.create_buffer_init(
            "q_colors",
            bytemuck::cast_slice(&q_colors),
            wgpu::BufferUsages::STORAGE,
        );

        // Chunk size ~ 65,536 conformers (~50 MB atom buffer) for clean memory footprint across GPUs
        const CHUNK_SIZE: usize = 65_536;
        let mut all_hits = Vec::with_capacity(conformers.len());
        let mut gpu_compute_secs = 0.0f64;

        for (chunk_idx, chunk) in conformers.chunks(CHUNK_SIZE).enumerate() {
            let base_idx = chunk_idx * CHUNK_SIZE;
            let mut headers = Vec::with_capacity(chunk.len());
            let mut f_atoms = Vec::with_capacity(chunk.len() * 24);
            let mut f_colors = Vec::with_capacity(chunk.len() * 10);

            for rep in chunk {
                let atom_offset = f_atoms.len() as u32;
                for i in 0..rep.num_atoms {
                    f_atoms.push(GpuAtom {
                        x: rep.atom_x[i],
                        y: rep.atom_y[i],
                        z: rep.atom_z[i],
                        alpha: rep.atom_alpha[i],
                        amp: rep.atom_amp[i],
                        _pad: [0.0; 3],
                    });
                }
                let color_offset = f_colors.len() as u32;
                for i in 0..rep.num_colors {
                    let ct = rep.color_type[i] as usize;
                    let type_w = cff.weights.get(ct).copied().unwrap_or(1.0);
                    f_colors.push(GpuColor {
                        x: rep.color_x[i],
                        y: rep.color_y[i],
                        z: rep.color_z[i],
                        alpha: rep.color_alpha[i],
                        weight: rep.color_weight[i] * type_w,
                        ctype: ct as u32,
                        _pad: [0; 2],
                    });
                }
                headers.push(ConformerHeader {
                    atom_offset,
                    num_atoms: rep.num_atoms as u32,
                    color_offset,
                    num_colors: rep.num_colors as u32,
                    self_shape: rep.self_shape_overlap,
                    self_color: rep.self_color_overlap,
                    _pad: [0; 2],
                });
            }
            if f_colors.is_empty() {
                f_colors.push(GpuColor::zeroed());
            }

            let params = QueryParams {
                num_atoms: query.num_atoms as u32,
                num_colors: query.num_colors as u32,
                num_conformers: chunk.len() as u32,
                opt_mode: match opt_mode {
                    OptMode::Shape => 0,
                    OptMode::Combo => 1,
                },
                refine_starts: refine_starts.clamp(1, 4),
                max_iters: max_iters.clamp(1, 40),
                self_shape: query.self_shape_overlap,
                self_color: query.self_color_overlap,
                color_scale,
                _pad: [0.0; 3],
            };

            let param_buf = self.create_buffer_init(
                "params",
                bytemuck::bytes_of(&params),
                wgpu::BufferUsages::UNIFORM,
            );
            let hdr_buf = self.create_buffer_init(
                "headers",
                bytemuck::cast_slice(&headers),
                wgpu::BufferUsages::STORAGE,
            );
            let fa_buf = self.create_buffer_init(
                "f_atoms",
                bytemuck::cast_slice(&f_atoms),
                wgpu::BufferUsages::STORAGE,
            );
            let fc_buf = self.create_buffer_init(
                "f_colors",
                bytemuck::cast_slice(&f_colors),
                wgpu::BufferUsages::STORAGE,
            );

            let res_bytes = (chunk.len() * std::mem::size_of::<RawGpuResult>()) as u64;
            let res_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("results"),
                size: res_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: res_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("PandaROCS BG"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: q_atom_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: q_color_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: hdr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: fa_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: fc_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: res_buf.as_entire_binding(),
                    },
                ],
            });

            let t_gpu = Instant::now();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("PandaROCS Dispatch"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("PandaROCS Pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                let workgroups = (chunk.len() as u32).div_ceil(64);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&res_buf, 0, &readback_buf, 0, res_bytes);
            self.queue.submit(Some(encoder.finish()));

            let slice = readback_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|e| PandaRocsError::Gpu(format!("GPU map recv failed: {e}")))?
                .map_err(|e| PandaRocsError::Gpu(format!("GPU buffer map failed: {e}")))?;
            gpu_compute_secs += t_gpu.elapsed().as_secs_f64();

            let data = slice.get_mapped_range();
            let raw_results: &[RawGpuResult] = bytemuck::cast_slice(&data);
            for (local_i, r) in raw_results.iter().enumerate() {
                let rep = &chunk[local_i];
                let q_inv_s = 1.0 / query.self_shape_overlap.max(1e-8);
                let f_inv_s = 1.0 / rep.self_shape_overlap.max(1e-8);
                let ref_tv_s = (r.shape_overlap
                    / (0.95 * query.self_shape_overlap + 0.05 * rep.self_shape_overlap).max(1e-8))
                .clamp(0.0, 1.0);
                let fit_tv_s = (r.shape_overlap
                    / (0.05 * query.self_shape_overlap + 0.95 * rep.self_shape_overlap).max(1e-8))
                .clamp(0.0, 1.0);
                let ref_tv_c = if query.self_color_overlap > 1e-6 {
                    (r.color_overlap
                        / (0.95 * query.self_color_overlap + 0.05 * rep.self_color_overlap)
                            .max(1e-8))
                    .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let fit_tv_c = if rep.self_color_overlap > 1e-6 {
                    (r.color_overlap
                        / (0.05 * query.self_color_overlap + 0.95 * rep.self_color_overlap)
                            .max(1e-8))
                    .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let _ = (q_inv_s, f_inv_s);

                let scores = SimilarityScores {
                    shape_overlap: r.shape_overlap,
                    color_overlap: r.color_overlap,
                    shape_tanimoto: r.shape_tanimoto,
                    color_tanimoto: r.color_tanimoto,
                    tanimoto_combo: r.tanimoto_combo,
                    shape_ref_tversky: ref_tv_s,
                    shape_fit_tversky: fit_tv_s,
                    color_ref_tversky: ref_tv_c,
                    color_fit_tversky: fit_tv_c,
                    ref_tversky_combo: ref_tv_s + ref_tv_c,
                    fit_tversky_combo: fit_tv_s + fit_tv_c,
                    clash_score: 0.0,
                };
                let transform = RigidTransform {
                    quat: quat_normalize([r.qw, r.qx, r.qy, r.qz]),
                    trans: [r.tx, r.ty, r.tz],
                };
                all_hits.push(GpuHit {
                    conf_index: base_idx + local_i,
                    scores,
                    transform,
                });
            }
            drop(data);
            readback_buf.unmap();
        }

        let total_secs = t_total.elapsed().as_secs_f64();
        let n = conformers.len() as f64;
        Ok(GpuScreenReport {
            device: self.info.clone(),
            total_conformers: conformers.len(),
            gpu_compute_secs,
            total_secs,
            compute_conformers_per_sec: n / gpu_compute_secs.max(1e-9),
            end_to_end_conformers_per_sec: n / total_secs.max(1e-9),
            hits: all_hits,
        })
    }

    fn create_buffer_init(
        &self,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        // Align size to 4 bytes (wgpu requirement)
        let aligned_len = contents.len().max(4).next_multiple_of(4) as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: aligned_len,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut view = buffer.slice(..).get_mapped_range_mut();
            view[..contents.len()].copy_from_slice(contents);
        }
        buffer.unmap();
        buffer
    }
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Probes whether a hardware GPU (Metal / Vulkan / DX12) is available on this machine.
pub fn probe_gpu_device() -> Option<GpuDeviceInfo> {
    GpuScreener::new().ok().map(|s| s.info)
}
