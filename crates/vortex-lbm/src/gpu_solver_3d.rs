use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use vortex_ir::{FieldSnapshot3D, SolverTelemetry};
use wgpu::util::DeviceExt;

use crate::budget::{PacingState, ProgressCallback, RunBudget};
use crate::config3d::{CaseMode3D, LbmConfig3D};
use crate::lattice3d::{feq3d, NUM_DIRS_3D};
use crate::thermal::ThermalConfig3D;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams3D {
    nx: u32,
    ny: u32,
    nz: u32,
    mode: u32,
    u_inflow: f32,
    tau: f32,
    use_les: u32,
    cs_smagorinsky: f32,
    free_slip_sides: u32,
    internal_flow: u32,
    omega_max: f32,
    trt: u32,
}

struct Thermal3DGpu {
    _params_buf: wgpu::Buffer,
    theta_buffer: wgpu::Buffer,
    theta_staging: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    g_ping: bool,
    cfg: ThermalConfig3D,
}

pub struct GpuLbmSolver3D {
    pub config: LbmConfig3D,
    pub step: u64,
    pub diverged: bool,
    backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_a_to_b: wgpu::BindGroup,
    bind_group_b_to_a: wgpu::BindGroup,
    f_a: wgpu::Buffer,
    f_b: wgpu::Buffer,
    macro_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    ping: bool,
    prev_speed: Vec<f32>,
    last_macro: Vec<[f32; 4]>,
    thermal: Option<Thermal3DGpu>,
    budget: RunBudget,
    pacing: PacingState,
    progress: Option<ProgressCallback>,
}

impl GpuLbmSolver3D {
    pub fn try_new(config: LbmConfig3D) -> Option<Self> {
        let budget = RunBudget::from_env().unwrap_or_else(|e| {
            eprintln!("vortex-lbm: ignoring invalid budget configuration: {e}");
            RunBudget::default()
        });
        Self::try_new_with_budget(config, budget)
    }

    pub fn try_new_with_budget(config: LbmConfig3D, budget: RunBudget) -> Option<Self> {
        let instance = wgpu::Instance::default();
        let power_preference = if budget.wants_low_power_adapter() {
            wgpu::PowerPreference::LowPower
        } else {
            wgpu::PowerPreference::HighPerformance
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;

        let info = adapter.get_info();
        let backend_name = if config.fp16_storage {
            format!("GPU-LBM-3D ({:?}, fp16-storage)", info.backend)
        } else {
            format!("GPU-LBM-3D ({:?})", info.backend)
        };

        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            ..Default::default()
        };

        let n_cells = (config.nx as usize) * (config.ny as usize) * (config.nz as usize);
        let f_words_per_cell = if config.fp16_storage { 10 } else { NUM_DIRS_3D };
        let f_bytes = (n_cells * f_words_per_cell * std::mem::size_of::<u32>()) as u64;
        if f_bytes > required_limits.max_storage_buffer_binding_size as u64
            || f_bytes > required_limits.max_buffer_size
        {
            return None;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vortex-lbm-3d-gpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let mut init_f = vec![0.0f32; n_cells * NUM_DIRS_3D];
        let mut last_macro = vec![[0.0f32, 0.0, 0.0, 1.0]; n_cells];
        let mut prev_speed = vec![0.0f32; n_cells];

        for idx in 0..n_cells {
            let ux = if config.mode == CaseMode3D::ExternalFlow
                && !config.initial_rest
                && !config.internal_flow
                && config.solid_mask[idx] == 0
            {
                config.u_inflow
            } else {
                0.0
            };
            last_macro[idx] = [ux, 0.0, 0.0, 1.0];
            prev_speed[idx] = ux.abs();
            for i in 0..NUM_DIRS_3D {
                init_f[i * n_cells + idx] = feq3d(i, 1.0, ux, 0.0, 0.0);
            }
        }

        let params = GpuParams3D {
            nx: config.nx,
            ny: config.ny,
            nz: config.nz,
            mode: if config.mode == CaseMode3D::LidCavity {
                0
            } else {
                1
            },
            u_inflow: config.u_inflow,
            tau: config.tau,
            use_les: config.les_model,
            cs_smagorinsky: config.cs_smagorinsky,
            free_slip_sides: if config.quarter_symmetry {
                3
            } else if config.open_sides {
                2
            } else if config.free_slip_sides {
                1
            } else {
                0
            },
            internal_flow: if config.internal_flow { 1 } else { 0 },
            omega_max: config.omega_max,
            trt: if config.trt { 1 } else { 0 },
        };

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm3d-params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let packed_init_f: Vec<u32> = if config.fp16_storage {
            Self::pack_f_fp16(&init_f, n_cells)
        } else {
            Vec::new()
        };
        let init_bytes: &[u8] = if config.fp16_storage {
            bytemuck::cast_slice(&packed_init_f)
        } else {
            bytemuck::cast_slice(&init_f)
        };

        let f_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm3d-f-a"),
            contents: init_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let f_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm3d-f-b"),
            contents: init_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let solid_u32: Vec<u32> = config.solid_mask.iter().map(|&b| b as u32).collect();
        let solid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm3d-solid"),
            contents: bytemuck::cast_slice(&solid_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bouzidi_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm3d-bouzidi-q"),
            contents: bytemuck::cast_slice(&config.bouzidi_q),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let macro_size = (n_cells * std::mem::size_of::<[f32; 4]>()) as u64;
        let macro_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm3d-macro"),
            contents: bytemuck::cast_slice(&last_macro),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lbm3d-macro-staging"),
            size: macro_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if config.fp16_storage {
                "d3q19-reg-fp16-shader"
            } else {
                "d3q19-reg-shader"
            }),
            source: wgpu::ShaderSource::Wgsl(
                if config.fp16_storage {
                    include_str!("shaders/d3q19_reg_fp16.wgsl")
                } else {
                    include_str!("shaders/d3q19_reg.wgsl")
                }
                .into(),
            ),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lbm3d-bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lbm3d-pipeline-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lbm3d-compute-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_bg = |label, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: solid_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: macro_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: bouzidi_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let bind_group_a_to_b = make_bg("bg3d-a-to-b", &f_a, &f_b);
        let bind_group_b_to_a = make_bg("bg3d-b-to-a", &f_b, &f_a);

        let thermal = if let Some(tc) = config.thermal.clone() {
            let g_init = vec![0.0f32; n_cells * 7];
            let g_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("thermal3d-g-a"),
                contents: bytemuck::cast_slice(&g_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let g_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("thermal3d-g-b"),
                contents: bytemuck::cast_slice(&g_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let theta_zero = vec![0.0f32; n_cells];
            let theta_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("thermal3d-theta"),
                contents: bytemuck::cast_slice(&theta_zero),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let theta_staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("thermal3d-theta-staging"),
                size: (n_cells * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            #[repr(C)]
            #[derive(Clone, Copy, Pod, Zeroable)]
            struct ThermalParams3D {
                nx: u32,
                ny: u32,
                nz: u32,
                wall_fixed: u32,
                forced_inlet: u32,
                _pad0: u32,
                _pad1: u32,
                _pad2: u32,
                tau_t: f32,
                u_inflow: f32,
                theta_wall: f32,
                theta_inlet: f32,
            }
            let tp = ThermalParams3D {
                nx: tc.nx,
                ny: tc.ny,
                nz: tc.nz,
                wall_fixed: tc.wall_fixed as u32,
                forced_inlet: 1,
                _pad0: if config.open_sides { 1 } else { 0 },
                _pad1: 0,
                _pad2: 0,
                tau_t: tc.tau_t,
                u_inflow: tc.u_inflow,
                theta_wall: tc.theta_wall,
                theta_inlet: tc.theta_inlet,
            };
            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("thermal3d-params"),
                contents: bytemuck::bytes_of(&tp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("d3q7-thermal-shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/d3q7_thermal.wgsl").into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("thermal3d-bgl"),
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
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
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
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("thermal3d-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("thermal3d-pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let make_bg_t = |label, gi: &wgpu::Buffer, go: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: macro_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: gi.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: go.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: solid_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: theta_buffer.as_entire_binding(),
                        },
                    ],
                })
            };
            let bg_a_to_b = make_bg_t("thermal3d-a-to-b", &g_a, &g_b);
            let bg_b_to_a = make_bg_t("thermal3d-b-to-a", &g_b, &g_a);
            Some(Thermal3DGpu {
                _params_buf: params_buf,
                theta_buffer,
                theta_staging,
                pipeline,
                bg_a_to_b,
                bg_b_to_a,
                g_ping: true,
                cfg: tc,
            })
        } else {
            None
        };

        let pacing = PacingState::new(budget.duty(), budget.batch_target_ms());
        Some(Self {
            config,
            step: 0,
            diverged: false,
            backend_name,
            device,
            queue,
            pipeline,
            bind_group_a_to_b,
            bind_group_b_to_a,
            f_a,
            f_b,
            macro_buffer,
            staging_buffer,
            ping: true,
            prev_speed,
            last_macro,
            thermal,
            budget,
            pacing,
            progress: None,
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_name
    }

    /// Replace the run budget. Resets the measured batch size.
    pub fn set_budget(&mut self, budget: RunBudget) {
        self.pacing = PacingState::new(budget.duty(), budget.batch_target_ms());
        self.budget = budget;
    }

    pub fn budget(&self) -> &RunBudget {
        &self.budget
    }

    pub fn cancel_token(&self) -> Arc<AtomicBool> {
        self.budget.cancel.clone()
    }

    pub fn request_cancel(&self) {
        self.budget.cancel.store(true, Ordering::Relaxed);
    }

    pub fn clear_cancel(&self) {
        self.budget.cancel.store(false, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.budget.cancel.load(Ordering::Relaxed)
    }

    /// Called once per completed GPU batch with the absolute step count.
    pub fn set_progress(&mut self, callback: ProgressCallback) {
        self.progress = Some(callback);
    }

    /// Execute `n_steps` batched WGSL compute passes without performing a host macro readback.
    pub fn step_compute_only(&mut self, n_steps: u32) -> u64 {
        if self.diverged {
            return self.step;
        }

        let wg_x = self.config.nx.div_ceil(4);
        let wg_y = self.config.ny.div_ceil(4);
        let wg_z = self.config.nz.div_ceil(4);

        let mut remaining_passes = n_steps;
        while remaining_passes > 0 {
            if self.cancelled() {
                break;
            }
            let batch_passes = self.pacing.passes_for_next_batch(remaining_passes);
            let t0 = Instant::now();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("lbm3d-step-encoder"),
                });
            for _ in 0..batch_passes {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lbm3d-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                if self.ping {
                    pass.set_bind_group(0, &self.bind_group_a_to_b, &[]);
                } else {
                    pass.set_bind_group(0, &self.bind_group_b_to_a, &[]);
                }
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                drop(pass);
                if let Some(th) = self.thermal.as_mut() {
                    let mut tpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("thermal3d-pass"),
                        timestamp_writes: None,
                    });
                    tpass.set_pipeline(&th.pipeline);
                    if th.g_ping {
                        tpass.set_bind_group(0, &th.bg_a_to_b, &[]);
                    } else {
                        tpass.set_bind_group(0, &th.bg_b_to_a, &[]);
                    }
                    tpass.dispatch_workgroups(wg_x, wg_y, wg_z);
                    th.g_ping = !th.g_ping;
                }
                self.ping = !self.ping;
                self.step += 1;
            }
            self.queue.submit(Some(encoder.finish()));
            self.device.poll(wgpu::Maintain::Wait);
            self.pacing.observe(t0.elapsed(), batch_passes);
            if let Some(cb) = &self.progress {
                cb(self.step);
            }
            remaining_passes -= batch_passes;
            if self.cancelled() {
                break;
            }
            self.pacing.sleep_pending(&self.budget.cancel);
        }
        self.step
    }

    /// Read back macro buffer and compute telemetry (optionally extracting surface forces).
    pub fn readback_telemetry(&mut self, extract_forces: bool) -> SolverTelemetry {
        if self.diverged {
            return SolverTelemetry {
                step: self.step,
                max_speed: 0.0,
                residual: 0.0,
                cd: 0.0,
                cl: 0.0,
                diverged: true,
                backend: self.backend_name.clone(),
            };
        }

        let macro_bytes = (self.last_macro.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lbm3d-read-encoder"),
            });
        encoder.copy_buffer_to_buffer(&self.macro_buffer, 0, &self.staging_buffer, 0, macro_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        if matches!(rx.recv(), Ok(Ok(()))) {
            let view = slice.get_mapped_range();
            let data: &[[f32; 4]] = bytemuck::cast_slice(&view);
            self.last_macro.copy_from_slice(data);
            drop(view);
            self.staging_buffer.unmap();
        }

        let mut max_speed = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut norm_sq = 0.0f64;

        for (idx, m) in self.last_macro.iter().enumerate() {
            let spd = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
            if !spd.is_finite() || spd > 0.6 {
                self.diverged = true;
            }
            if spd > max_speed {
                max_speed = spd;
            }
            let d = (spd - self.prev_speed[idx]) as f64;
            diff_sq += d * d;
            norm_sq += (spd as f64) * (spd as f64);
            self.prev_speed[idx] = spd;
        }

        let residual = if norm_sq > 1e-12 {
            (diff_sq / norm_sq).sqrt() as f32
        } else {
            0.0
        };

        let (cd, cl) = if extract_forces
            && self.config.mode == CaseMode3D::ExternalFlow
            && self.config.thermal.is_none()
        {
            let snap = self.snapshot_3d();
            let surf = crate::surface3d::extract_surface_3d(
                &snap,
                self.config.nx as f64,
                self.config.ny as f64,
                self.config.nz as f64,
                self.config.u_inflow,
                self.config.ref_area,
            );
            (surf.cd, surf.cl)
        } else {
            (0.0, 0.0)
        };

        SolverTelemetry {
            step: self.step,
            max_speed,
            residual,
            cd,
            cl,
            diverged: self.diverged,
            backend: self.backend_name.clone(),
        }
    }

    pub fn step(&mut self, n_steps: u32) -> SolverTelemetry {
        self.step_compute_only(n_steps);
        self.readback_telemetry(true)
    }

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7fffff;
        if exp == 255 {
            if mant == 0 {
                return sign | 0x7c00;
            }
            return sign | 0x7e00 | ((mant >> 13) as u16);
        }
        let exp16 = exp - 127 + 15;
        if exp16 >= 31 {
            return sign | 0x7c00;
        }
        if exp16 <= 0 {
            if exp16 < -10 {
                return sign;
            }
            let m = mant | 0x800000;
            let shift = (14 - exp16) as u32;
            let round = (m >> (shift - 1)) & 1;
            return sign | (((m >> shift) + round) as u16);
        }
        let round = (mant >> 12) & 1;
        let h_mant = ((mant >> 13) + round) as u16;
        if h_mant >= 0x400 {
            return sign | (((exp16 + 1) as u16) << 10);
        }
        sign | ((exp16 as u16) << 10) | h_mant
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x3ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut e = 127i32 - 14;
                let mut m = mant;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                sign | ((e as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7f800000 | (mant << 13)
        } else {
            sign | ((exp + 127 - 15) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    fn pack_f_fp16(f: &[f32], n_cells: usize) -> Vec<u32> {
        let mut out = vec![0u32; n_cells * 10];
        for p in 0..9 {
            let d0 = 2 * p;
            let d1 = d0 + 1;
            for c in 0..n_cells {
                let lo = Self::f32_to_f16(f[d0 * n_cells + c]) as u32;
                let hi = Self::f32_to_f16(f[d1 * n_cells + c]) as u32;
                out[p * n_cells + c] = lo | (hi << 16);
            }
        }
        for c in 0..n_cells {
            let lo = Self::f32_to_f16(f[18 * n_cells + c]) as u32;
            out[9 * n_cells + c] = lo;
        }
        out
    }

    fn unpack_f_fp16(packed: &[u32], n_cells: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_cells * NUM_DIRS_3D];
        for p in 0..9 {
            let d0 = 2 * p;
            let d1 = d0 + 1;
            for c in 0..n_cells {
                let w = packed[p * n_cells + c];
                out[d0 * n_cells + c] = Self::f16_to_f32((w & 0xffff) as u16);
                out[d1 * n_cells + c] = Self::f16_to_f32((w >> 16) as u16);
            }
        }
        for c in 0..n_cells {
            let w = packed[9 * n_cells + c];
            out[18 * n_cells + c] = Self::f16_to_f32((w & 0xffff) as u16);
        }
        out
    }

    pub fn export_checkpoint(&mut self) -> Result<crate::cpu_solver_3d::CheckpointState3D, String> {
        let n_cells =
            (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        let f_len = n_cells * NUM_DIRS_3D;
        let f_bytes = if self.config.fp16_storage {
            (n_cells * 10 * std::mem::size_of::<u32>()) as u64
        } else {
            (f_len * std::mem::size_of::<f32>()) as u64
        };
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lbm3d-ckpt-staging"),
            size: f_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let active_buf = if self.ping { &self.f_a } else { &self.f_b };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lbm3d-ckpt-read"),
            });
        encoder.copy_buffer_to_buffer(active_buf, 0, &staging, 0, f_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let f = if matches!(rx.recv(), Ok(Ok(()))) {
            let view = slice.get_mapped_range();
            let unpacked = if self.config.fp16_storage {
                let packed: &[u32] = bytemuck::cast_slice(&view);
                Self::unpack_f_fp16(packed, n_cells)
            } else {
                let data: &[f32] = bytemuck::cast_slice(&view);
                data.to_vec()
            };
            drop(view);
            staging.unmap();
            unpacked
        } else {
            return Err("failed to map GPU checkpoint staging buffer".to_string());
        };
        Ok(crate::cpu_solver_3d::CheckpointState3D {
            step: self.step,
            f,
            prev_speed: self.prev_speed.clone(),
            diverged: self.diverged,
        })
    }

    pub fn restore_checkpoint(
        &mut self,
        state: &crate::cpu_solver_3d::CheckpointState3D,
    ) -> Result<(), String> {
        let n_cells =
            (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        if state.f.len() != n_cells * NUM_DIRS_3D || state.prev_speed.len() != n_cells {
            return Err("3D GPU LBM checkpoint buffer length mismatch".to_string());
        }
        let packed_buf: Vec<u32>;
        let bytes: &[u8] = if self.config.fp16_storage {
            packed_buf = Self::pack_f_fp16(&state.f, n_cells);
            bytemuck::cast_slice(&packed_buf)
        } else {
            bytemuck::cast_slice(&state.f)
        };
        self.queue.write_buffer(&self.f_a, 0, bytes);
        self.queue.write_buffer(&self.f_b, 0, bytes);
        self.device.poll(wgpu::Maintain::Wait);
        self.ping = true;
        self.step = state.step;
        self.prev_speed.copy_from_slice(&state.prev_speed);
        self.diverged = state.diverged;
        Ok(())
    }

    pub fn read_temperature(&mut self) -> Option<Vec<f32>> {
        let th = self.thermal.as_mut()?;
        let n = (th.cfg.nx as usize) * (th.cfg.ny as usize) * (th.cfg.nz as usize);
        let bytes = (n * std::mem::size_of::<f32>()) as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("thermal3d-read-encoder"),
            });
        encoder.copy_buffer_to_buffer(&th.theta_buffer, 0, &th.theta_staging, 0, bytes);
        self.queue.submit(Some(encoder.finish()));
        let slice = th.theta_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        if matches!(rx.recv(), Ok(Ok(()))) {
            let view = slice.get_mapped_range();
            let data: &[f32] = bytemuck::cast_slice(&view);
            let out = data.to_vec();
            drop(view);
            th.theta_staging.unmap();
            Some(out)
        } else {
            None
        }
    }

    pub fn total_mass(&self) -> f64 {
        self.last_macro
            .iter()
            .enumerate()
            .filter(|(idx, _)| self.config.solid_mask[*idx] == 0)
            .map(|(_, m)| m[3] as f64)
            .sum()
    }

    pub fn snapshot_3d(&self) -> FieldSnapshot3D {
        let n = self.last_macro.len();
        let mut u = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        let mut speed = Vec::with_capacity(n);
        let mut rho = Vec::with_capacity(n);
        let mut pressure = Vec::with_capacity(n);

        for m in &self.last_macro {
            u.push(m[0]);
            v.push(m[1]);
            w.push(m[2]);
            speed.push((m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt());
            rho.push(m[3]);
            pressure.push((m[3] - 1.0) / 3.0);
        }

        FieldSnapshot3D {
            nx: self.config.nx,
            ny: self.config.ny,
            nz: self.config.nz,
            step: self.step,
            u,
            v,
            w,
            speed,
            rho,
            pressure,
            solid: self.config.solid_mask.clone(),
        }
    }
}
