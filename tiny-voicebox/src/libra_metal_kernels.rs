//! Custom fused Apple Silicon Metal kernels for Libra-TTS (`libra_gpu.rs`).

use std::sync::Arc;

use anyhow::{anyhow, Result};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Device, InplaceOp3, Layout, MetalStorage,
    Shape, Tensor,
};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use candle_nn::ops::sdpa as metal_sdpa;
use objc2_metal::MTLSize;

const LIBRA_FUSED_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void snake_f16(
    device const half* x [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* ib [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint idx = gid.y * C + c;
    float xf = float(x[idx]);
    float s = sin(xf * a[c]);
    y[idx] = half(xf + s * s * ib[c]);
}

kernel void add_bias_f16(
    device const half* x [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant uint& C [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint idx = gid.y * C + c;
    y[idx] = x[idx] + b[c];
}

kernel void add_bias_res_f16(
    device const half* x [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device const half* res [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint idx = gid.y * C + c;
    y[idx] = x[idx] + b[c] + res[idx];
}

kernel void im2col_k7_f16(
    device const half* xp [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant uint& C [[buffer(2)]],
    constant uint& dil [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint dst_base = t * (7u * C) + c;
    for (uint j = 0; j < 7u; ++j) {
        col[dst_base + j * C] = xp[(t + j * dil) * C + c];
    }
}

kernel void silu_mul_f32(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    float gv = g[tid];
    y[tid] = (gv / (1.0f + exp(-gv))) * u[tid];
}

// Single-simdgroup-per-head fused RMSNorm + half-split RoPE for T=1, head_dim=128, F32.
// Zero threadgroup barriers; replaces rms_norm + rope (2 kernels -> 1).
kernel void rmsnorm_rope_128_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* cos_sin [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_simdgroup]]
) {
    uint base = head * 128u;
    uint i0 = tid;
    uint i1 = tid + 32u;
    uint i2 = tid + 64u;
    uint i3 = tid + 96u;

    float x0 = x[base + i0];
    float x1 = x[base + i1];
    float x2 = x[base + i2];
    float x3 = x[base + i3];

    float ss = simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    float inv = rsqrt(ss * (1.0f / 128.0f) + eps);

    float n0 = x0 * inv * w[i0];
    float n1 = x1 * inv * w[i1];
    float n2 = x2 * inv * w[i2];
    float n3 = x3 * inv * w[i3];

    float c0 = cos_sin[i0];
    float s0 = cos_sin[64u + i0];
    float c1 = cos_sin[i1];
    float s1 = cos_sin[64u + i1];

    y[base + i0] = n0 * c0 - n2 * s0;
    y[base + i2] = n0 * s0 + n2 * c0;
    y[base + i1] = n1 * c1 - n3 * s1;
    y[base + i3] = n1 * s1 + n3 * c1;
}

// Single-dispatch exact top-k + Gumbel argmax on [vocab] F32 logits (vocab <= 4096).
// 1 threadgroup of 256 threads (8 simdgroups x 32 lanes) -> replaces 12 kernels + 2 bitonic sorts!
kernel void topk_gumbel_f32(
    device const float* logits [[buffer(0)]],
    device const float* noise [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    constant uint& top_k [[buffer(4)]],
    constant float& inv_t [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    float vals[16];
    uint idxs[16];
    uint count = 0u;
    uint use_topk = (top_k > 0u && top_k < vocab) ? 1u : 0u;
    uint iters = (use_topk != 0u) ? top_k : 1u;

    for (uint i = tid; i < vocab; i += 256u) {
        float v = logits[i] * inv_t;
        if (use_topk == 0u) {
            v += noise[i];
        }
        vals[count] = v;
        idxs[count] = i;
        count++;
    }

    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    threadgroup uint win_idx;

    float best_score = -INFINITY;
    uint best_code = 0u;

    for (uint it = 0u; it < iters; ++it) {
        float lv = -INFINITY;
        uint li = 0xFFFFFFFFu;
        for (uint j = 0u; j < count; ++j) {
            if (vals[j] > lv) {
                lv = vals[j];
                li = idxs[j];
            }
        }
        float sm = simd_max(lv);
        uint cand_i = (lv == sm) ? li : 0xFFFFFFFFu;
        uint best_sg_i = simd_min(cand_i);
        if (tiisg == 0u) {
            sg_val[sgitg] = sm;
            sg_idx[sgitg] = best_sg_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                float sv = sg_val[s];
                uint si = sg_idx[s];
                if (sv > bv || (sv == bv && si < bi)) {
                    bv = sv;
                    bi = si;
                }
            }
            win_idx = bi;
            float sc = (use_topk != 0u) ? (bv + noise[bi]) : bv;
            if (sc > best_score || (sc == best_score && bi < best_code)) {
                best_score = sc;
                best_code = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint w = win_idx;
        for (uint j = 0u; j < count; ++j) {
            if (idxs[j] == w) {
                vals[j] = -INFINITY;
            }
        }
    }

    if (tid == 0u) {
        out_idx[0] = best_code;
    }
}
"#;

#[derive(Clone)]
pub(crate) struct MetalKernels {
    snake_f16: Arc<ComputePipeline>,
    add_bias_f16: Arc<ComputePipeline>,
    add_bias_res_f16: Arc<ComputePipeline>,
    im2col_k7_f16: Arc<ComputePipeline>,
    silu_mul_f32: Arc<ComputePipeline>,
    rmsnorm_rope_128_f32: Arc<ComputePipeline>,
    topk_gumbel_f32: Arc<ComputePipeline>,
}

impl MetalKernels {
    pub(crate) fn compile(dev: &Device) -> Result<Self> {
        let mdev = dev.as_metal_device()?;
        let lib = mdev
            .device()
            .new_library_with_source(LIBRA_FUSED_MSL, None)
            .map_err(|e| anyhow!("Failed to compile fused Metal shaders: {e}"))?;
        let make = |name: &str| -> Result<Arc<ComputePipeline>> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| anyhow!("Missing Metal function '{name}': {e}"))?;
            let p = mdev
                .device()
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!("Failed to build pipeline '{name}': {e}"))?;
            Ok(Arc::new(p))
        };
        Ok(Self {
            snake_f16: make("snake_f16")?,
            add_bias_f16: make("add_bias_f16")?,
            add_bias_res_f16: make("add_bias_res_f16")?,
            im2col_k7_f16: make("im2col_k7_f16")?,
            silu_mul_f32: make("silu_mul_f32")?,
            rmsnorm_rope_128_f32: make("rmsnorm_rope_128_f32")?,
            topk_gumbel_f32: make("topk_gumbel_f32")?,
        })
    }

    pub(crate) fn snake_f16(&self, x: &Tensor, a: &Tensor, ib: &Tensor) -> Result<Tensor> {
        Ok(x.apply_op3_no_bwd(
            a,
            ib,
            &SnakeF16Op {
                pipeline: self.snake_f16.clone(),
            },
        )?)
    }

    pub(crate) fn add_bias_f16(&self, x: &Tensor, b: &Tensor) -> Result<Tensor> {
        Ok(x.apply_op2_no_bwd(
            b,
            &AddBiasF16Op {
                pipeline: self.add_bias_f16.clone(),
            },
        )?)
    }

    pub(crate) fn add_bias_res_f16(
        &self,
        x: &Tensor,
        b: &Tensor,
        res: &Tensor,
    ) -> Result<Tensor> {
        Ok(x.apply_op3_no_bwd(
            b,
            res,
            &AddBiasResF16Op {
                pipeline: self.add_bias_res_f16.clone(),
            },
        )?)
    }

    pub(crate) fn im2col_k7_f16(
        &self,
        xp: &Tensor,
        t_len: usize,
        dilation: usize,
    ) -> Result<Tensor> {
        Ok(xp.apply_op1_no_bwd(&Im2ColK7F16Op {
            pipeline: self.im2col_k7_f16.clone(),
            t_len,
            dilation,
        })?)
    }

    pub(crate) fn silu_mul_f32(&self, g: &Tensor, u: &Tensor) -> Result<Tensor> {
        Ok(g.apply_op2_no_bwd(
            u,
            &SiluMulF32Op {
                pipeline: self.silu_mul_f32.clone(),
            },
        )?)
    }

    pub(crate) fn rmsnorm_rope_128_f32(
        &self,
        x: &Tensor,
        w: &Tensor,
        cs_row: &Tensor,
        n_heads: usize,
        eps: f32,
    ) -> Result<Tensor> {
        Ok(x.apply_op3_no_bwd(
            w,
            cs_row,
            &RmsNormRope128F32Op {
                pipeline: self.rmsnorm_rope_128_f32.clone(),
                n_heads,
                eps,
            },
        )?)
    }

    pub(crate) fn topk_gumbel_f32_inplace(
        &self,
        dst_slot: &Tensor,
        logits: &Tensor,
        noise: &Tensor,
        top_k: usize,
        inv_t: f32,
    ) -> Result<()> {
        dst_slot.inplace_op3(
            logits,
            noise,
            &TopkGumbelF32Op {
                pipeline: self.topk_gumbel_f32.clone(),
                top_k,
                inv_t,
            },
        )?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn topk_gumbel_f32(
        &self,
        logits: &Tensor,
        noise: &Tensor,
        top_k: usize,
        inv_t: f32,
    ) -> Result<Tensor> {
        Ok(logits.apply_op2_no_bwd(
            noise,
            &TopkGumbelF32Op {
                pipeline: self.topk_gumbel_f32.clone(),
                top_k,
                inv_t,
            },
        )?)
    }

    pub(crate) fn sdpa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        do_causal: bool,
        scale: f32,
    ) -> Result<Tensor> {
        Ok(metal_sdpa(q, k, v, mask, do_causal, scale, 1.0)?)
    }
}

struct RmsNormRope128F32Op {
    pipeline: Arc<ComputePipeline>,
    n_heads: usize,
    eps: f32,
}

impl CustomOp3 for RmsNormRope128F32Op {
    fn name(&self) -> &'static str {
        "rmsnorm_rope_128_f32"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("rmsnorm_rope_128_f32 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        w: &MetalStorage,
        w_l: &Layout,
        cs: &MetalStorage,
        cs_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !w_l.is_contiguous() || !cs_l.is_contiguous() {
            candle_core::bail!("rmsnorm_rope_128_f32 requires contiguous inputs");
        }
        let el = self.n_heads * 128;
        let out_shape = Shape::from_dims(&[1, self.n_heads, 1, 128]);
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F32)
            .with_label("rmsnorm_rope_128_f32")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(x.buffer()),
            x_l.start_offset() * x.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(w.buffer()),
            w_l.start_offset() * w.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            2,
            Some(cs.buffer()),
            cs_l.start_offset() * cs.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(3, Some(&output), 0);
        ce.set_bytes(4, &self.eps);
        ce.dispatch_thread_groups(
            MTLSize {
                width: self.n_heads,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        Ok((MetalStorage::new(output, device.clone(), el, DType::F32), out_shape))
    }
}

struct SiluMulF32Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp2 for SiluMulF32Op {
    fn name(&self) -> &'static str {
        "silu_mul_f32"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("silu_mul_f32 is Metal-only")
    }

    fn metal_fwd(
        &self,
        g: &MetalStorage,
        g_l: &Layout,
        u: &MetalStorage,
        u_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !g_l.is_contiguous() || !u_l.is_contiguous() {
            candle_core::bail!("silu_mul_f32 requires contiguous inputs");
        }
        let el = g_l.shape().elem_count();
        let device = g.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F32)
            .with_label("silu_mul_f32")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(g.buffer()),
            g_l.start_offset() * g.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(u.buffer()),
            u_l.start_offset() * u.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(2, Some(&output), 0);
        let tg = self.pipeline.max_total_threads_per_threadgroup().min(256).min(el).max(1);
        ce.dispatch_threads(
            MTLSize {
                width: el,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F32),
            g_l.shape().clone(),
        ))
    }
}

struct TopkGumbelF32Op {
    pipeline: Arc<ComputePipeline>,
    top_k: usize,
    inv_t: f32,
}

impl CustomOp2 for TopkGumbelF32Op {
    fn name(&self) -> &'static str {
        "topk_gumbel_f32"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("topk_gumbel_f32 is Metal-only")
    }

    fn metal_fwd(
        &self,
        logits: &MetalStorage,
        l_l: &Layout,
        noise: &MetalStorage,
        n_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !l_l.is_contiguous() || !n_l.is_contiguous() {
            candle_core::bail!("topk_gumbel_f32 requires contiguous inputs");
        }
        let vocab = l_l.shape().dims1()?;
        if vocab > 4096 {
            candle_core::bail!("topk_gumbel_f32 supports vocab <= 4096, got {vocab}");
        }
        let device = logits.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(1, DType::U32)
            .with_label("topk_gumbel_f32")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(logits.buffer()),
            l_l.start_offset() * logits.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(noise.buffer()),
            n_l.start_offset() * noise.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(2, Some(&output), 0);
        let vocab_u32 = vocab as u32;
        let topk_u32 = self.top_k as u32;
        ce.set_bytes(3, &vocab_u32);
        ce.set_bytes(4, &topk_u32);
        ce.set_bytes(5, &self.inv_t);
        ce.dispatch_thread_groups(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), 1, DType::U32),
            Shape::from_dims(&[1]),
        ))
    }
}

fn dispatch_2d(ce: &ComputeCommandEncoder, pipeline: &ComputePipeline, width: usize, height: usize) {
    let max_tg = pipeline.max_total_threads_per_threadgroup().min(256);
    let tg_x = width.min(32).min(max_tg).max(1);
    let tg_y = (max_tg / tg_x).min(height).max(1);
    ce.dispatch_threads(
        MTLSize {
            width,
            height,
            depth: 1,
        },
        MTLSize {
            width: tg_x,
            height: tg_y,
            depth: 1,
        },
    );
}

impl InplaceOp3 for TopkGumbelF32Op {
    fn name(&self) -> &'static str {
        "topk_gumbel_f32_inplace"
    }

    fn cpu_fwd(
        &self,
        _s1: &mut CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<()> {
        candle_core::bail!("topk_gumbel_f32_inplace is Metal-only")
    }

    fn metal_fwd(
        &self,
        dst: &mut MetalStorage,
        dst_l: &Layout,
        logits: &MetalStorage,
        l_l: &Layout,
        noise: &MetalStorage,
        n_l: &Layout,
    ) -> candle_core::Result<()> {
        if !dst_l.is_contiguous() || !l_l.is_contiguous() || !n_l.is_contiguous() {
            candle_core::bail!("topk_gumbel_f32_inplace requires contiguous inputs");
        }
        let vocab = l_l.shape().dims1()?;
        if vocab > 4096 {
            candle_core::bail!("topk_gumbel_f32 supports vocab <= 4096, got {vocab}");
        }
        let device = logits.device();
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(logits.buffer()),
            l_l.start_offset() * logits.dtype().size_in_bytes(),
        );
        ce.set_input_buffer(
            1,
            Some(noise.buffer()),
            n_l.start_offset() * noise.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(
            2,
            Some(dst.buffer()),
            dst_l.start_offset() * dst.dtype().size_in_bytes(),
        );
        let vocab_u32 = vocab as u32;
        let topk_u32 = self.top_k as u32;
        ce.set_bytes(3, &vocab_u32);
        ce.set_bytes(4, &topk_u32);
        ce.set_bytes(5, &self.inv_t);
        ce.dispatch_thread_groups(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
}

struct SnakeF16Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp3 for SnakeF16Op {
    fn name(&self) -> &'static str {
        "snake_f16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("snake_f16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        a: &MetalStorage,
        a_l: &Layout,
        ib: &MetalStorage,
        ib_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !a_l.is_contiguous() || !ib_l.is_contiguous() {
            candle_core::bail!("snake_f16 requires contiguous inputs");
        }
        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("snake_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * x.dtype().size_in_bytes());
        ce.set_input_buffer(1, Some(a.buffer()), a_l.start_offset() * a.dtype().size_in_bytes());
        ce.set_input_buffer(2, Some(ib.buffer()), ib_l.start_offset() * ib.dtype().size_in_bytes());
        ce.set_output_buffer(3, Some(&output), 0);
        let c_u32 = c as u32;
        ce.set_bytes(4, &c_u32);
        dispatch_2d(ce, &self.pipeline, c, t);
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F16),
            x_l.shape().clone(),
        ))
    }
}

struct AddBiasF16Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp2 for AddBiasF16Op {
    fn name(&self) -> &'static str {
        "add_bias_f16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("add_bias_f16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        b: &MetalStorage,
        b_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !b_l.is_contiguous() {
            candle_core::bail!("add_bias_f16 requires contiguous inputs");
        }
        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("add_bias_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * x.dtype().size_in_bytes());
        ce.set_input_buffer(1, Some(b.buffer()), b_l.start_offset() * b.dtype().size_in_bytes());
        ce.set_output_buffer(2, Some(&output), 0);
        let c_u32 = c as u32;
        ce.set_bytes(3, &c_u32);
        dispatch_2d(ce, &self.pipeline, c, t);
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F16),
            x_l.shape().clone(),
        ))
    }
}

struct AddBiasResF16Op {
    pipeline: Arc<ComputePipeline>,
}

impl CustomOp3 for AddBiasResF16Op {
    fn name(&self) -> &'static str {
        "add_bias_res_f16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("add_bias_res_f16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_l: &Layout,
        b: &MetalStorage,
        b_l: &Layout,
        res: &MetalStorage,
        res_l: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        if !x_l.is_contiguous() || !b_l.is_contiguous() || !res_l.is_contiguous() {
            candle_core::bail!("add_bias_res_f16 requires contiguous inputs");
        }
        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let device = x.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("add_bias_res_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(0, Some(x.buffer()), x_l.start_offset() * x.dtype().size_in_bytes());
        ce.set_input_buffer(1, Some(b.buffer()), b_l.start_offset() * b.dtype().size_in_bytes());
        ce.set_input_buffer(
            2,
            Some(res.buffer()),
            res_l.start_offset() * res.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(3, Some(&output), 0);
        let c_u32 = c as u32;
        ce.set_bytes(4, &c_u32);
        dispatch_2d(ce, &self.pipeline, c, t);
        Ok((
            MetalStorage::new(output, device.clone(), el, DType::F16),
            x_l.shape().clone(),
        ))
    }
}

struct Im2ColK7F16Op {
    pipeline: Arc<ComputePipeline>,
    t_len: usize,
    dilation: usize,
}

impl CustomOp1 for Im2ColK7F16Op {
    fn name(&self) -> &'static str {
        "im2col_k7_f16"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("im2col_k7_f16 is Metal-only")
    }

    fn metal_fwd(&self, xp: &MetalStorage, xp_l: &Layout) -> candle_core::Result<(MetalStorage, Shape)> {
        if !xp_l.is_contiguous() {
            candle_core::bail!("im2col_k7_f16 requires contiguous input");
        }
        let (_t_tot, c) = xp_l.shape().dims2()?;
        let out_shape = Shape::from_dims(&[self.t_len, 7 * c]);
        let el = self.t_len * 7 * c;
        let device = xp.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(el, DType::F16)
            .with_label("im2col_k7_f16")
            .build()?;
        let encoder = device.command_encoder()?;
        let ce: &ComputeCommandEncoder = encoder.as_ref();
        ce.set_compute_pipeline_state(&self.pipeline);
        ce.set_input_buffer(
            0,
            Some(xp.buffer()),
            xp_l.start_offset() * xp.dtype().size_in_bytes(),
        );
        ce.set_output_buffer(1, Some(&output), 0);
        let c_u32 = c as u32;
        let d_u32 = self.dilation as u32;
        ce.set_bytes(2, &c_u32);
        ce.set_bytes(3, &d_u32);
        dispatch_2d(ce, &self.pipeline, c, self.t_len);
        Ok((MetalStorage::new(output, device.clone(), el, DType::F16), out_shape))
    }
}
