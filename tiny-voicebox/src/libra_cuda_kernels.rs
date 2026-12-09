//! Custom fused NVIDIA CUDA kernels for Libra-TTS (`libra_gpu.rs`).
//!
//! Compiled at runtime via NVRTC with zero external CUDA header dependencies so it works
//! seamlessly across CUDA 11.4–13.x and Turing/Ampere/Ada/Hopper/Blackwell GPUs.

use std::sync::Arc;

use anyhow::{anyhow, Result};
use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::cudarc::driver::{
    CudaFunction, CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use candle_core::cuda_backend::{CudaDevice, CudaStorageSlice, WrapErr};
use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, DType, Device, InplaceOp3, Layout,
    Shape, Tensor,
};
use candle_nn::ops::softmax_last_dim;

const MODULE_NAME: &str = "tiny_voicebox_libra_fused";

const LIBRA_FUSED_CUDA: &str = r#"
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int bits = __float_as_uint(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((bits >> 16) | 0x0040u);
    }
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (unsigned short)(bits >> 16);
}

extern "C" __global__ void snake_f16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ a,
    const float* __restrict__ ib,
    unsigned short* __restrict__ y,
    unsigned int T,
    unsigned int C
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    unsigned int idx = t * C + c;
    float xf = f16_to_f32(x[idx]);
    float s = sinf(xf * a[c]);
    y[idx] = f32_to_f16(xf + s * s * ib[c]);
}

extern "C" __global__ void add_bias_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ b,
    unsigned short* __restrict__ y,
    unsigned int T,
    unsigned int C
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    unsigned int idx = t * C + c;
    y[idx] = f32_to_f16(f16_to_f32(x[idx]) + f16_to_f32(b[c]));
}

extern "C" __global__ void add_bias_res_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ b,
    const unsigned short* __restrict__ res,
    unsigned short* __restrict__ y,
    unsigned int T,
    unsigned int C
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    unsigned int idx = t * C + c;
    y[idx] = f32_to_f16(f16_to_f32(x[idx]) + f16_to_f32(b[c]) + f16_to_f32(res[idx]));
}

extern "C" __global__ void im2col_k7_f16(
    const unsigned short* __restrict__ xp,
    unsigned short* __restrict__ col,
    unsigned int T,
    unsigned int C,
    unsigned int dil
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    unsigned int dst_base = t * (7u * C) + c;
    #pragma unroll
    for (unsigned int j = 0; j < 7u; ++j) {
        col[dst_base + j * C] = xp[(t + j * dil) * C + c];
    }
}

extern "C" __global__ void silu_mul_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ y,
    unsigned int N
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    float gv = g[tid];
    y[tid] = (gv / (1.0f + expf(-gv))) * u[tid];
}

// Single-warp-per-head fused RMSNorm + half-split RoPE for T=1, head_dim=128, F32.
extern "C" __global__ void rmsnorm_rope_128_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ cos_sin,
    float* __restrict__ y,
    float eps
) {
    unsigned int head = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base = head * 128u;
    unsigned int i0 = tid;
    unsigned int i1 = tid + 32u;
    unsigned int i2 = tid + 64u;
    unsigned int i3 = tid + 96u;

    float x0 = x[base + i0];
    float x1 = x[base + i1];
    float x2 = x[base + i2];
    float x3 = x[base + i3];

    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, offset);
    }
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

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
// 1 block of 256 threads (8 warps x 32 lanes) -> zero CPU<->GPU sync inside the residual loop.
extern "C" __global__ void topk_gumbel_f32(
    const float* __restrict__ logits,
    const float* __restrict__ noise,
    unsigned int* __restrict__ out_idx,
    unsigned int vocab,
    unsigned int top_k,
    float inv_t
) {
    const float NEG_INF = __int_as_float(0xff800000);
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    float vals[16];
    unsigned int idxs[16];
    unsigned int count = 0u;
    unsigned int use_topk = (top_k > 0u && top_k < vocab) ? 1u : 0u;
    unsigned int iters = (use_topk != 0u) ? top_k : 1u;

    for (unsigned int i = tid; i < vocab; i += 256u) {
        float v = logits[i] * inv_t;
        if (use_topk == 0u) {
            v += noise[i];
        }
        vals[count] = v;
        idxs[count] = i;
        count++;
    }

    __shared__ float sg_val[8];
    __shared__ unsigned int sg_idx[8];
    __shared__ unsigned int win_idx;

    float best_score = NEG_INF;
    unsigned int best_code = 0u;

    for (unsigned int it = 0u; it < iters; ++it) {
        float lv = NEG_INF;
        unsigned int li = 0xFFFFFFFFu;
        for (unsigned int j = 0u; j < count; ++j) {
            if (vals[j] > lv) {
                lv = vals[j];
                li = idxs[j];
            }
        }
        float sm = lv;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, sm, offset);
            if (other > sm) sm = other;
        }
        unsigned int cand_i = (lv == sm) ? li : 0xFFFFFFFFu;
        unsigned int best_sg_i = cand_i;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            unsigned int other = __shfl_xor_sync(0xffffffffu, best_sg_i, offset);
            if (other < best_sg_i) best_sg_i = other;
        }
        if (lane == 0u) {
            sg_val[warp] = sm;
            sg_idx[warp] = best_sg_i;
        }
        __syncthreads();

        if (tid == 0u) {
            float bv = NEG_INF;
            unsigned int bi = 0xFFFFFFFFu;
            for (unsigned int s = 0u; s < 8u; ++s) {
                float sv = sg_val[s];
                unsigned int si = sg_idx[s];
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
        __syncthreads();

        unsigned int w = win_idx;
        for (unsigned int j = 0u; j < count; ++j) {
            if (idxs[j] == w) {
                vals[j] = NEG_INF;
            }
        }
    }

    if (tid == 0u) {
        out_idx[0] = best_code;
    }
}

// Single-warp-per-query-head fused strided GQA decode SDPA (q_len == 1, head_dim <= 128, % 32 == 0).
extern "C" __global__ void sdpa_decode_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    unsigned int n_kv,
    unsigned int gqa_ratio,
    unsigned int kv_len,
    unsigned int hd,
    unsigned long long k_stride_h,
    unsigned long long k_stride_t,
    unsigned long long v_stride_h,
    unsigned long long v_stride_t,
    float scale
) {
    const float NEG_INF = __int_as_float(0xff800000);
    unsigned int qh = blockIdx.x;
    unsigned int kvh = qh / gqa_ratio;
    if (kvh >= n_kv) return;
    unsigned int lane = threadIdx.x;

    const float* q_ptr = q + (unsigned long long)qh * hd;
    const float* k_base = k + (unsigned long long)kvh * k_stride_h;
    const float* v_base = v + (unsigned long long)kvh * v_stride_h;
    float* o_ptr = out + (unsigned long long)qh * hd;

    float qr[4];
    float acc[4];
    unsigned int n_chunks = hd >> 5;
    #pragma unroll
    for (unsigned int c = 0; c < 4; ++c) {
        qr[c] = (c < n_chunks) ? q_ptr[lane + c * 32u] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = NEG_INF;
    float l = 0.0f;

    for (unsigned int t = 0; t < kv_len; ++t) {
        const float* kt = k_base + (unsigned long long)t * k_stride_t;
        float dot = 0.0f;
        #pragma unroll
        for (unsigned int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                dot += qr[c] * kt[lane + c * 32u];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float score = dot * scale;
        float m_new = (score > m) ? score : m;
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        const float* vt = v_base + (unsigned long long)t * v_stride_t;
        #pragma unroll
        for (unsigned int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                acc[c] = acc[c] * alpha + p * vt[lane + c * 32u];
            }
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (unsigned int c = 0; c < 4; ++c) {
        if (c < n_chunks) {
            o_ptr[lane + c * 32u] = acc[c] * inv_l;
        }
    }
}

extern "C" __global__ void sdpa_decode_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ out,
    unsigned int n_kv,
    unsigned int gqa_ratio,
    unsigned int kv_len,
    unsigned int hd,
    unsigned long long k_stride_h,
    unsigned long long k_stride_t,
    unsigned long long v_stride_h,
    unsigned long long v_stride_t,
    float scale
) {
    const float NEG_INF = __int_as_float(0xff800000);
    unsigned int qh = blockIdx.x;
    unsigned int kvh = qh / gqa_ratio;
    if (kvh >= n_kv) return;
    unsigned int lane = threadIdx.x;

    const unsigned short* q_ptr = q + (unsigned long long)qh * hd;
    const unsigned short* k_base = k + (unsigned long long)kvh * k_stride_h;
    const unsigned short* v_base = v + (unsigned long long)kvh * v_stride_h;
    unsigned short* o_ptr = out + (unsigned long long)qh * hd;

    float qr[4];
    float acc[4];
    unsigned int n_chunks = hd >> 5;
    #pragma unroll
    for (unsigned int c = 0; c < 4; ++c) {
        qr[c] = (c < n_chunks) ? bf16_to_f32(q_ptr[lane + c * 32u]) : 0.0f;
        acc[c] = 0.0f;
    }

    float m = NEG_INF;
    float l = 0.0f;

    for (unsigned int t = 0; t < kv_len; ++t) {
        const unsigned short* kt = k_base + (unsigned long long)t * k_stride_t;
        float dot = 0.0f;
        #pragma unroll
        for (unsigned int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                dot += qr[c] * bf16_to_f32(kt[lane + c * 32u]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float score = dot * scale;
        float m_new = (score > m) ? score : m;
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        const unsigned short* vt = v_base + (unsigned long long)t * v_stride_t;
        #pragma unroll
        for (unsigned int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                acc[c] = acc[c] * alpha + p * bf16_to_f32(vt[lane + c * 32u]);
            }
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (unsigned int c = 0; c < 4; ++c) {
        if (c < n_chunks) {
            o_ptr[lane + c * 32u] = f32_to_bf16(acc[c] * inv_l);
        }
    }
}
"#;

#[inline]
fn alloc_like<T: DeviceRepr>(
    dev: &CudaDevice,
    _sample: &CudaSlice<T>,
    len: usize,
) -> candle_core::Result<CudaSlice<T>> {
    unsafe { dev.alloc::<T>(len) }
}

#[inline]
fn grid_2d(width: usize, height: usize) -> LaunchConfig {
    let bx = width.clamp(1, 32) as u32;
    let by = (256u32 / bx).min(height.max(1) as u32).max(1);
    let gx = (width as u32).div_ceil(bx).max(1);
    let gy = (height as u32).div_ceil(by).max(1);
    LaunchConfig {
        grid_dim: (gx, gy, 1),
        block_dim: (bx, by, 1),
        shared_mem_bytes: 0,
    }
}

#[derive(Clone)]
pub(crate) struct CudaKernels {
    snake_f16: Arc<CudaFunction>,
    add_bias_f16: Arc<CudaFunction>,
    add_bias_res_f16: Arc<CudaFunction>,
    im2col_k7_f16: Arc<CudaFunction>,
    silu_mul_f32: Arc<CudaFunction>,
    rmsnorm_rope_128_f32: Arc<CudaFunction>,
    topk_gumbel_f32: Arc<CudaFunction>,
    sdpa_decode_f32: Arc<CudaFunction>,
    sdpa_decode_bf16: Arc<CudaFunction>,
}

/// Returns `true` if a CUDA GPU is available at `device_id` without creating a full context.
pub(crate) fn cuda_device_available(device_id: usize) -> bool {
    candle_core::cuda_backend::cudarc::driver::CudaContext::device_count()
        .map(|n| n > 0 && device_id < n as usize)
        .unwrap_or(false)
}

/// Returns `true` if the CUDA device supports native BF16 (Ampere SM 8.0+).
pub(crate) fn cuda_supports_bf16(dev: &Device) -> bool {
    dev.as_cuda_device()
        .ok()
        .and_then(|c| c.cuda_stream().context().compute_capability().ok())
        .map(|(maj, _)| maj >= 8)
        .unwrap_or(true)
}

impl CudaKernels {
    pub(crate) fn compile(dev: &Device) -> Result<Self> {
        let cdev = dev.as_cuda_device()?;
        let arch_opt = cdev
            .cuda_stream()
            .context()
            .compute_capability()
            .ok()
            .map(|(maj, min)| format!("--gpu-architecture=compute_{maj}{min}"));

        let ptx_compiled = if let Some(arch) = arch_opt {
            let opts = CompileOptions {
                options: vec![arch],
                ..Default::default()
            };
            compile_ptx_with_opts(LIBRA_FUSED_CUDA, opts)
                .or_else(|_| compile_ptx_with_opts(LIBRA_FUSED_CUDA, CompileOptions::default()))
        } else {
            compile_ptx_with_opts(LIBRA_FUSED_CUDA, CompileOptions::default())
        }
        .map_err(|e| anyhow!("Failed to compile fused CUDA kernels via NVRTC: {e}"))?;

        let ptx_str = ptx_compiled.to_src();
        // Eagerly load module & cache all CUDA function handles once at startup
        // (avoids RwLock + CString + cuModuleGetFunction overhead on every launch).
        let load = |name: &str| -> Result<Arc<CudaFunction>> {
            let f = cdev
                .get_or_load_custom_func(name, MODULE_NAME, &ptx_str)
                .map_err(|e| anyhow!("Failed to load CUDA kernel '{name}': {e}"))?;
            Ok(Arc::new(f.into_cuda_function()))
        };
        Ok(Self {
            snake_f16: load("snake_f16")?,
            add_bias_f16: load("add_bias_f16")?,
            add_bias_res_f16: load("add_bias_res_f16")?,
            im2col_k7_f16: load("im2col_k7_f16")?,
            silu_mul_f32: load("silu_mul_f32")?,
            rmsnorm_rope_128_f32: load("rmsnorm_rope_128_f32")?,
            topk_gumbel_f32: load("topk_gumbel_f32")?,
            sdpa_decode_f32: load("sdpa_decode_f32")?,
            sdpa_decode_bf16: load("sdpa_decode_bf16")?,
        })
    }

    pub(crate) fn snake_f16(&self, x: &Tensor, a: &Tensor, ib: &Tensor) -> Result<Tensor> {
        Ok(x.apply_op3_no_bwd(
            a,
            ib,
            &SnakeF16Op {
                func: self.snake_f16.clone(),
            },
        )?)
    }

    pub(crate) fn add_bias_f16(&self, x: &Tensor, b: &Tensor) -> Result<Tensor> {
        Ok(x.apply_op2_no_bwd(
            b,
            &AddBiasF16Op {
                func: self.add_bias_f16.clone(),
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
                func: self.add_bias_res_f16.clone(),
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
            func: self.im2col_k7_f16.clone(),
            t_len,
            dilation,
        })?)
    }

    pub(crate) fn silu_mul_f32(&self, g: &Tensor, u: &Tensor) -> Result<Tensor> {
        Ok(g.apply_op2_no_bwd(
            u,
            &SiluMulF32Op {
                func: self.silu_mul_f32.clone(),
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
                func: self.rmsnorm_rope_128_f32.clone(),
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
                func: self.topk_gumbel_f32.clone(),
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
                func: self.topk_gumbel_f32.clone(),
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
        let (bs, n_heads, q_len, hd) = q.dims4()?;
        let (_kbs, n_kv, kv_len, khd) = k.dims4()?;
        if bs == 1
            && q_len == 1
            && mask.is_none()
            && khd == hd
            && hd <= 128
            && hd % 32 == 0
            && n_heads % n_kv == 0
            && matches!(q.dtype(), DType::F32 | DType::BF16)
            && q.dtype() == k.dtype()
            && q.dtype() == v.dtype()
            && k.layout().stride()[3] == 1
            && v.layout().stride()[3] == 1
        {
            let q_c = if q.is_contiguous() {
                q.clone()
            } else {
                q.contiguous()?
            };
            return Ok(q_c.apply_op3_no_bwd(
                k,
                v,
                &SdpaDecodeOp {
                    func_f32: self.sdpa_decode_f32.clone(),
                    func_bf16: self.sdpa_decode_bf16.clone(),
                    scale,
                },
            )?);
        }

        // General CUDA SDPA (prefill & sliding-window codec transformer) in F32 for stability.
        let orig_dt = q.dtype();
        let (k_rep, v_rep) = if n_heads != n_kv {
            let rep = n_heads / n_kv;
            let k_r = k
                .unsqueeze(2)?
                .expand((bs, n_kv, rep, kv_len, hd))?
                .reshape((bs, n_heads, kv_len, hd))?
                .contiguous()?;
            let v_r = v
                .unsqueeze(2)?
                .expand((bs, n_kv, rep, kv_len, hd))?
                .reshape((bs, n_heads, kv_len, hd))?
                .contiguous()?;
            (k_r, v_r)
        } else {
            (k.contiguous()?, v.contiguous()?)
        };

        let q_f = if orig_dt == DType::F32 {
            q.contiguous()?
        } else {
            q.to_dtype(DType::F32)?.contiguous()?
        };
        let k_f = if orig_dt == DType::F32 {
            k_rep
        } else {
            k_rep.to_dtype(DType::F32)?
        };
        let v_f = if orig_dt == DType::F32 {
            v_rep
        } else {
            v_rep.to_dtype(DType::F32)?
        };

        let mut att = (q_f.matmul(&k_f.transpose(2, 3)?)? * (scale as f64))?;
        if let Some(m) = mask {
            let m_f = if m.dtype() == DType::F32 {
                m.clone()
            } else {
                m.to_dtype(DType::F32)?
            };
            att = att.broadcast_add(&m_f)?;
        } else if do_causal && q_len > 1 {
            let mut mask_v = vec![0.0f32; q_len * kv_len];
            let offset = kv_len.saturating_sub(q_len);
            for i in 0..q_len {
                let limit = offset + i;
                for j in (limit + 1)..kv_len {
                    mask_v[i * kv_len + j] = f32::NEG_INFINITY;
                }
            }
            let cmask = Tensor::from_vec(mask_v, (1, 1, q_len, kv_len), q.device())?;
            att = att.broadcast_add(&cmask)?;
        }
        let probs = softmax_last_dim(&att)?;
        let out = probs.matmul(&v_f)?;
        if orig_dt == DType::F32 {
            Ok(out)
        } else {
            Ok(out.to_dtype(orig_dt)?)
        }
    }
}

struct RmsNormRope128F32Op {
    func: Arc<CudaFunction>,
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
        candle_core::bail!("rmsnorm_rope_128_f32 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        x_l: &Layout,
        w: &CudaStorage,
        w_l: &Layout,
        cs: &CudaStorage,
        cs_l: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        let (x_o1, x_o2) = x_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("rmsnorm_rope_128_f32 requires contiguous x".into()))?;
        let (w_o1, w_o2) = w_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("rmsnorm_rope_128_f32 requires contiguous w".into()))?;
        let (cs_o1, cs_o2) = cs_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("rmsnorm_rope_128_f32 requires contiguous cs".into()))?;

        let el = self.n_heads * 128;
        let out_shape = Shape::from_dims(&[1, self.n_heads, 1, 128]);
        let dev = x.device();
        let x_s = x.as_cuda_slice::<f32>()?.slice(x_o1..x_o2);
        let w_s = w.as_cuda_slice::<f32>()?.slice(w_o1..w_o2);
        let cs_s = cs.as_cuda_slice::<f32>()?.slice(cs_o1..cs_o2);
        let out = unsafe { dev.alloc::<f32>(el)? };

        let stream = dev.cuda_stream();
        let cfg = LaunchConfig {
            grid_dim: (self.n_heads as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&x_s);
        builder.arg(&w_s);
        builder.arg(&cs_s);
        builder.arg(&out);
        builder.arg(&self.eps);
        unsafe { builder.launch(cfg) }.w()?;

        Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), out_shape))
    }
}

struct SiluMulF32Op {
    func: Arc<CudaFunction>,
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
        candle_core::bail!("silu_mul_f32 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        g: &CudaStorage,
        g_l: &Layout,
        u: &CudaStorage,
        u_l: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        let (g_o1, g_o2) = g_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("silu_mul_f32 requires contiguous g".into()))?;
        let (u_o1, u_o2) = u_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("silu_mul_f32 requires contiguous u".into()))?;

        let el = g_l.shape().elem_count();
        let dev = g.device();
        let g_s = g.as_cuda_slice::<f32>()?.slice(g_o1..g_o2);
        let u_s = u.as_cuda_slice::<f32>()?.slice(u_o1..u_o2);
        let out = unsafe { dev.alloc::<f32>(el)? };

        let stream = dev.cuda_stream();
        let cfg = LaunchConfig::for_num_elems(el as u32);
        let n_u32 = el as u32;
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&g_s);
        builder.arg(&u_s);
        builder.arg(&out);
        builder.arg(&n_u32);
        unsafe { builder.launch(cfg) }.w()?;

        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            g_l.shape().clone(),
        ))
    }
}

struct TopkGumbelF32Op {
    func: Arc<CudaFunction>,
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
        candle_core::bail!("topk_gumbel_f32 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        logits: &CudaStorage,
        l_l: &Layout,
        noise: &CudaStorage,
        n_l: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        let (l_o1, l_o2) = l_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("topk_gumbel_f32 requires contiguous logits".into()))?;
        let (n_o1, n_o2) = n_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("topk_gumbel_f32 requires contiguous noise".into()))?;

        let vocab = l_l.shape().dims1()?;
        if vocab > 4096 {
            candle_core::bail!("topk_gumbel_f32 supports vocab <= 4096, got {vocab}");
        }
        let dev = logits.device();
        let l_s = logits.as_cuda_slice::<f32>()?.slice(l_o1..l_o2);
        let n_s = noise.as_cuda_slice::<f32>()?.slice(n_o1..n_o2);
        let out = unsafe { dev.alloc::<u32>(1)? };

        let stream = dev.cuda_stream();
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let vocab_u32 = vocab as u32;
        let topk_u32 = self.top_k as u32;
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&l_s);
        builder.arg(&n_s);
        builder.arg(&out);
        builder.arg(&vocab_u32);
        builder.arg(&topk_u32);
        builder.arg(&self.inv_t);
        unsafe { builder.launch(cfg) }.w()?;

        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(&[1]),
        ))
    }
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
        candle_core::bail!("topk_gumbel_f32_inplace is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        dst: &mut CudaStorage,
        dst_l: &Layout,
        logits: &CudaStorage,
        l_l: &Layout,
        noise: &CudaStorage,
        n_l: &Layout,
    ) -> candle_core::Result<()> {
        let (d_o1, d_o2) = dst_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("topk_gumbel_f32_inplace requires contiguous dst".into()))?;
        let (l_o1, l_o2) = l_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("topk_gumbel_f32_inplace requires contiguous logits".into()))?;
        let (n_o1, n_o2) = n_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("topk_gumbel_f32_inplace requires contiguous noise".into()))?;

        let vocab = l_l.shape().dims1()?;
        if vocab > 4096 {
            candle_core::bail!("topk_gumbel_f32 supports vocab <= 4096, got {vocab}");
        }
        let dev = logits.device();
        let l_s = logits.as_cuda_slice::<f32>()?.slice(l_o1..l_o2);
        let n_s = noise.as_cuda_slice::<f32>()?.slice(n_o1..n_o2);
        let mut d_s = dst.as_cuda_slice_mut::<u32>()?.slice_mut(d_o1..d_o2);

        let stream = dev.cuda_stream();
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let vocab_u32 = vocab as u32;
        let topk_u32 = self.top_k as u32;
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&l_s);
        builder.arg(&n_s);
        builder.arg(&mut d_s);
        builder.arg(&vocab_u32);
        builder.arg(&topk_u32);
        builder.arg(&self.inv_t);
        unsafe { builder.launch(cfg) }.w()?;
        Ok(())
    }
}

struct SnakeF16Op {
    func: Arc<CudaFunction>,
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
        candle_core::bail!("snake_f16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        x_l: &Layout,
        a: &CudaStorage,
        a_l: &Layout,
        ib: &CudaStorage,
        ib_l: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        let (x_o1, x_o2) = x_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("snake_f16 requires contiguous x".into()))?;
        let (a_o1, a_o2) = a_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("snake_f16 requires contiguous a".into()))?;
        let (ib_o1, ib_o2) = ib_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("snake_f16 requires contiguous ib".into()))?;

        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let dev = x.device();
        let CudaStorageSlice::F16(x_full) = &x.slice else {
            candle_core::bail!("snake_f16 expects F16 x, got {:?}", x.dtype());
        };
        let x_s = x_full.slice(x_o1..x_o2);
        let a_s = a.as_cuda_slice::<f32>()?.slice(a_o1..a_o2);
        let ib_s = ib.as_cuda_slice::<f32>()?.slice(ib_o1..ib_o2);
        let out = alloc_like(dev, x_full, el)?;

        let stream = dev.cuda_stream();
        let cfg = grid_2d(c, t);
        let t_u32 = t as u32;
        let c_u32 = c as u32;
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&x_s);
        builder.arg(&a_s);
        builder.arg(&ib_s);
        builder.arg(&out);
        builder.arg(&t_u32);
        builder.arg(&c_u32);
        unsafe { builder.launch(cfg) }.w()?;

        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F16(out),
                device: dev.clone(),
            },
            x_l.shape().clone(),
        ))
    }
}

struct AddBiasF16Op {
    func: Arc<CudaFunction>,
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
        candle_core::bail!("add_bias_f16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        x_l: &Layout,
        b: &CudaStorage,
        b_l: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        let (x_o1, x_o2) = x_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("add_bias_f16 requires contiguous x".into()))?;
        let (b_o1, b_o2) = b_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("add_bias_f16 requires contiguous b".into()))?;

        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let dev = x.device();
        let (CudaStorageSlice::F16(x_full), CudaStorageSlice::F16(b_full)) = (&x.slice, &b.slice)
        else {
            candle_core::bail!("add_bias_f16 expects F16 inputs");
        };
        let x_s = x_full.slice(x_o1..x_o2);
        let b_s = b_full.slice(b_o1..b_o2);
        let out = alloc_like(dev, x_full, el)?;

        let stream = dev.cuda_stream();
        let cfg = grid_2d(c, t);
        let t_u32 = t as u32;
        let c_u32 = c as u32;
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&x_s);
        builder.arg(&b_s);
        builder.arg(&out);
        builder.arg(&t_u32);
        builder.arg(&c_u32);
        unsafe { builder.launch(cfg) }.w()?;

        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F16(out),
                device: dev.clone(),
            },
            x_l.shape().clone(),
        ))
    }
}

struct AddBiasResF16Op {
    func: Arc<CudaFunction>,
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
        candle_core::bail!("add_bias_res_f16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        x_l: &Layout,
        b: &CudaStorage,
        b_l: &Layout,
        res: &CudaStorage,
        res_l: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        let (x_o1, x_o2) = x_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("add_bias_res_f16 requires contiguous x".into()))?;
        let (b_o1, b_o2) = b_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("add_bias_res_f16 requires contiguous b".into()))?;
        let (r_o1, r_o2) = res_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("add_bias_res_f16 requires contiguous res".into()))?;

        let (t, c) = x_l.shape().dims2()?;
        let el = t * c;
        let dev = x.device();
        let (
            CudaStorageSlice::F16(x_full),
            CudaStorageSlice::F16(b_full),
            CudaStorageSlice::F16(r_full),
        ) = (&x.slice, &b.slice, &res.slice)
        else {
            candle_core::bail!("add_bias_res_f16 expects F16 inputs");
        };
        let x_s = x_full.slice(x_o1..x_o2);
        let b_s = b_full.slice(b_o1..b_o2);
        let r_s = r_full.slice(r_o1..r_o2);
        let out = alloc_like(dev, x_full, el)?;

        let stream = dev.cuda_stream();
        let cfg = grid_2d(c, t);
        let t_u32 = t as u32;
        let c_u32 = c as u32;
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&x_s);
        builder.arg(&b_s);
        builder.arg(&r_s);
        builder.arg(&out);
        builder.arg(&t_u32);
        builder.arg(&c_u32);
        unsafe { builder.launch(cfg) }.w()?;

        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F16(out),
                device: dev.clone(),
            },
            x_l.shape().clone(),
        ))
    }
}

struct Im2ColK7F16Op {
    func: Arc<CudaFunction>,
    t_len: usize,
    dilation: usize,
}

impl CustomOp1 for Im2ColK7F16Op {
    fn name(&self) -> &'static str {
        "im2col_k7_f16"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("im2col_k7_f16 is CUDA-only")
    }

    fn cuda_fwd(&self, xp: &CudaStorage, xp_l: &Layout) -> candle_core::Result<(CudaStorage, Shape)> {
        let (xp_o1, xp_o2) = xp_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("im2col_k7_f16 requires contiguous xp".into()))?;
        let (_t_tot, c) = xp_l.shape().dims2()?;
        let out_shape = Shape::from_dims(&[self.t_len, 7 * c]);
        let el = self.t_len * 7 * c;
        let dev = xp.device();
        let CudaStorageSlice::F16(xp_full) = &xp.slice else {
            candle_core::bail!("im2col_k7_f16 expects F16 input");
        };
        let xp_s = xp_full.slice(xp_o1..xp_o2);
        let out = alloc_like(dev, xp_full, el)?;

        let stream = dev.cuda_stream();
        let cfg = grid_2d(c, self.t_len);
        let t_u32 = self.t_len as u32;
        let c_u32 = c as u32;
        let d_u32 = self.dilation as u32;
        let mut builder = stream.launch_builder(&self.func);
        builder.arg(&xp_s);
        builder.arg(&out);
        builder.arg(&t_u32);
        builder.arg(&c_u32);
        builder.arg(&d_u32);
        unsafe { builder.launch(cfg) }.w()?;

        Ok((
            CudaStorage {
                slice: CudaStorageSlice::F16(out),
                device: dev.clone(),
            },
            out_shape,
        ))
    }
}

struct SdpaDecodeOp {
    func_f32: Arc<CudaFunction>,
    func_bf16: Arc<CudaFunction>,
    scale: f32,
}

impl CustomOp3 for SdpaDecodeOp {
    fn name(&self) -> &'static str {
        "sdpa_decode"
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
        candle_core::bail!("sdpa_decode is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        q_l: &Layout,
        k: &CudaStorage,
        k_l: &Layout,
        v: &CudaStorage,
        v_l: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        let (q_o1, q_o2) = q_l
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("sdpa_decode requires contiguous q".into()))?;
        let (bs, n_heads, q_len, hd) = q_l.shape().dims4()?;
        let (_kbs, n_kv, kv_len, _khd) = k_l.shape().dims4()?;
        if bs != 1 || q_len != 1 || hd > 128 || hd % 32 != 0 || n_heads % n_kv != 0 {
            candle_core::bail!(
                "sdpa_decode unsupported shapes: q={:?}, k={:?}",
                q_l.dims(),
                k_l.dims()
            );
        }
        let dev = q.device();
        let el = n_heads * hd;
        let out_shape = Shape::from_dims(&[1, n_heads, 1, hd]);
        let gqa_ratio = (n_heads / n_kv) as u32;
        let n_kv_u32 = n_kv as u32;
        let kv_len_u32 = kv_len as u32;
        let hd_u32 = hd as u32;
        let k_stride_h = k_l.stride()[1] as u64;
        let k_stride_t = k_l.stride()[2] as u64;
        let v_stride_h = v_l.stride()[1] as u64;
        let v_stride_t = v_l.stride()[2] as u64;
        let cfg = LaunchConfig {
            grid_dim: (n_heads as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };

        match (&q.slice, &k.slice, &v.slice) {
            (
                CudaStorageSlice::F32(q_full),
                CudaStorageSlice::F32(k_full),
                CudaStorageSlice::F32(v_full),
            ) => {
                let q_s = q_full.slice(q_o1..q_o2);
                let k_s = k_full.slice(k_l.start_offset()..);
                let v_s = v_full.slice(v_l.start_offset()..);
                let out = unsafe { dev.alloc::<f32>(el)? };
                let stream = dev.cuda_stream();
                let mut builder = stream.launch_builder(&self.func_f32);
                builder.arg(&q_s);
                builder.arg(&k_s);
                builder.arg(&v_s);
                builder.arg(&out);
                builder.arg(&n_kv_u32);
                builder.arg(&gqa_ratio);
                builder.arg(&kv_len_u32);
                builder.arg(&hd_u32);
                builder.arg(&k_stride_h);
                builder.arg(&k_stride_t);
                builder.arg(&v_stride_h);
                builder.arg(&v_stride_t);
                builder.arg(&self.scale);
                unsafe { builder.launch(cfg) }.w()?;
                Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), out_shape))
            }
            (
                CudaStorageSlice::BF16(q_full),
                CudaStorageSlice::BF16(k_full),
                CudaStorageSlice::BF16(v_full),
            ) => {
                let q_s = q_full.slice(q_o1..q_o2);
                let k_s = k_full.slice(k_l.start_offset()..);
                let v_s = v_full.slice(v_l.start_offset()..);
                let out = alloc_like(dev, q_full, el)?;
                let stream = dev.cuda_stream();
                let mut builder = stream.launch_builder(&self.func_bf16);
                builder.arg(&q_s);
                builder.arg(&k_s);
                builder.arg(&v_s);
                builder.arg(&out);
                builder.arg(&n_kv_u32);
                builder.arg(&gqa_ratio);
                builder.arg(&kv_len_u32);
                builder.arg(&hd_u32);
                builder.arg(&k_stride_h);
                builder.arg(&k_stride_t);
                builder.arg(&v_stride_h);
                builder.arg(&v_stride_t);
                builder.arg(&self.scale);
                unsafe { builder.launch(cfg) }.w()?;
                Ok((
                    CudaStorage {
                        slice: CudaStorageSlice::BF16(out),
                        device: dev.clone(),
                    },
                    out_shape,
                ))
            }
            _ => candle_core::bail!(
                "sdpa_decode expects matching F32 or BF16 tensors, got {:?}/{:?}/{:?}",
                q.dtype(),
                k.dtype(),
                v.dtype()
            ),
        }
    }
}
