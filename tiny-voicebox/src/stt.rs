//! Unified offline Speech-to-Text (STT) interface and shared audio DSP primitives
//! supporting Cactus Whistle (16.9 MB, 7 langs, Apache 2.0), Cohere Transcribe 2.0 Nano
//! (450M, 14 langs, Apache 2.0), and Moonshine Tiny (27M, EN, MIT).

use anyhow::Result;
use candle_core::{Device, Tensor};
use serde::Serialize;

use crate::cohere::CohereStt;
use crate::moonshine::MoonshineStt;
use crate::whistle::WhistleStt;

pub const STT_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone, Default)]
pub struct SttOptions {
    /// Target language code (e.g. "en", "es", "fr"), or `None` / `"auto"` for auto-detection.
    pub lang: Option<String>,
    /// Strip disfluencies/fillers ("uh", repetitions) when supported (Cohere `clean` mode).
    pub clean: bool,
    /// Compute word-level timestamps when supported (Cohere 10 ms CTC + boundary alignment).
    pub timestamps: bool,
}

impl SttOptions {
    pub fn normalized_lang(&self) -> Option<&str> {
        self.lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct WordTimestamp {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptResult {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<WordTimestamp>,
}

pub enum SttEngine {
    Whistle(Box<WhistleStt>),
    Cohere(Box<CohereStt>),
    Moonshine(Box<MoonshineStt>),
}

impl SttEngine {
    pub fn model_label(&self) -> &'static str {
        match self {
            Self::Whistle(_) => "whistle",
            Self::Cohere(_) => "cohere-transcribe-2.0-nano",
            Self::Moonshine(_) => "moonshine-tiny",
        }
    }

    pub fn backend_label(&self) -> &str {
        match self {
            Self::Whistle(e) => e.backend_label(),
            Self::Cohere(e) => e.backend_label(),
            Self::Moonshine(e) => e.backend_label(),
        }
    }

    pub fn transcribe(&self, pcm_16k: &[f32], opts: &SttOptions) -> Result<TranscriptResult> {
        match self {
            Self::Whistle(e) => e.transcribe(pcm_16k, opts),
            Self::Cohere(e) => e.transcribe(pcm_16k, opts),
            Self::Moonshine(e) => {
                let text = e.transcribe(pcm_16k)?;
                Ok(TranscriptResult {
                    text,
                    language: Some("en".to_string()),
                    words: Vec::new(),
                })
            }
        }
    }
}

/// Select the best available Candle execution device (CUDA -> Metal -> CPU).
pub fn default_candle_device(cuda_device_id: Option<usize>) -> (Device, String) {
    #[cfg(feature = "cuda")]
    if let Some(gpu_id) = cuda_device_id {
        if let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_cuda(gpu_id)) {
            return (dev, format!("cuda:{gpu_id}"));
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = cuda_device_id;

    #[cfg(target_os = "macos")]
    if let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_metal(0)) {
        return (dev, "metal".to_string());
    }
    (Device::Cpu, "cpu".to_string())
}

// --------------------------------------------------------------------------- Shared Audio DSP

/// Symmetric Hann window of length `n`: matches `np.hanning(n)` and `torch.hann_window(n, periodic=False)`.
pub fn hann_window_symmetric(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let denom = (n - 1) as f64;
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos()) as f32)
        .collect()
}

/// In-place radix-2 Cooley-Tukey FFT on power-of-two complex buffers `(re, im)`.
pub fn fft_radix2_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let wlen_re = ang.cos() as f32;
        let wlen_im = ang.sin() as f32;
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let t_re = re[i + k + half];
                let t_im = im[i + k + half];
                let v_re = t_re * w_re - t_im * w_im;
                let v_im = t_re * w_im + t_im * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Compute real-input 512-point power spectrum `|rFFT(frame)|^2` into `out_power[0..257]`.
pub fn rfft_power_512(frame_512: &[f32; 512], out_power: &mut [f32; 257]) {
    let mut re = *frame_512;
    let mut im = [0.0f32; 512];
    fft_radix2_inplace(&mut re, &mut im);
    for k in 0..257 {
        let r = re[k];
        let i = im[k];
        out_power[k] = r * r + i * i;
    }
}

/// Split long 16 kHz mono audio into chunks <= `max_clip_s` seconds, cutting at the quietest
/// `min_energy_window` window within the final `search_window_s` seconds of each chunk.
/// Returns `(start_sample, end_sample)` ranges covering the full waveform.
pub fn split_audio_chunks_energy(
    pcm: &[f32],
    sample_rate: u32,
    max_clip_s: f64,
    search_window_s: f64,
    min_energy_window: usize,
) -> Vec<(usize, usize)> {
    let total = pcm.len();
    if total == 0 {
        return Vec::new();
    }
    let chunk_size = ((max_clip_s * sample_rate as f64).round() as usize).max(1);
    let boundary_ctx = ((search_window_s * sample_rate as f64).round() as usize).max(1);
    let fast_threshold = ((max_clip_s - search_window_s).max(0.0) * sample_rate as f64) as usize;

    if total <= fast_threshold || total <= chunk_size {
        return vec![(0, total)];
    }

    let mut chunks = Vec::new();
    let mut idx = 0usize;
    while idx < total {
        if idx + chunk_size >= total {
            chunks.push((idx, total));
            break;
        }
        let search_start = (idx + chunk_size).saturating_sub(boundary_ctx).max(idx);
        let search_end = (idx + chunk_size).min(total);
        let split_point = if search_end <= search_start + min_energy_window {
            (search_start + search_end) / 2
        } else {
            let mut best_energy = f32::INFINITY;
            let mut best_idx = search_start;
            let mut pos = search_start;
            let upper = search_end - min_energy_window;
            while pos < upper {
                let slice = &pcm[pos..pos + min_energy_window];
                let sum_sq: f32 = slice.iter().map(|&v| v * v).sum();
                let rms = (sum_sq / min_energy_window as f32).sqrt();
                if rms < best_energy {
                    best_energy = rms;
                    best_idx = pos;
                }
                pos += min_energy_window;
            }
            best_idx
        };
        let split_point = split_point.max(idx + 1).min(total);
        chunks.push((idx, split_point));
        idx = split_point;
    }
    chunks
}

// --------------------------------------------------------------------------- Fast Vectorized Depthwise Convs

/// Vectorized depthwise Conv1d with stride=1, dilation=1, SAME padding (`pad = K / 2`).
///
/// Avoids Candle's `groups > 1` loop (which launches `C` separate kernels and cats `C` tensors)
/// by accumulating over the small kernel width `K` (`9` ops instead of `512–768`!).
///
/// - `x`: `(B, C, T)`
/// - `weight_k`: pre-split slice of `K` tensors each of shape `(1, C, 1)`
/// - `bias`: optional `(1, C, 1)`
pub fn depthwise_conv1d_same(
    x: &Tensor,
    weight_k: &[Tensor],
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    let k_size = weight_k.len();
    let pad = k_size / 2;
    let t_len = x.dim(2)?;
    let xp = if pad > 0 {
        x.pad_with_zeros(2, pad, pad)?
    } else {
        x.clone()
    };
    let mut acc = xp.narrow(2, 0, t_len)?.broadcast_mul(&weight_k[0])?;
    for (k, wk) in weight_k.iter().enumerate().skip(1) {
        let slice = xp.narrow(2, k, t_len)?;
        acc = (acc + slice.broadcast_mul(wk)?)?;
    }
    if let Some(b) = bias {
        acc = acc.broadcast_add(b)?;
    }
    Ok(acc)
}

/// Vectorized depthwise 3x3 Conv2d with stride=(2, 2), padding=(1, 1).
///
/// Avoids Candle's `groups > 1` loop (`128–256` separate kernel launches) by indexing the
/// strided 3x3 taps directly in 9 vectorized ops.
///
/// - `x`: `(B, C, H, W)`
/// - `weight_3x3`: 9 tensors (`kh * 3 + kw`), each of shape `(1, C, 1, 1)`
/// - `bias`: optional `(1, C, 1, 1)`
pub fn depthwise_conv2d_3x3_s2(
    x: &Tensor,
    weight_3x3: &[Tensor; 9],
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    let (_b, _c, h, w) = x.dims4()?;
    let h_out = (h + 1) / 2;
    let w_out = (w + 1) / 2;
    let dev = x.device();

    // Pad H and W by (1, 1); max tap index is 2*(out-1) + 2 = 2*out <= dim + 1 < dim + 2.
    let xp = x.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?;

    // Precompute the 3 strided index vectors for H and W.
    let h_idx: [Tensor; 3] = [
        Tensor::from_vec((0..h_out).map(|i| (2 * i) as u32).collect::<Vec<_>>(), (h_out,), dev)?,
        Tensor::from_vec((0..h_out).map(|i| (2 * i + 1) as u32).collect::<Vec<_>>(), (h_out,), dev)?,
        Tensor::from_vec((0..h_out).map(|i| (2 * i + 2) as u32).collect::<Vec<_>>(), (h_out,), dev)?,
    ];
    let w_idx: [Tensor; 3] = [
        Tensor::from_vec((0..w_out).map(|i| (2 * i) as u32).collect::<Vec<_>>(), (w_out,), dev)?,
        Tensor::from_vec((0..w_out).map(|i| (2 * i + 1) as u32).collect::<Vec<_>>(), (w_out,), dev)?,
        Tensor::from_vec((0..w_out).map(|i| (2 * i + 2) as u32).collect::<Vec<_>>(), (w_out,), dev)?,
    ];

    let mut acc: Option<Tensor> = None;
    for kh in 0..3 {
        let row_slice = xp.index_select(&h_idx[kh], 2)?;
        for kw in 0..3 {
            let patch = row_slice.index_select(&w_idx[kw], 3)?;
            let term = patch.broadcast_mul(&weight_3x3[kh * 3 + kw])?;
            acc = Some(match acc {
                None => term,
                Some(prev) => (prev + term)?,
            });
        }
    }
    let mut out = acc.unwrap();
    if let Some(b) = bias {
        out = out.broadcast_add(b)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depthwise_conv1d_matches_candle_reference() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::from_vec(
            (0..(4 * 11)).map(|i| (i as f32) * 0.1 - 1.5).collect::<Vec<_>>(),
            (1, 4, 11),
            &dev,
        )?;
        let w = Tensor::from_vec(
            (0..(4 * 5)).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect::<Vec<_>>(),
            (4, 1, 5),
            &dev,
        )?;
        let ref_y = x.conv1d(&w, 2, 1, 1, 4)?;
        let mut wk = Vec::with_capacity(5);
        for k in 0..5 {
            wk.push(w.narrow(2, k, 1)?.reshape((1, 4, 1))?);
        }
        let fast_y = depthwise_conv1d_same(&x, &wk, None)?;
        let diff = (ref_y - fast_y)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "depthwise_conv1d diff={diff}");
        Ok(())
    }

    #[test]
    fn depthwise_conv2d_3x3_s2_matches_candle_reference() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::from_vec(
            (0..(3 * 7 * 8)).map(|i| (i as f32) * 0.05 - 2.0).collect::<Vec<_>>(),
            (1, 3, 7, 8),
            &dev,
        )?;
        let w = Tensor::from_vec(
            (0..(3 * 9)).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect::<Vec<_>>(),
            (3, 1, 3, 3),
            &dev,
        )?;
        let ref_y = x.conv2d(&w, 1, 2, 1, 3)?;
        let w_flat = w.reshape((3, 9))?;
        let taps: [Tensor; 9] = std::array::from_fn(|k| {
            w_flat.narrow(1, k, 1).unwrap().reshape((1, 3, 1, 1)).unwrap()
        });
        let fast_y = depthwise_conv2d_3x3_s2(&x, &taps, None)?;
        assert_eq!(ref_y.dims(), fast_y.dims());
        let diff = (ref_y - fast_y)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "depthwise_conv2d diff={diff}");
        Ok(())
    }

    #[test]
    fn fft_512_matches_pure_sine_bin() {
        let mut frame = [0.0f32; 512];
        let bin = 17usize;
        for (n, s) in frame.iter_mut().enumerate() {
            *s = (2.0 * std::f32::consts::PI * bin as f32 * n as f32 / 512.0).cos();
        }
        let mut power = [0.0f32; 257];
        rfft_power_512(&frame, &mut power);
        let (peak_bin, &peak_val) = power
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(peak_bin, bin);
        // Magnitude at bin for cos is N/2 = 256, power = 256^2 = 65536.
        assert!((peak_val - 65536.0).abs() < 1e-1, "peak_val={peak_val}");
    }

    #[test]
    fn energy_chunker_picks_quiet_gap() {
        let sr = 16_000usize;
        let mut pcm = vec![0.5f32; 40 * sr];
        // Insert a quiet 0.2s gap around t = 32.0s.
        for s in &mut pcm[32 * sr..32 * sr + 3200] {
            *s = 0.0;
        }
        let chunks = split_audio_chunks_energy(&pcm, 16_000, 35.0, 5.0, 1600);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].0, 0);
        assert!(
            (chunks[0].1 as isize - (32 * sr) as isize).abs() <= 1600,
            "expected split near 32s, got {}",
            chunks[0].1 as f64 / sr as f64
        );
        assert_eq!(chunks[1].0, chunks[0].1);
        assert_eq!(chunks[1].1, pcm.len());
    }
}
