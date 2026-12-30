//! Stage 3 GPU embedding inference: SSCD `disc_mixup` (ResNet-50, 288x288 letterbox, 512-d).
//!
//! Decisions from Stage 0 spikes c and d (`docs/spikes/03-inference.md`, `04-corpus.md`):
//! - Input is **letterboxed** to `288x288` (aspect ratio preserved, padded with the ImageNet mean,
//!   alpha composited onto mid-gray `128`), which recovers 100% of extreme-aspect-ratio greens
//!   vs 91.3% for squash.
//! - DirectML is the default execution provider (~600–950 images/s on RTX 5070 Ti, exact fp32
//!   parity with CPU, no CUDA DLL dependency), with automatic CPU fallback and optional CUDA fp32
//!   (`with_tf32(false)` for exact parity).
//! - Output vectors are L2-normalized (`f32[512]`) and cached in the SQLite `features` table with
//!   the execution backend recorded in the `model` column.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use fast_image_resize as fr;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::decode::RgbaImage;

/// Pipeline version stored in the SQLite `features` table for Stage 3 embeddings.
/// Bump whenever preprocessing (letterbox, normalization, alpha composite) changes.
pub const EMBED_PIPELINE: u32 = 1;

/// Square input resolution of SSCD `disc_mixup` (`288x288`).
pub const EMBED_SIZE: u32 = 288;

/// Output dimensionality of SSCD `disc_mixup` (`512`).
pub const EMBED_DIM: usize = 512;

/// Default shorter-side threshold below which images use the native pixel branch instead of SSCD.
pub const EMBED_MIN_SIDE: u32 = 64;

/// Default inference batch size (optimal on DirectML in Spike c).
pub const DEFAULT_BATCH_SIZE: usize = 64;

/// ImageNet channel means (RGB) used for normalization and letterbox padding.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// ImageNet channel standard deviations (RGB).
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Default filename searched during automatic model discovery.
pub const DEFAULT_MODEL_FILENAME: &str = "sscd_disc_mixup.onnx";

/// Environment variable overriding automatic model path discovery.
pub const MODEL_ENV_VAR: &str = "MEDIADIFF_SSCD_MODEL";

/// Size of one serialized embedding blob (`1` version byte + `512 * 4` f32 bytes).
const BLOB_VERSION: u8 = 1;
const BLOB_LEN: usize = 1 + EMBED_DIM * 4;

/// One L2-normalized 512-dimensional SSCD embedding.
pub type Embedding = [f32; EMBED_DIM];

/// Execution provider preference for SSCD inference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EpPreference {
    /// Try DirectML first, fall back to CPU if DirectML is unavailable.
    #[default]
    Auto,
    /// Require DirectML.
    DirectMl,
    /// Require CUDA with TF32 disabled (exact fp32 parity).
    Cuda,
    /// Force CPU execution.
    Cpu,
}

impl EpPreference {
    /// Parses a CLI execution provider string (`auto`, `dml`/`directml`, `cuda`, `cpu`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "dml" | "directml" => Some(Self::DirectMl),
            "cuda" | "cuda-fp32" => Some(Self::Cuda),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DirectMl => "dml",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

/// Active execution backend that produced embeddings (recorded in the cache model id).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedBackend {
    DirectMl,
    CudaFp32,
    Cpu,
}

impl EmbedBackend {
    /// Short lowercase label for logs and reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectMl => "dml",
            Self::CudaFp32 => "cuda-fp32",
            Self::Cpu => "cpu",
        }
    }

    /// Stable `model` key in the SQLite `features` table (records preprocessing + backend).
    #[must_use]
    pub const fn cache_model_id(self) -> &'static str {
        match self {
            Self::DirectMl => "sscd-disc-mixup-lb288-dml",
            Self::CudaFp32 => "sscd-disc-mixup-lb288-cuda-fp32",
            Self::Cpu => "sscd-disc-mixup-lb288-cpu",
        }
    }
}

/// Errors returned while loading or running the SSCD embedder.
#[derive(Debug)]
pub enum EmbedError {
    ModelNotFound(PathBuf),
    Io(std::io::Error),
    Ort(String),
    Resize(String),
    InvalidInput { expected: usize, got: usize },
    InvalidOutputShape { expected: usize, got: usize },
    NonFiniteOutput,
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelNotFound(p) => write!(f, "SSCD model not found: {}", p.display()),
            Self::Io(e) => write!(f, "embedding I/O error: {e}"),
            Self::Ort(e) => write!(f, "ONNX Runtime error: {e}"),
            Self::Resize(e) => write!(f, "letterbox resize error: {e}"),
            Self::InvalidInput { expected, got } => {
                write!(
                    f,
                    "invalid embedding input length: expected {expected}, got {got}"
                )
            }
            Self::InvalidOutputShape { expected, got } => {
                write!(
                    f,
                    "invalid SSCD output length: expected {expected}, got {got}"
                )
            }
            Self::NonFiniteOutput => {
                f.write_str("SSCD model produced non-finite (NaN/Inf) embedding values")
            }
        }
    }
}

impl std::error::Error for EmbedError {}

impl From<std::io::Error> for EmbedError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl<R> From<ort::Error<R>> for EmbedError {
    fn from(e: ort::Error<R>) -> Self {
        Self::Ort(e.to_string())
    }
}

/// Process-wide ONNX Runtime environment shared by `embed` and `knn`.
///
/// # Errors
/// Returns [`EmbedError::Ort`] if ONNX Runtime fails to initialize.
pub fn ort_env() -> Result<&'static ort::environment::Environment, EmbedError> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    match ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string())) {
        Ok(env) => Ok(env),
        Err(msg) => Err(EmbedError::Ort(msg.clone())),
    }
}

/// Resolves the SSCD ONNX model path.
///
/// - If `explicit` is `Some(path)`, verifies it is an existing regular file and returns
///   [`EmbedError::ModelNotFound`] otherwise.
/// - If `explicit` is `None` and `MEDIADIFF_SSCD_MODEL` is set and non-empty, treats it as an
///   explicit path (fails if missing or not a file).
/// - Otherwise checks `<exe_dir>/models/<default>`, `<exe_dir>/<default>`, and
///   `%LOCALAPPDATA%/mediadiff/models/<default>`, ignoring per-path permission errors. Returns
///   `Ok(None)` when no model file is present.
///
/// # Errors
/// On an explicit (CLI or env var) missing/non-file path or filesystem error checking it.
pub fn discover_model(explicit: Option<&Path>) -> Result<Option<PathBuf>, EmbedError> {
    if let Some(p) = explicit {
        return check_explicit_model(p).map(Some);
    }
    if let Some(env_path) = std::env::var_os(MODEL_ENV_VAR)
        && !env_path.is_empty()
    {
        return check_explicit_model(Path::new(&env_path)).map(Some);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("models").join(DEFAULT_MODEL_FILENAME));
        candidates.push(dir.join(DEFAULT_MODEL_FILENAME));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        candidates.push(
            PathBuf::from(local)
                .join("mediadiff")
                .join("models")
                .join(DEFAULT_MODEL_FILENAME),
        );
    }
    for cand in candidates {
        if std::fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
            return Ok(Some(cand));
        }
    }
    Ok(None)
}

fn check_explicit_model(p: &Path) -> Result<PathBuf, EmbedError> {
    if !p.try_exists()? {
        return Err(EmbedError::ModelNotFound(p.to_path_buf()));
    }
    if !std::fs::metadata(p)?.is_file() {
        return Err(EmbedError::ModelNotFound(p.to_path_buf()));
    }
    Ok(p.to_path_buf())
}

/// Computes the letterbox target dimensions `(new_w, new_h)` fitting `(w, h)` inside `size x size`.
#[must_use]
pub fn letterbox_dims(w: u32, h: u32, size: u32) -> (u32, u32) {
    let long = w.max(h);
    if long == 0 || size == 0 {
        return (1, 1);
    }
    let scale = f64::from(size) / f64::from(long);
    let nw = ((f64::from(w) * scale).round() as u32).clamp(1, size);
    let nh = ((f64::from(h) * scale).round() as u32).clamp(1, size);
    (nw, nh)
}

/// Preprocesses an sRGB RGBA8 thumbnail into a CHW `f32` tensor (`3 * 288 * 288`) using
/// mid-gray alpha compositing, bilinear letterbox resize, and ImageNet normalization.
///
/// Padding pixels equal the exact ImageNet mean, which normalizes to `0.0` across all three
/// channels (matching `scripts/corpus-eval.py` letterbox mode).
///
/// # Errors
/// Returns [`EmbedError::Resize`] if dimensions are zero or the buffer is truncated.
pub fn preprocess_letterbox(thumb: &RgbaImage) -> Result<Vec<f32>, EmbedError> {
    let (w, h) = (thumb.width, thumb.height);
    let n_px = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| EmbedError::Resize("image dimensions overflow".into()))?;
    if w == 0 || h == 0 || thumb.rgba.len() < n_px.saturating_mul(4) {
        return Err(EmbedError::Resize(
            "empty or truncated RGBA thumbnail".into(),
        ));
    }

    // Composite straight RGBA onto mid-gray (128) into tightly packed RGB8.
    let mut rgb = Vec::with_capacity(n_px * 3);
    for px in thumb.rgba.as_chunks::<4>().0.iter().take(n_px) {
        if px[3] == 255 {
            rgb.extend_from_slice(&[px[0], px[1], px[2]]);
        } else {
            let a = f32::from(px[3]) / 255.0;
            let bg = 128.0 * (1.0 - a);
            let r = (f32::from(px[0]) * a + bg).clamp(0.0, 255.0) as u8;
            let g = (f32::from(px[1]) * a + bg).clamp(0.0, 255.0) as u8;
            let b = (f32::from(px[2]) * a + bg).clamp(0.0, 255.0) as u8;
            rgb.extend_from_slice(&[r, g, b]);
        }
    }

    let (nw, nh) = letterbox_dims(w, h, EMBED_SIZE);
    let resized_buf = if (nw, nh) == (w, h) {
        rgb
    } else {
        let src = fr::images::Image::from_vec_u8(w, h, rgb, fr::PixelType::U8x3)
            .map_err(|e| EmbedError::Resize(e.to_string()))?;
        let mut dst = fr::images::Image::new(nw, nh, fr::PixelType::U8x3);
        fr::Resizer::new()
            .resize(
                &src,
                &mut dst,
                &fr::ResizeOptions::new()
                    .resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Bilinear)),
            )
            .map_err(|e| EmbedError::Resize(e.to_string()))?;
        dst.into_vec()
    };

    let side = EMBED_SIZE as usize;
    let plane = side * side;
    // Normalized ImageNet mean is 0.0 for all channels.
    let mut out = vec![0.0f32; 3 * plane];
    let x0 = (side - nw as usize) / 2;
    let y0 = (side - nh as usize) / 2;
    let inv_std = [
        1.0 / (255.0 * IMAGENET_STD[0]),
        1.0 / (255.0 * IMAGENET_STD[1]),
        1.0 / (255.0 * IMAGENET_STD[2]),
    ];
    let bias = [
        IMAGENET_MEAN[0] / IMAGENET_STD[0],
        IMAGENET_MEAN[1] / IMAGENET_STD[1],
        IMAGENET_MEAN[2] / IMAGENET_STD[2],
    ];
    let nw_us = nw as usize;
    let nh_us = nh as usize;
    for y in 0..nh_us {
        let dst_row = (y0 + y) * side + x0;
        let src_row = y * nw_us * 3;
        for x in 0..nw_us {
            let si = src_row + x * 3;
            let di = dst_row + x;
            out[di] = f32::from(resized_buf[si]) * inv_std[0] - bias[0];
            out[plane + di] = f32::from(resized_buf[si + 1]) * inv_std[1] - bias[1];
            out[2 * plane + di] = f32::from(resized_buf[si + 2]) * inv_std[2] - bias[2];
        }
    }
    Ok(out)
}

/// Normalizes an embedding to unit L2 length (leaving near-zero or non-finite vectors unchanged
/// to avoid dividing by zero or producing NaN from `Inf * 0.0`).
pub fn l2_normalize(v: &mut Embedding) {
    let norm_sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let norm = norm_sq.sqrt();
    if norm.is_finite() && norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Encodes an [`Embedding`] into a compact versioned binary blob (`2049` bytes) for SQLite.
#[must_use]
pub fn encode_embedding(emb: &Embedding) -> Vec<u8> {
    let mut out = Vec::with_capacity(BLOB_LEN);
    out.push(BLOB_VERSION);
    for &x in emb {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Decodes a binary blob produced by [`encode_embedding`]. Returns `None` on wrong length,
/// unknown version, or any non-finite (`NaN`/`Inf`) float.
#[must_use]
pub fn decode_embedding(bytes: &[u8]) -> Option<Embedding> {
    if bytes.len() != BLOB_LEN || *bytes.first()? != BLOB_VERSION {
        return None;
    }
    let mut out = [0.0f32; EMBED_DIM];
    for (slot, &arr) in out.iter_mut().zip(bytes[1..].as_chunks::<4>().0) {
        let val = f32::from_le_bytes(arr);
        if !val.is_finite() {
            return None;
        }
        *slot = val;
    }
    Some(out)
}

/// Loaded SSCD ONNX Runtime session ready to embed batches of letterboxed `288x288` tensors.
pub struct SscdEmbedder {
    session: Session,
    backend: EmbedBackend,
    fallback_reason: Option<String>,
}

impl std::fmt::Debug for SscdEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SscdEmbedder")
            .field("backend", &self.backend)
            .field("fallback_reason", &self.fallback_reason)
            .finish_non_exhaustive()
    }
}

impl SscdEmbedder {
    /// Loads `model_path` with the requested execution provider preference.
    ///
    /// # Errors
    /// Returns [`EmbedError`] if the model is missing or no acceptable execution provider can
    /// initialize a session.
    pub fn load(model_path: &Path, pref: EpPreference) -> Result<Self, EmbedError> {
        let _ = check_explicit_model(model_path)?;
        let env = ort_env()?;
        match pref {
            EpPreference::Auto => match build_session(env, model_path, EmbedBackend::DirectMl) {
                Ok(session) => Ok(Self {
                    session,
                    backend: EmbedBackend::DirectMl,
                    fallback_reason: None,
                }),
                Err(dml_err) => {
                    let session = build_session(env, model_path, EmbedBackend::Cpu)?;
                    Ok(Self {
                        session,
                        backend: EmbedBackend::Cpu,
                        fallback_reason: Some(format!(
                            "DirectML embedder unavailable ({dml_err}); fell back to CPU"
                        )),
                    })
                }
            },
            EpPreference::DirectMl => Ok(Self {
                session: build_session(env, model_path, EmbedBackend::DirectMl)?,
                backend: EmbedBackend::DirectMl,
                fallback_reason: None,
            }),
            EpPreference::Cuda => Ok(Self {
                session: build_session(env, model_path, EmbedBackend::CudaFp32)?,
                backend: EmbedBackend::CudaFp32,
                fallback_reason: None,
            }),
            EpPreference::Cpu => Ok(Self {
                session: build_session(env, model_path, EmbedBackend::Cpu)?,
                backend: EmbedBackend::Cpu,
                fallback_reason: None,
            }),
        }
    }

    #[must_use]
    pub const fn backend(&self) -> EmbedBackend {
        self.backend
    }

    #[must_use]
    pub const fn model_id(&self) -> &'static str {
        self.backend.cache_model_id()
    }

    /// Reason why `EpPreference::Auto` fell back from DirectML to CPU, if it did.
    #[must_use]
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Runs SSCD inference on an owned contiguous batch of `count` CHW tensors (`count * 3 * 288 * 288`),
    /// returning L2-normalized 512-d embeddings.
    ///
    /// # Errors
    /// Returns [`EmbedError`] on input/output shape mismatch or ONNX Runtime failure.
    pub fn embed_batch_owned(
        &mut self,
        chw_batch: Vec<f32>,
        count: usize,
    ) -> Result<Vec<Embedding>, EmbedError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let side = EMBED_SIZE as usize;
        let expected_in = count
            .checked_mul(3)
            .and_then(|v| v.checked_mul(side))
            .and_then(|v| v.checked_mul(side))
            .ok_or(EmbedError::InvalidInput {
                expected: usize::MAX,
                got: chw_batch.len(),
            })?;
        if chw_batch.len() != expected_in {
            return Err(EmbedError::InvalidInput {
                expected: expected_in,
                got: chw_batch.len(),
            });
        }
        let input = Tensor::from_array(([count, 3, side, side], chw_batch.into_boxed_slice()))?;
        let outputs = self.session.run(ort::inputs![input])?;
        if outputs.len() < 1 {
            return Err(EmbedError::InvalidOutputShape {
                expected: count.saturating_mul(EMBED_DIM),
                got: 0,
            });
        }
        let (_, raw) = outputs[0].try_extract_tensor::<f32>()?;
        let expected_out = count
            .checked_mul(EMBED_DIM)
            .ok_or(EmbedError::InvalidOutputShape {
                expected: usize::MAX,
                got: raw.len(),
            })?;
        if raw.len() != expected_out {
            return Err(EmbedError::InvalidOutputShape {
                expected: expected_out,
                got: raw.len(),
            });
        }
        let mut results = Vec::with_capacity(count);
        for chunk in raw.as_chunks::<EMBED_DIM>().0 {
            let mut emb = *chunk;
            if !emb.iter().all(|x| x.is_finite()) {
                return Err(EmbedError::NonFiniteOutput);
            }
            l2_normalize(&mut emb);
            if !emb.iter().all(|x| x.is_finite()) {
                return Err(EmbedError::NonFiniteOutput);
            }
            results.push(emb);
        }
        Ok(results)
    }

    /// Runs SSCD inference on a borrowed contiguous batch of `count` CHW tensors.
    ///
    /// # Errors
    /// Returns [`EmbedError`] on input/output shape mismatch or ONNX Runtime failure.
    pub fn embed_batch(
        &mut self,
        chw_batch: &[f32],
        count: usize,
    ) -> Result<Vec<Embedding>, EmbedError> {
        self.embed_batch_owned(chw_batch.to_vec(), count)
    }
}

fn build_session(
    env: &ort::environment::Environment,
    model_path: &Path,
    backend: EmbedBackend,
) -> Result<Session, EmbedError> {
    let builder = Session::builder(env)?.with_optimization_level(GraphOptimizationLevel::Level3)?;
    let mut builder = match backend {
        EmbedBackend::DirectMl => builder
            .with_memory_pattern(false)?
            .with_parallel_execution(false)?
            .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])?,
        EmbedBackend::CudaFp32 => {
            crate::ai::preload_cuda_runtime();
            builder.with_execution_providers([ort::ep::CUDA::default()
                .with_tf32(false)
                .build()
                .error_on_failure()])?
        }
        EmbedBackend::Cpu => builder,
    };
    Ok(builder.commit_from_file(model_path)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn letterbox_preserves_aspect_and_pads_with_zero() {
        // 200x100 wide image -> 288x144 centered vertically (y in 72..216).
        let (nw, nh) = letterbox_dims(200, 100, EMBED_SIZE);
        assert_eq!((nw, nh), (288, 144));
        // 100x500 tall banner -> 58x288 centered horizontally.
        assert_eq!(letterbox_dims(100, 500, EMBED_SIZE), (58, 288));
        // 1x1 tiny image -> 288x288.
        assert_eq!(letterbox_dims(1, 1, EMBED_SIZE), (288, 288));

        // Solid opaque white 200x100 image.
        let img = RgbaImage {
            width: 200,
            height: 100,
            rgba: vec![255u8; 200 * 100 * 4],
        };
        let tensor = preprocess_letterbox(&img).unwrap();
        let side = EMBED_SIZE as usize;
        let plane = side * side;
        assert_eq!(tensor.len(), 3 * plane);
        // Top padding row (y = 0) must be exact 0.0 (normalized ImageNet mean).
        for c in 0..3 {
            assert_eq!(tensor[c * plane], 0.0);
            assert_eq!(tensor[c * plane + (side - 1) * side + 100], 0.0);
        }
        // Center pixel (y = 144, x = 144) must be normalized white (1.0 - mean) / std.
        let center = 144 * side + 144;
        for c in 0..3 {
            let expected = (1.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            assert!((tensor[c * plane + center] - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn transparent_pixels_composite_onto_mid_gray() {
        // Fully transparent image (alpha = 0) with arbitrary RGB must composite to mid-gray (128).
        let mut rgba = Vec::with_capacity(16 * 16 * 4);
        for i in 0..(16 * 16) {
            rgba.extend_from_slice(&[(i % 256) as u8, 250, 10, 0]);
        }
        let img = RgbaImage {
            width: 16,
            height: 16,
            rgba,
        };
        let tensor = preprocess_letterbox(&img).unwrap();
        let plane = (EMBED_SIZE as usize) * (EMBED_SIZE as usize);
        let mid = 144 * (EMBED_SIZE as usize) + 144;
        for c in 0..3 {
            let expected = (128.0 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            assert!((tensor[c * plane + mid] - expected).abs() < 1e-3);
        }
    }

    #[test]
    fn embedding_blob_round_trips_and_rejects_non_finite() {
        let mut emb = [0.0f32; EMBED_DIM];
        for (i, x) in emb.iter_mut().enumerate() {
            *x = (i as f32 - 256.0) / 512.0;
        }
        l2_normalize(&mut emb);
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        let blob = encode_embedding(&emb);
        assert_eq!(blob.len(), BLOB_LEN);
        assert_eq!(decode_embedding(&blob), Some(emb));

        // Corrupt version byte.
        let mut bad_ver = blob.clone();
        bad_ver[0] = 99;
        assert_eq!(decode_embedding(&bad_ver), None);

        // NaN inside payload must be rejected.
        let mut with_nan = blob;
        with_nan[1..5].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(decode_embedding(&with_nan), None);

        // Zero vector stays zero (never NaN).
        let mut zero = [0.0f32; EMBED_DIM];
        l2_normalize(&mut zero);
        assert!(zero.iter().all(|&x| x == 0.0));

        // Infinite vector must not turn into NaN (`Inf * 0.0`).
        let mut inf = [0.0f32; EMBED_DIM];
        inf[0] = f32::INFINITY;
        l2_normalize(&mut inf);
        assert_eq!(inf[0], f32::INFINITY);
        assert!(inf[1..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn discover_model_rejects_directories() {
        let dir = std::env::temp_dir();
        assert!(matches!(
            discover_model(Some(&dir)),
            Err(EmbedError::ModelNotFound(_))
        ));
    }

    #[test]
    fn ep_preference_parsing_and_cache_ids() {
        assert_eq!(EpPreference::parse("auto"), Some(EpPreference::Auto));
        assert_eq!(EpPreference::parse("DML"), Some(EpPreference::DirectMl));
        assert_eq!(
            EpPreference::parse("directml"),
            Some(EpPreference::DirectMl)
        );
        assert_eq!(EpPreference::parse("cuda"), Some(EpPreference::Cuda));
        assert_eq!(EpPreference::parse("cpu"), Some(EpPreference::Cpu));
        assert_eq!(EpPreference::parse("metal"), None);
        assert_ne!(
            EmbedBackend::DirectMl.cache_model_id(),
            EmbedBackend::Cpu.cache_model_id()
        );
        assert_ne!(
            EmbedBackend::DirectMl.cache_model_id(),
            EmbedBackend::CudaFp32.cache_model_id()
        );
    }

    proptest! {
        #[test]
        fn decode_embedding_never_panics(data in proptest::collection::vec(any::<u8>(), 0..2100)) {
            let _ = decode_embedding(&data);
        }
    }
}
