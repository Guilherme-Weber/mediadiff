//! Stage 3 exact f16 GPU neighbor search, f32 CPU re-scoring, CSLS local scaling, and
//! deterministic candidate pair union (`SSCD >= 0.5 || best_hamming8(pHash) <= 48`).
//!
//! Decisions from Stage 0 spikes c and d (`docs/spikes/03-inference.md`, `04-corpus.md`):
//! - Approximate indexes (HNSW / `usearch`) miss 3–5% of real near-copies and are not adopted.
//! - Exact f16 top-k on the GPU (base vectors transposed in VRAM chunks of up to 250,000,
//!   query batches of 256) with exact f32 dot-product re-scoring on the CPU reaches ~19,700
//!   queries/s on CUDA (~51 s for 1M x 1M) and falls back cleanly to DirectML or exact CPU.
//! - ONNX graphs for the GPU top-k pass are synthesized directly in memory in pure Rust
//!   (no Python dependency, no temporary files on disk). For DirectML, a 2-stage blocked TopK
//!   graph avoids DirectML's slow single-row TopK over 250,000 columns while remaining
//!   mathematically exact.
//! - Candidate union: `SSCD cosine >= 0.5` OR `best_hamming8(pHash) <= 48` keeps 99.9% of
//!   greens and 97.4% of yellows on the labeled corpus.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use half::f16;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use rayon::prelude::*;

use crate::embed::{EMBED_DIM, Embedding, ort_env};
use crate::features::ImageFeatures;
use crate::paths::path_key;
use crate::phash::{self, Hash8};

/// Default number of nearest neighbors retrieved per image in the embedding search.
pub const DEFAULT_TOP_K: usize = 32;

/// Default maximum pHash8 neighbors retained per image during the upper-triangle scan.
/// Bounds memory to `O(N * DEFAULT_PHASH_TOP_K)` even on large clusters of flat game sprites.
pub const DEFAULT_PHASH_TOP_K: usize = 64;

/// Default minimum exact f32 SSCD cosine similarity for candidate proposal (Spike d).
pub const DEFAULT_MIN_COSINE: f32 = 0.5;

/// Default maximum 8-orientation 256-bit pHash Hamming distance for candidate proposal (Spike d).
pub const DEFAULT_MAX_PHASH: u32 = 48;

/// Maximum base vectors per GPU chunk (~256 MiB as f16 `[512, 250_000]`).
pub const DEFAULT_CHUNK_SIZE: usize = 250_000;

/// Default query batch size for GPU top-k (Spike c optimal on CUDA & DirectML).
pub const DEFAULT_QUERY_BATCH: usize = 256;

/// Vector count below which exact CPU f32 search is used directly (faster than GPU session setup).
pub const DEFAULT_GPU_THRESHOLD: usize = 512;

/// Number of non-self nearest neighbors averaged for CSLS neighborhood density `r_T(x)`.
pub const CSLS_NEIGHBORS: usize = 10;

/// Block width for the 2-stage DirectML blocked TopK graph.
const DML_BLOCK_SIZE: usize = 512;

/// Execution provider preference for exact neighbor search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KnnEpPreference {
    /// Try CUDA first, fall back to DirectML, then exact CPU.
    #[default]
    Auto,
    /// Require CUDA.
    Cuda,
    /// Require DirectML.
    DirectMl,
    /// Force exact CPU f32 search.
    Cpu,
}

impl KnnEpPreference {
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cuda" => Some(Self::Cuda),
            "dml" | "directml" => Some(Self::DirectMl),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::DirectMl => "dml",
            Self::Cpu => "cpu",
        }
    }
}

/// Active backend that executed the neighbor search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnnBackend {
    Cuda,
    DirectMl,
    Cpu,
}

impl KnnBackend {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::DirectMl => "dml",
            Self::Cpu => "cpu",
        }
    }
}

/// Options controlling Stage 3 candidate generation.
#[derive(Debug, Clone, Copy)]
pub struct KnnOptions {
    pub ep: KnnEpPreference,
    pub top_k: usize,
    pub min_cosine: f32,
    pub max_phash: u32,
    /// Maximum pHash8 neighbors retained per canonical item (`0` disables pHash8 scan).
    pub phash_top_k: usize,
    pub chunk_size: usize,
    pub query_batch: usize,
    /// Use 2-stage blocked TopK graph on DirectML for large chunks.
    pub dml_blocked_topk: bool,
    /// Minimum number of embedded items before using GPU in `Auto` mode.
    pub gpu_threshold: usize,
    /// Exclude pairs already grouped together by Stage 2 `same_pixels`.
    pub skip_same_pixels: bool,
}

impl Default for KnnOptions {
    fn default() -> Self {
        Self {
            ep: KnnEpPreference::Auto,
            top_k: DEFAULT_TOP_K,
            min_cosine: DEFAULT_MIN_COSINE,
            max_phash: DEFAULT_MAX_PHASH,
            phash_top_k: DEFAULT_PHASH_TOP_K,
            chunk_size: DEFAULT_CHUNK_SIZE,
            query_batch: DEFAULT_QUERY_BATCH,
            dml_blocked_topk: true,
            gpu_threshold: DEFAULT_GPU_THRESHOLD,
            skip_same_pixels: true,
        }
    }
}

/// Which candidate generator(s) proposed a pair.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CandidateSources {
    pub from_sscd: bool,
    pub from_phash: bool,
}

/// One candidate pair of distinct image contents proposed for Stage 4 pixel verification.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidatePair {
    pub hash_a: [u8; 32],
    pub hash_b: [u8; 32],
    pub rep_a: Arc<Path>,
    pub rep_b: Arc<Path>,
    /// Exact f32 SSCD cosine similarity (present when both items have embeddings).
    pub sscd_cosine: Option<f32>,
    /// CSLS-adjusted score `2 * cos(a, b) - r(a) - r(b)` (present when both items have embeddings).
    pub sscd_csls: Option<f32>,
    /// Minimum 256-bit pHash Hamming distance across all 8 orientations (`0..=256`).
    pub phash_best8: u32,
    /// Best orientation index `0..8` of `b` relative to `a` according to pHash.
    pub phash_orient: u8,
    /// Which signal(s) proposed this pair.
    pub sources: CandidateSources,
}

/// Input descriptor for one distinct image content entering Stage 3 candidate search.
pub struct SearchItem<'a> {
    pub hash: [u8; 32],
    pub representative: &'a Path,
    pub features: &'a ImageFeatures,
    pub embedding: Option<&'a Embedding>,
}

/// Summary metrics of Stage 3 neighbor search.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct KnnStats {
    pub backend: Option<KnnBackend>,
    pub embedded_items: u64,
    pub phash_items: u64,
    pub sscd_pairs: u64,
    pub phash_pairs: u64,
    pub total_pairs: u64,
    pub elapsed: Duration,
}

/// Output of [`find_candidates`].
#[derive(Debug, Default)]
pub struct KnnOutcome {
    pub candidates: Vec<CandidatePair>,
    pub stats: KnnStats,
    /// Populated when `KnnEpPreference::Auto` fell back from CUDA to DirectML or CPU.
    pub fallback_reason: Option<String>,
    pub cancelled: bool,
}

/// Errors from GPU neighbor search.
#[derive(Debug)]
pub enum KnnError {
    Ort(String),
}

impl std::fmt::Display for KnnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ort(e) => write!(f, "neighbor search ONNX Runtime error: {e}"),
        }
    }
}

impl std::error::Error for KnnError {}

impl<R> From<ort::Error<R>> for KnnError {
    fn from(e: ort::Error<R>) -> Self {
        Self::Ort(e.to_string())
    }
}

/// Exact `f32` dot product of two 512-d unit vectors (cosine similarity).
#[must_use]
pub fn dot_f32(a: &Embedding, b: &Embedding) -> f32 {
    // 4-way unrolled accumulation lets LLVM emit AVX2 FMA on Zen 3 without unsafe intrinsics.
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i < EMBED_DIM {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    (s0 + s1) + (s2 + s3)
}

/// Runs exact top-k neighbor search (SSCD embeddings) and parallel 8-orientation pHash scan,
/// returning the deterministic candidate union.
///
/// # Errors
/// Returns [`KnnError`] only when an explicitly requested GPU backend (`Cuda` or `DirectMl`)
/// cannot initialize or fails during execution. In `Auto` mode, failures fall back down the
/// `CUDA -> DirectML -> CPU` chain.
pub fn find_candidates(
    items: &[SearchItem<'_>],
    opts: &KnnOptions,
    cancel: &AtomicBool,
) -> Result<KnnOutcome, KnnError> {
    let t0 = Instant::now();
    let mut outcome = KnnOutcome::default();
    outcome.stats.phash_items = items.len() as u64;
    if items.len() < 2 {
        outcome.stats.elapsed = t0.elapsed();
        return Ok(outcome);
    }

    // 0. Canonical ordering by (path_key, hash): guarantees deterministic candidate pairs
    //    independent of input order and ensures `phash_candidates` evaluates every pair in its
    //    final `(rep_a, rep_b)` direction (no asymmetric swap after thresholding).
    let mut keys_order: Vec<(String, usize)> = items
        .iter()
        .enumerate()
        .map(|(i, it)| (path_key(it.representative), i))
        .collect();
    keys_order.sort_by(|(ka, ia), (kb, ib)| {
        ka.cmp(kb)
            .then_with(|| items[*ia].hash.cmp(&items[*ib].hash))
    });
    let ordered: Vec<&SearchItem<'_>> = keys_order.into_iter().map(|(_, i)| &items[i]).collect();

    // 1. Collect embedded items and build index mapping between canonical `ordered` and `vectors`.
    let mut emb_to_item: Vec<usize> = Vec::new();
    let mut item_to_emb: Vec<Option<usize>> = vec![None; ordered.len()];
    let mut vectors: Vec<Embedding> = Vec::new();
    for (idx, item) in ordered.iter().enumerate() {
        if let Some(emb) = item.embedding {
            let eidx = vectors.len();
            item_to_emb[idx] = Some(eidx);
            emb_to_item.push(idx);
            vectors.push(*emb);
        }
    }
    outcome.stats.embedded_items = vectors.len() as u64;

    // 2. Exact embedding top-k search + exact f32 CPU re-scoring + CSLS neighborhood means.
    let mut sscd_pairs: HashMap<(usize, usize), f32> = HashMap::new();
    let mut csls_means: Vec<f32> = vec![0.0; vectors.len()];
    if vectors.len() >= 2 && opts.top_k > 0 {
        let k_query = opts
            .top_k
            .max(CSLS_NEIGHBORS)
            .saturating_add(1)
            .min(vectors.len());
        let topk = search_topk_vectors(&vectors, k_query, opts, cancel)?;
        let raw_neighbors = topk.neighbors;
        outcome.stats.backend = Some(topk.backend);
        outcome.fallback_reason = topk.fallback_reason;
        if cancel.load(Ordering::Relaxed) {
            outcome.cancelled = true;
            outcome.stats.elapsed = t0.elapsed();
            return Ok(outcome);
        }

        // Exact f32 re-scoring on CPU, excluding self and computing CSLS means.
        for (ei, neighs) in raw_neighbors.iter().enumerate() {
            let mut exact: Vec<(f32, usize)> = Vec::with_capacity(neighs.len());
            for &ej in neighs {
                if ej == ei || ej >= vectors.len() {
                    continue;
                }
                let cos = dot_f32(&vectors[ei], &vectors[ej]);
                if cos.is_finite() {
                    exact.push((cos, ej));
                }
            }
            exact.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            exact.dedup_by_key(|x| x.1);
            let m = exact.len().min(CSLS_NEIGHBORS);
            if m > 0 {
                let sum: f32 = exact[..m].iter().map(|x| x.0).sum();
                csls_means[ei] = sum / m as f32;
            }
            let ia = emb_to_item[ei];
            for &(cos, ej) in exact.iter().take(opts.top_k) {
                if cos < opts.min_cosine {
                    break;
                }
                let ib = emb_to_item[ej];
                let pair = if ia < ib { (ia, ib) } else { (ib, ia) };
                sscd_pairs.entry(pair).or_insert(cos);
            }
        }
    }
    outcome.stats.sscd_pairs = sscd_pairs.len() as u64;
    if cancel.load(Ordering::Relaxed) {
        outcome.cancelled = true;
        outcome.stats.elapsed = t0.elapsed();
        return Ok(outcome);
    }

    // 3. Parallel 8-orientation pHash scan (best_hamming8 <= max_phash, bounded per item).
    let phash_list: Vec<(usize, usize, u32, u8)> =
        phash_candidates(&ordered, opts.max_phash, opts.phash_top_k, cancel);
    if cancel.load(Ordering::Relaxed) {
        outcome.cancelled = true;
        outcome.stats.elapsed = t0.elapsed();
        return Ok(outcome);
    }
    outcome.stats.phash_pairs = phash_list.len() as u64;

    // 4. Deterministic union of SSCD and pHash8 candidates.
    type MergedEntry = (CandidateSources, Option<(u32, u8)>);
    let mut merged: BTreeMap<(usize, usize), MergedEntry> = BTreeMap::new();
    for &(ia, ib) in sscd_pairs.keys() {
        merged.insert(
            (ia, ib),
            (
                CandidateSources {
                    from_sscd: true,
                    from_phash: false,
                },
                None,
            ),
        );
    }
    for (ia, ib, dist, orient) in phash_list {
        merged
            .entry((ia, ib))
            .and_modify(|(src, ph)| {
                src.from_phash = true;
                *ph = Some((dist, orient));
            })
            .or_insert((
                CandidateSources {
                    from_sscd: false,
                    from_phash: true,
                },
                Some((dist, orient)),
            ));
    }

    let rep_arcs: Vec<Arc<Path>> = ordered
        .iter()
        .map(|it| Arc::<Path>::from(it.representative))
        .collect();
    let mut candidates = Vec::with_capacity(merged.len());
    for ((ia, ib), (sources, cached_ph)) in merged {
        let a = ordered[ia];
        let b = ordered[ib];
        if a.hash == b.hash {
            continue;
        }
        if opts.skip_same_pixels
            && let (Some(pa), Some(pb)) = (a.features.pixel_hash, b.features.pixel_hash)
            && pa == pb
            && a.features.attrs.can_be_green(&b.features.attrs)
        {
            continue;
        }
        // `ia < ib` is already in canonical `(path_key, hash)` order.
        let (phash_best8, phash_orient) = cached_ph.unwrap_or_else(|| {
            phash::best_hamming8_with_orient(&a.features.phash8, &b.features.phash8)
        });
        let (sscd_cosine, sscd_csls) = match (item_to_emb[ia], item_to_emb[ib]) {
            (Some(ea), Some(eb)) => {
                let cos = sscd_pairs
                    .get(&(ia, ib))
                    .copied()
                    .unwrap_or_else(|| dot_f32(&vectors[ea], &vectors[eb]));
                let csls = 2.0 * cos - csls_means[ea] - csls_means[eb];
                (Some(cos), Some(csls))
            }
            _ => (None, None),
        };
        candidates.push(CandidatePair {
            hash_a: a.hash,
            hash_b: b.hash,
            rep_a: Arc::clone(&rep_arcs[ia]),
            rep_b: Arc::clone(&rep_arcs[ib]),
            sscd_cosine,
            sscd_csls,
            phash_best8,
            phash_orient,
            sources,
        });
    }

    candidates.sort_by(|x, y| {
        let cx = x.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
        let cy = y.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
        cy.total_cmp(&cx)
            .then_with(|| x.phash_best8.cmp(&y.phash_best8))
            .then_with(|| x.hash_a.cmp(&y.hash_a))
            .then_with(|| x.hash_b.cmp(&y.hash_b))
    });

    outcome.stats.total_pairs = candidates.len() as u64;
    outcome.stats.elapsed = t0.elapsed();
    outcome.candidates = candidates;
    Ok(outcome)
}

/// Result of [`search_topk_vectors`].
#[derive(Debug)]
pub struct TopKResult {
    pub backend: KnnBackend,
    pub neighbors: Vec<Vec<usize>>,
    pub fallback_reason: Option<String>,
}

/// Runs exact top-k search across `vectors` using the configured backend strategy.
///
/// # Errors
/// Returns [`KnnError`] if an explicit GPU backend fails.
pub fn search_topk_vectors(
    vectors: &[Embedding],
    k: usize,
    opts: &KnnOptions,
    cancel: &AtomicBool,
) -> Result<TopKResult, KnnError> {
    let n = vectors.len();
    if n == 0 || k == 0 {
        return Ok(TopKResult {
            backend: KnnBackend::Cpu,
            neighbors: vec![Vec::new(); n],
            fallback_reason: None,
        });
    }
    let k = k.min(n);
    match opts.ep {
        KnnEpPreference::Cpu => Ok(TopKResult {
            backend: KnnBackend::Cpu,
            neighbors: topk_cpu(vectors, k, cancel),
            fallback_reason: None,
        }),
        KnnEpPreference::Cuda => Ok(TopKResult {
            backend: KnnBackend::Cuda,
            neighbors: topk_gpu(vectors, k, KnnBackend::Cuda, opts, cancel)?,
            fallback_reason: None,
        }),
        KnnEpPreference::DirectMl => Ok(TopKResult {
            backend: KnnBackend::DirectMl,
            neighbors: topk_gpu(vectors, k, KnnBackend::DirectMl, opts, cancel)?,
            fallback_reason: None,
        }),
        KnnEpPreference::Auto => {
            if n < opts.gpu_threshold {
                return Ok(TopKResult {
                    backend: KnnBackend::Cpu,
                    neighbors: topk_cpu(vectors, k, cancel),
                    fallback_reason: None,
                });
            }
            match topk_gpu(vectors, k, KnnBackend::Cuda, opts, cancel) {
                Ok(neighbors) => Ok(TopKResult {
                    backend: KnnBackend::Cuda,
                    neighbors,
                    fallback_reason: None,
                }),
                Err(cuda_err) => match topk_gpu(vectors, k, KnnBackend::DirectMl, opts, cancel) {
                    Ok(neighbors) => Ok(TopKResult {
                        backend: KnnBackend::DirectMl,
                        neighbors,
                        fallback_reason: Some(format!(
                            "CUDA kNN unavailable ({cuda_err}); fell back to DirectML"
                        )),
                    }),
                    Err(dml_err) => Ok(TopKResult {
                        backend: KnnBackend::Cpu,
                        neighbors: topk_cpu(vectors, k, cancel),
                        fallback_reason: Some(format!(
                            "CUDA ({cuda_err}) and DirectML ({dml_err}) kNN unavailable; fell back to CPU"
                        )),
                    }),
                },
            }
        }
    }
}

/// Exact f32 brute-force top-k search on the CPU (Rayon parallel).
#[must_use]
pub fn topk_cpu(vectors: &[Embedding], k: usize, cancel: &AtomicBool) -> Vec<Vec<usize>> {
    let n = vectors.len();
    let k = k.min(n);
    if n == 0 || k == 0 {
        return vec![Vec::new(); n];
    }
    (0..n)
        .into_par_iter()
        .map(|i| {
            if cancel.load(Ordering::Relaxed) {
                return Vec::new();
            }
            let qi = &vectors[i];
            let mut best: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
            for (j, vj) in vectors.iter().enumerate() {
                let s = dot_f32(qi, vj);
                if !s.is_finite() {
                    continue;
                }
                if best.len() < k || s > best[k - 1].0 {
                    let pos = best.partition_point(|&(x, _)| x >= s);
                    best.insert(pos, (s, j));
                    best.truncate(k);
                }
            }
            best.into_iter().map(|(_, idx)| idx).collect()
        })
        .collect()
}

/// Exact f16 chunked top-k search on GPU via ONNX Runtime (CUDA or DirectML).
fn topk_gpu(
    vectors: &[Embedding],
    k: usize,
    backend: KnnBackend,
    opts: &KnnOptions,
    cancel: &AtomicBool,
) -> Result<Vec<Vec<usize>>, KnnError> {
    let env = ort_env().map_err(|e| KnnError::Ort(e.to_string()))?;
    let n = vectors.len();
    // Keep each ONNX ModelProto tensor well below libprotobuf's 2 GiB limit
    // (1_000_000 * 512 * 2 bytes = ~1 GiB fp16 payload).
    const MAX_GPU_CHUNK: usize = 1_000_000;
    let chunk_size = opts.chunk_size.max(k).clamp(1, MAX_GPU_CHUNK);
    let batch_size = opts.query_batch.max(1);

    // Keep merged top-k (score, global_index) per query across chunks.
    let mut best: Vec<Vec<(f32, usize)>> = vec![Vec::with_capacity(k * 2); n];

    for chunk_start in (0..n).step_by(chunk_size) {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let chunk_end = (chunk_start + chunk_size).min(n);
        let chunk_slice = &vectors[chunk_start..chunk_end];
        let chunk_len = chunk_slice.len();
        let k_chunk = k.min(chunk_len);

        // Use 2-stage blocked TopK on DirectML when the chunk is wide enough to benefit.
        let use_blocked = backend == KnnBackend::DirectMl
            && opts.dml_blocked_topk
            && chunk_len >= DML_BLOCK_SIZE * 4
            && k_chunk <= DML_BLOCK_SIZE;
        let proto = if use_blocked {
            build_blocked_topk_onnx(chunk_slice, k_chunk, DML_BLOCK_SIZE)
        } else {
            build_topk_onnx(chunk_slice, k_chunk)
        };

        let mut session = build_knn_session(env, &proto, backend)?;
        drop(proto);

        for q_start in (0..n).step_by(batch_size) {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let b = (q_start + batch_size).min(n) - q_start;
            let mut q_buf: Vec<f32> = Vec::with_capacity(b * EMBED_DIM);
            for v in &vectors[q_start..q_start + b] {
                q_buf.extend_from_slice(v);
            }
            let q_tensor = Tensor::from_array(([b, EMBED_DIM], q_buf.into_boxed_slice()))?;
            let outputs = session.run(ort::inputs![q_tensor])?;
            if outputs.len() < 2 {
                return Err(KnnError::Ort(format!(
                    "expected 2 top-k outputs, got {}",
                    outputs.len()
                )));
            }
            let (_, scores) = outputs[0].try_extract_tensor::<f32>()?;
            let (_, indices) = outputs[1].try_extract_tensor::<i64>()?;
            let expected = b * k_chunk;
            if scores.len() != expected || indices.len() != expected {
                return Err(KnnError::Ort(format!(
                    "unexpected top-k output size: expected {expected}, got scores={} indices={}",
                    scores.len(),
                    indices.len()
                )));
            }

            for r in 0..b {
                let q_idx = q_start + r;
                let row = &mut best[q_idx];
                let base_off = r * k_chunk;
                for j in 0..k_chunk {
                    let local_idx = indices[base_off + j];
                    if local_idx < 0 {
                        continue;
                    }
                    let local_us = local_idx as usize;
                    if local_us >= chunk_len {
                        // Ignore padded columns from 2-stage blocked TopK.
                        continue;
                    }
                    let global_idx = chunk_start + local_us;
                    // Re-score immediately in exact f32 so multi-chunk merges never break f16 ties
                    // in favor of earlier chunks.
                    let score = dot_f32(&vectors[q_idx], &vectors[global_idx]);
                    if score.is_finite() {
                        row.push((score, global_idx));
                    }
                }
                if row.len() > k {
                    row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    row.truncate(k);
                }
            }
        }
        // Explicitly drop the session before creating the next chunk to keep VRAM bounded.
        drop(session);
    }

    Ok(best
        .into_iter()
        .map(|mut row| {
            row.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            row.truncate(k);
            row.into_iter().map(|(_, idx)| idx).collect()
        })
        .collect())
}

fn build_knn_session(
    env: &ort::environment::Environment,
    proto: &[u8],
    backend: KnnBackend,
) -> Result<Session, KnnError> {
    let builder = Session::builder(env)?.with_optimization_level(GraphOptimizationLevel::Level3)?;
    let mut builder = match backend {
        KnnBackend::Cuda => builder
            .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])?,
        KnnBackend::DirectMl => builder
            .with_memory_pattern(false)?
            .with_parallel_execution(false)?
            .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])?,
        KnnBackend::Cpu => builder,
    };
    Ok(builder.commit_from_memory(proto)?)
}

/// 25 disjoint bit-slices covering all 256 bits of a [`Hash256`] (`[u64; 4]`):
/// `(word_idx, bit_shift, width_bits)`.
///
/// By the pigeonhole principle, any two 256-bit hashes with Hamming distance `<= max_dist` must
/// share at least one of these 25 slices within Hamming distance `floor(max_dist / 25)`:
/// - `max_dist <= 24`: exact slice match (`sub_r = 0`, 25 bucket probes per query);
/// - `25 <= max_dist <= 49` (includes default `48`): `<= 1` bit flip (`sub_r = 1`).
const MIH_SLICES: [(usize, u32, u32); 25] = [
    // Word 0 (64 bits = 4x11 + 2x10)
    (0, 0, 11),
    (0, 11, 11),
    (0, 22, 11),
    (0, 33, 11),
    (0, 44, 10),
    (0, 54, 10),
    // Word 1 (64 bits = 4x11 + 2x10)
    (1, 0, 11),
    (1, 11, 11),
    (1, 22, 11),
    (1, 33, 11),
    (1, 44, 10),
    (1, 54, 10),
    // Word 2 (64 bits = 4x11 + 2x10)
    (2, 0, 11),
    (2, 11, 11),
    (2, 22, 11),
    (2, 33, 11),
    (2, 44, 10),
    (2, 54, 10),
    // Word 3 (64 bits = 1x10 + 6x9)
    (3, 0, 10),
    (3, 10, 9),
    (3, 19, 9),
    (3, 28, 9),
    (3, 37, 9),
    (3, 46, 9),
    (3, 55, 9),
];

/// Minimum unique hash count above which exact Multi-Index Hashing beats linear `XOR+popcnt` scan.
const MIH_MIN_ITEMS: usize = 2_048;

#[inline]
fn mih_key(h: &phash::Hash256, slice_idx: usize) -> usize {
    let (word, shift, width) = MIH_SLICES[slice_idx];
    let mask = (1u64 << width) - 1;
    ((h[word] >> shift) & mask) as usize
}

#[inline]
fn insert_row_best(row_best: &mut Vec<(u32, usize, u8)>, cap: usize, d: u32, j: usize, o: u8) {
    if row_best.len() < cap {
        let pos = row_best.partition_point(|&(bd, bj, _)| (bd, bj) < (d, j));
        row_best.insert(pos, (d, j, o));
    } else {
        let last = row_best[cap - 1];
        if (d, j) < (last.0, last.1) {
            let pos = row_best.partition_point(|&(bd, bj, _)| (bd, bj) < (d, j));
            row_best.insert(pos, (d, j, o));
            row_best.truncate(cap);
        }
    }
}

/// Parallel exact Multi-Index Hashing over 25 disjoint substrings of `Hash256` (exact for
/// `max_dist <= 49`, matching [`phash_candidates_linear`] bit-for-bit).
fn phash_candidates_mih(
    hashes: &[Hash8],
    max_dist: u32,
    per_item_cap: usize,
    cancel: &AtomicBool,
) -> Vec<(usize, usize, u32, u8)> {
    let n = hashes.len();
    let sub_r = max_dist / (MIH_SLICES.len() as u32);
    debug_assert!(sub_r <= 1);

    // Build 25 compact CSR bucket tables in parallel across all 8 orientations per row.
    // `offsets[k]..offsets[k+1]` holds row indices `j` whose `hashes[j][o]` hashes to bucket `k`.
    let tables: Vec<(Vec<u32>, Vec<u32>)> = (0..MIH_SLICES.len())
        .into_par_iter()
        .map(|s| {
            let width = MIH_SLICES[s].2;
            let buckets = 1usize << width;
            let mut counts = vec![0u32; buckets + 1];
            for h8 in hashes {
                for h in h8 {
                    counts[mih_key(h, s) + 1] += 1;
                }
            }
            for b in 1..=buckets {
                counts[b] += counts[b - 1];
            }
            let total = counts[buckets] as usize;
            let mut write_pos = counts[..buckets].to_vec();
            let mut entries = vec![0u32; total];
            for (j, h8) in hashes.iter().enumerate() {
                let ju = j as u32;
                for h in h8 {
                    let k = mih_key(h, s);
                    let p = write_pos[k] as usize;
                    entries[p] = ju;
                    write_pos[k] += 1;
                }
            }
            (counts, entries)
        })
        .collect();

    const ROW_BLOCK: usize = 64;
    let blocks: Vec<usize> = (0..n).step_by(ROW_BLOCK).collect();
    let mut pairs: Vec<(usize, usize, u32, u8)> = blocks
        .into_par_iter()
        .flat_map_iter(|start| {
            let mut local = Vec::new();
            if cancel.load(Ordering::Relaxed) {
                return local;
            }
            let end = (start + ROW_BLOCK).min(n);
            let mut row_best: Vec<(u32, usize, u8)> = Vec::with_capacity(per_item_cap.min(256) + 1);
            let mut seen = vec![0u32; n];
            let mut epoch = 0u32;
            for i in start..end {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                epoch = epoch.wrapping_add(1);
                if epoch == 0 {
                    seen.fill(0);
                    epoch = 1;
                }
                seen[i] = epoch;
                row_best.clear();
                let hi = &hashes[i];
                let q = &hi[0];

                for (s, (offsets, entries)) in tables.iter().enumerate() {
                    let base_key = mih_key(q, s);
                    let width = MIH_SLICES[s].2;
                    // Probe exact bucket (`flip == width`) and optionally 1-bit neighbors.
                    let flip_end = if sub_r == 0 { 0 } else { width };
                    for step in 0..=flip_end {
                        let key = if step == 0 {
                            base_key
                        } else {
                            base_key ^ (1usize << (step - 1))
                        };
                        let lo = offsets[key] as usize;
                        let hi_idx = offsets[key + 1] as usize;
                        for &ju in &entries[lo..hi_idx] {
                            let j = ju as usize;
                            if seen[j] == epoch {
                                continue;
                            }
                            seen[j] = epoch;
                            let (d, o) = phash::best_hamming8_with_orient(hi, &hashes[j]);
                            if d <= max_dist {
                                insert_row_best(&mut row_best, per_item_cap, d, j, o);
                            }
                        }
                    }
                }
                for &(d, j, o) in &row_best {
                    if i < j {
                        local.push((i, j, d, o));
                    } else {
                        let (cd, co) = phash::best_hamming8_with_orient(&hashes[j], hi);
                        local.push((j, i, cd, co));
                    }
                }
            }
            local
        })
        .collect();
    pairs.sort_unstable_by_key(|&(a, b, _, _)| (a, b));
    pairs.dedup_by_key(|p| (p.0, p.1));
    pairs
}

fn phash_candidates_linear(
    hashes: &[Hash8],
    max_dist: u32,
    per_item_cap: usize,
    cancel: &AtomicBool,
) -> Vec<(usize, usize, u32, u8)> {
    let n = hashes.len();
    const ROW_BLOCK: usize = 64;
    let blocks: Vec<usize> = (0..n).step_by(ROW_BLOCK).collect();
    let mut pairs: Vec<(usize, usize, u32, u8)> = blocks
        .into_par_iter()
        .flat_map_iter(|start| {
            let mut local = Vec::new();
            if cancel.load(Ordering::Relaxed) {
                return local;
            }
            let end = (start + ROW_BLOCK).min(n);
            let mut row_best: Vec<(u32, usize, u8)> = Vec::with_capacity(per_item_cap.min(256) + 1);
            for i in start..end {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                row_best.clear();
                let hi = &hashes[i];
                for (j, hj) in hashes.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let (d, o) = phash::best_hamming8_with_orient(hi, hj);
                    if d <= max_dist {
                        insert_row_best(&mut row_best, per_item_cap, d, j, o);
                    }
                }
                for &(d, j, o) in &row_best {
                    if i < j {
                        local.push((i, j, d, o));
                    } else {
                        let (cd, co) = phash::best_hamming8_with_orient(&hashes[j], hi);
                        local.push((j, i, cd, co));
                    }
                }
            }
            local
        })
        .collect();
    pairs.sort_unstable_by_key(|&(a, b, _, _)| (a, b));
    pairs.dedup_by_key(|p| (p.0, p.1));
    pairs
}

/// Parallel symmetric search for pairs with `best_hamming8(phash8[i], phash8[j]) <= max_dist`,
/// retaining up to `per_item_cap` closest matches per query `i` to bound memory on dense clusters
/// without starving later rows behind dense hubs, then deduplicating to canonical `ia < ib`.
///
/// Uses exact Multi-Index Hashing (`MIH`, 25 disjoint slices) for large collections with
/// `max_dist <= 49` and falls back to linear scan for small inputs or looser radii.
///
/// Expects `items` already sorted in canonical `(path_key, hash)` order.
fn phash_candidates(
    items: &[&SearchItem<'_>],
    max_dist: u32,
    per_item_cap: usize,
    cancel: &AtomicBool,
) -> Vec<(usize, usize, u32, u8)> {
    let n = items.len();
    if n < 2 || per_item_cap == 0 {
        return Vec::new();
    }
    let hashes: Vec<Hash8> = items.iter().map(|it| it.features.phash8).collect();
    if n >= MIH_MIN_ITEMS && max_dist <= 49 {
        phash_candidates_mih(&hashes, max_dist, per_item_cap, cancel)
    } else {
        phash_candidates_linear(&hashes, max_dist, per_item_cap, cancel)
    }
}

// ---- Pure-Rust ONNX protobuf builder (opset 17, IR 9) --------------------------------------

const ONNX_FLOAT: i32 = 1;
const ONNX_INT64: i32 = 7;
const ONNX_FLOAT16: i32 = 10;
const ATTR_INT: i32 = 2;

/// Builds an in-memory ONNX `ModelProto` (IR 9, opset 17) performing:
/// `query [batch, 512] f32 -> Cast f16 -> MatMul(q16, base_t) -> Cast f32 -> TopK(k, axis=1)`.
#[must_use]
pub fn build_topk_onnx(base_rows: &[Embedding], k: usize) -> Vec<u8> {
    let n = base_rows.len().max(1);
    let k = k.clamp(1, n);
    let k_bytes = (k as i64).to_le_bytes();
    let raw_len = EMBED_DIM * n * 2;

    let mut graph = Vec::with_capacity(raw_len + 2048);
    // Nodes
    pb_msg(
        &mut graph,
        1,
        &encode_node(
            &["query"],
            &["q16"],
            "Cast",
            &[("to", i64::from(ONNX_FLOAT16))],
        ),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(&["q16", "base_t"], &["s16"], "MatMul", &[]),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(&["s16"], &["s32"], "Cast", &[("to", i64::from(ONNX_FLOAT))]),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(
            &["s32", "k"],
            &["scores", "indices"],
            "TopK",
            &[("axis", 1)],
        ),
    );
    // Graph name
    pb_str(&mut graph, 2, "knn_chunk");
    // Initializers (stream transposed f16 directly into `graph` to avoid duplicate 256 MiB buffers)
    pb_f16_transposed_tensor_field(&mut graph, 5, "base_t", base_rows, n);
    pb_msg(
        &mut graph,
        5,
        &encode_tensor("k", &[1], ONNX_INT64, &k_bytes),
    );
    // Inputs / Outputs
    pb_msg(
        &mut graph,
        11,
        &encode_value_info(
            "query",
            ONNX_FLOAT,
            &[Dim::Param("batch"), Dim::Val(EMBED_DIM as i64)],
        ),
    );
    pb_msg(
        &mut graph,
        12,
        &encode_value_info(
            "scores",
            ONNX_FLOAT,
            &[Dim::Param("batch"), Dim::Val(k as i64)],
        ),
    );
    pb_msg(
        &mut graph,
        12,
        &encode_value_info(
            "indices",
            ONNX_INT64,
            &[Dim::Param("batch"), Dim::Val(k as i64)],
        ),
    );

    wrap_model_proto(&graph)
}

/// Builds an in-memory ONNX `ModelProto` (IR 9, opset 17) performing a mathematically exact
/// 2-stage blocked TopK (avoids DirectML's slow single-row TopK over 250,000 columns):
/// 1. `MatMul(q16, base_t_padded)` -> `[batch, blocks * block_size]`
/// 2. `Reshape -> [batch, blocks, block_size]` -> `TopK(k_block, axis=2)`
/// 3. Add per-block column offsets -> `Reshape -> [batch, blocks * k_block]`
/// 4. Final `TopK(k, axis=1)` + `GatherElements` to map positions back to global indices.
#[must_use]
pub fn build_blocked_topk_onnx(base_rows: &[Embedding], k: usize, block_size: usize) -> Vec<u8> {
    let n = base_rows.len().max(1);
    let k = k.clamp(1, n);
    let block_size = block_size.max(k).max(1);
    let blocks = n.div_ceil(block_size).max(1);
    let n_pad = blocks * block_size;
    let k_block = k.min(block_size);

    let k_block_bytes = (k_block as i64).to_le_bytes();
    let k_bytes = (k as i64).to_le_bytes();

    let mut shape_3d = Vec::with_capacity(24);
    for v in [0i64, blocks as i64, block_size as i64] {
        shape_3d.extend_from_slice(&v.to_le_bytes());
    }
    let mut shape_2d = Vec::with_capacity(16);
    for v in [0i64, (blocks * k_block) as i64] {
        shape_2d.extend_from_slice(&v.to_le_bytes());
    }
    let mut offsets = Vec::with_capacity(blocks * 8);
    for b in 0..blocks {
        offsets.extend_from_slice(&((b * block_size) as i64).to_le_bytes());
    }
    let has_pad = n_pad > base_rows.len();
    let mut pad_mask = Vec::new();
    if has_pad {
        pad_mask.reserve(n_pad * 4);
        for i in 0..n_pad {
            let v: f32 = if i < base_rows.len() { 0.0 } else { -1e4 };
            pad_mask.extend_from_slice(&v.to_le_bytes());
        }
    }

    let raw_len = EMBED_DIM * n_pad * 2;
    let mut graph = Vec::with_capacity(raw_len + pad_mask.len() + 4096);
    pb_msg(
        &mut graph,
        1,
        &encode_node(
            &["query"],
            &["q16"],
            "Cast",
            &[("to", i64::from(ONNX_FLOAT16))],
        ),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(&["q16", "base_t"], &["s16"], "MatMul", &[]),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(
            &["s16"],
            &["s32_raw"],
            "Cast",
            &[("to", i64::from(ONNX_FLOAT))],
        ),
    );
    let reshape_in = if has_pad {
        pb_msg(
            &mut graph,
            1,
            &encode_node(&["s32_raw", "pad_mask"], &["s32"], "Add", &[]),
        );
        "s32"
    } else {
        "s32_raw"
    };
    pb_msg(
        &mut graph,
        1,
        &encode_node(&[reshape_in, "shape_3d"], &["s3d"], "Reshape", &[]),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(
            &["s3d", "k_block"],
            &["sub_val", "sub_idx"],
            "TopK",
            &[("axis", 2)],
        ),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(&["sub_idx", "offsets"], &["global_idx"], "Add", &[]),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(&["sub_val", "shape_2d"], &["flat_val"], "Reshape", &[]),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(&["global_idx", "shape_2d"], &["flat_idx"], "Reshape", &[]),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(
            &["flat_val", "k"],
            &["scores", "pos"],
            "TopK",
            &[("axis", 1)],
        ),
    );
    pb_msg(
        &mut graph,
        1,
        &encode_node(
            &["flat_idx", "pos"],
            &["indices"],
            "GatherElements",
            &[("axis", 1)],
        ),
    );

    pb_str(&mut graph, 2, "knn_chunk_blocked");
    pb_f16_transposed_tensor_field(&mut graph, 5, "base_t", base_rows, n_pad);
    pb_msg(
        &mut graph,
        5,
        &encode_tensor("k_block", &[1], ONNX_INT64, &k_block_bytes),
    );
    pb_msg(
        &mut graph,
        5,
        &encode_tensor("k", &[1], ONNX_INT64, &k_bytes),
    );
    pb_msg(
        &mut graph,
        5,
        &encode_tensor("shape_3d", &[3], ONNX_INT64, &shape_3d),
    );
    pb_msg(
        &mut graph,
        5,
        &encode_tensor("shape_2d", &[2], ONNX_INT64, &shape_2d),
    );
    pb_msg(
        &mut graph,
        5,
        &encode_tensor("offsets", &[1, blocks as i64, 1], ONNX_INT64, &offsets),
    );
    if has_pad {
        pb_msg(
            &mut graph,
            5,
            &encode_tensor("pad_mask", &[1, n_pad as i64], ONNX_FLOAT, &pad_mask),
        );
    }

    pb_msg(
        &mut graph,
        11,
        &encode_value_info(
            "query",
            ONNX_FLOAT,
            &[Dim::Param("batch"), Dim::Val(EMBED_DIM as i64)],
        ),
    );
    pb_msg(
        &mut graph,
        12,
        &encode_value_info(
            "scores",
            ONNX_FLOAT,
            &[Dim::Param("batch"), Dim::Val(k as i64)],
        ),
    );
    pb_msg(
        &mut graph,
        12,
        &encode_value_info(
            "indices",
            ONNX_INT64,
            &[Dim::Param("batch"), Dim::Val(k as i64)],
        ),
    );

    wrap_model_proto(&graph)
}

/// Appends a length-delimited `TensorProto` field directly into `dst`, writing the transposed
/// `[512, cols]` IEEE 754 `f16` matrix in place without intermediate tensor copies.
fn pb_f16_transposed_tensor_field(
    dst: &mut Vec<u8>,
    field: u32,
    name: &str,
    base_rows: &[Embedding],
    cols: usize,
) {
    let raw_len = EMBED_DIM * cols * 2;
    let mut header = Vec::with_capacity(64);
    pb_varint_field(&mut header, 1, EMBED_DIM as u64);
    pb_varint_field(&mut header, 1, cols as u64);
    pb_varint_field(&mut header, 2, ONNX_FLOAT16 as u64);
    pb_str(&mut header, 8, name);
    pb_tag(&mut header, 9, 2);
    pb_varint(&mut header, raw_len as u64);

    let msg_len = header.len() + raw_len;
    pb_tag(dst, field, 2);
    pb_varint(dst, msg_len as u64);
    dst.extend_from_slice(&header);
    let data_start = dst.len();
    dst.resize(data_start + raw_len, 0);
    let out = &mut dst[data_start..data_start + raw_len];
    for (col, row) in base_rows.iter().enumerate() {
        for (d, &val) in row.iter().enumerate() {
            let off = (d * cols + col) * 2;
            let bytes = f16::from_f32(val).to_le_bytes();
            out[off] = bytes[0];
            out[off + 1] = bytes[1];
        }
    }
}

fn wrap_model_proto(graph: &[u8]) -> Vec<u8> {
    let mut model = Vec::with_capacity(graph.len() + 64);
    // field 1: ir_version = 9
    pb_varint_field(&mut model, 1, 9);
    // field 7: graph
    pb_msg(&mut model, 7, graph);
    // field 8: opset_import { version: 17 }
    let mut opset = Vec::with_capacity(8);
    pb_varint_field(&mut opset, 2, 17);
    pb_msg(&mut model, 8, &opset);
    model
}

fn encode_node(
    inputs: &[&str],
    outputs: &[&str],
    op_type: &str,
    int_attrs: &[(&str, i64)],
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    for inp in inputs {
        pb_str(&mut buf, 1, inp);
    }
    for out in outputs {
        pb_str(&mut buf, 2, out);
    }
    pb_str(&mut buf, 4, op_type);
    for &(name, val) in int_attrs {
        let mut attr = Vec::with_capacity(24);
        pb_str(&mut attr, 1, name);
        pb_varint_field(&mut attr, 3, val as u64);
        pb_varint_field(&mut attr, 20, ATTR_INT as u64);
        pb_msg(&mut buf, 5, &attr);
    }
    buf
}

fn encode_tensor(name: &str, dims: &[i64], data_type: i32, raw_data: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(raw_data.len() + 64);
    for &d in dims {
        pb_varint_field(&mut buf, 1, d as u64);
    }
    pb_varint_field(&mut buf, 2, data_type as u64);
    pb_str(&mut buf, 8, name);
    pb_bytes(&mut buf, 9, raw_data);
    buf
}

enum Dim<'a> {
    Val(i64),
    Param(&'a str),
}

fn encode_value_info(name: &str, elem_type: i32, dims: &[Dim<'_>]) -> Vec<u8> {
    let mut shape = Vec::with_capacity(32);
    for d in dims {
        let mut dim_msg = Vec::with_capacity(16);
        match *d {
            Dim::Val(v) => pb_varint_field(&mut dim_msg, 1, v as u64),
            Dim::Param(p) => pb_str(&mut dim_msg, 2, p),
        }
        pb_msg(&mut shape, 1, &dim_msg);
    }
    let mut tensor_type = Vec::with_capacity(shape.len() + 8);
    pb_varint_field(&mut tensor_type, 1, elem_type as u64);
    pb_msg(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::with_capacity(tensor_type.len() + 8);
    pb_msg(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::with_capacity(type_proto.len() + name.len() + 8);
    pb_str(&mut vi, 1, name);
    pb_msg(&mut vi, 2, &type_proto);
    vi
}

fn pb_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

fn pb_tag(buf: &mut Vec<u8>, field: u32, wire_type: u32) {
    pb_varint(buf, u64::from((field << 3) | wire_type));
}

fn pb_varint_field(buf: &mut Vec<u8>, field: u32, val: u64) {
    pb_tag(buf, field, 0);
    pb_varint(buf, val);
}

fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_tag(buf, field, 2);
    pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn pb_str(buf: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(buf, field, s.as_bytes());
}

fn pb_msg(buf: &mut Vec<u8>, field: u32, msg: &[u8]) {
    pb_bytes(buf, field, msg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::l2_normalize;
    use crate::features::GreenAttrs;

    fn make_vec(seed: u64) -> Embedding {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut v = [0.0f32; EMBED_DIM];
        for x in &mut v {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *x = ((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5;
        }
        l2_normalize(&mut v);
        v
    }

    fn near_vec(base: &Embedding, seed: u64, noise: f32) -> Embedding {
        let n = make_vec(seed);
        let mut v = [0.0f32; EMBED_DIM];
        for i in 0..EMBED_DIM {
            v[i] = base[i] + noise * n[i];
        }
        l2_normalize(&mut v);
        v
    }

    #[test]
    fn onnx_plain_and_blocked_topk_match_exact_cpu() {
        let n = 40usize;
        let k = 5usize;
        let mut vecs: Vec<Embedding> = (0..n).map(|i| make_vec(i as u64 + 1)).collect();
        // Make vector 3 a near-copy of vector 0 and vector 27 a near-copy of vector 10.
        vecs[3] = near_vec(&vecs[0], 999, 0.05);
        vecs[27] = near_vec(&vecs[10], 888, 0.08);

        let cancel = AtomicBool::new(false);
        let cpu = topk_cpu(&vecs, k, &cancel);

        // Run both synthesized ONNX graphs through ONNX Runtime CPU EP.
        let env = ort_env().unwrap();
        let flat_q: Vec<f32> = vecs.iter().flat_map(|v| v.iter().copied()).collect();

        for (label, proto) in [
            ("plain", build_topk_onnx(&vecs, k)),
            ("blocked", build_blocked_topk_onnx(&vecs, k, 16)),
        ] {
            let mut session = build_knn_session(env, &proto, KnnBackend::Cpu).unwrap();
            let q =
                Tensor::from_array(([n, EMBED_DIM], flat_q.clone().into_boxed_slice())).unwrap();
            let out = session.run(ort::inputs![q]).unwrap();
            let (_, idx) = out[1].try_extract_tensor::<i64>().unwrap();
            for i in 0..n {
                let got: Vec<usize> = (0..k).map(|j| idx[i * k + j] as usize).collect();
                assert_eq!(got[0], i, "{label}: query {i} must be its own top-1");
                // Check near-copies are found as top-2.
                if i == 0 {
                    assert_eq!(got[1], 3, "{label}: expected near-copy 3 for query 0");
                }
                if i == 10 {
                    assert_eq!(got[1], 27, "{label}: expected near-copy 27 for query 10");
                }
                // Check exact score parity at rank k-1 (allowing tiny f16 tie tolerance).
                let kth_cpu = dot_f32(&vecs[i], &vecs[cpu[i][k - 1]]);
                for &g in &got {
                    assert!(
                        dot_f32(&vecs[i], &vecs[g]) >= kth_cpu - 5e-3,
                        "{label}: query {i} returned weak neighbor {g}"
                    );
                }
            }
        }
    }

    #[test]
    fn candidate_union_merges_sscd_and_phash_and_skips_same_pixels() {
        let base_v = make_vec(10);
        let near_v = near_vec(&base_v, 11, 0.1);
        let other_v = make_vec(20);

        let ph_a = [[0xFFFF_FFFF_FFFF_FFFFu64; 4]; 8];
        let mut ph_b = [[0u64; 4]; 8];
        // Orientation 3 of b matches orientation 0 of a with distance 0 (rotated copy).
        ph_b[3] = ph_a[0];
        let ph_other = [[0xAAAA_AAAA_AAAA_AAAAu64; 4]; 8];

        let f_a = ImageFeatures {
            width: 512,
            height: 512,
            attrs: GreenAttrs::default(),
            pixel_hash: Some([1; 32]),
            phash8: ph_a,
            dhash8: [[0; 4]; 8],
        };
        // Same-pixels duplicate of f_a (must be skipped when skip_same_pixels = true).
        let f_same_px = ImageFeatures {
            width: 512,
            height: 512,
            attrs: GreenAttrs::default(),
            pixel_hash: Some([1; 32]),
            phash8: ph_a,
            dhash8: [[0; 4]; 8],
        };
        // Rotated sprite without embedding: only pHash8 catches it!
        let f_rot_tiny = ImageFeatures {
            width: 32,
            height: 32,
            attrs: GreenAttrs::default(),
            pixel_hash: Some([2; 32]),
            phash8: ph_b,
            dhash8: [[0; 4]; 8],
        };
        // Cropped/re-encoded image with different pHash but high SSCD cosine: only SSCD catches it!
        let f_sscd_only = ImageFeatures {
            width: 512,
            height: 512,
            attrs: GreenAttrs::default(),
            pixel_hash: Some([3; 32]),
            phash8: ph_other,
            dhash8: [[0; 4]; 8],
        };
        let f_unrelated = ImageFeatures {
            width: 512,
            height: 512,
            attrs: GreenAttrs::default(),
            pixel_hash: Some([4; 32]),
            phash8: [[0x5555_5555_5555_5555u64; 4]; 8],
            dhash8: [[0; 4]; 8],
        };

        let items = vec![
            SearchItem {
                hash: [1; 32],
                representative: Path::new(r"F:\a.png"),
                features: &f_a,
                embedding: Some(&base_v),
            },
            SearchItem {
                hash: [2; 32],
                representative: Path::new(r"F:\a_same.bmp"),
                features: &f_same_px,
                embedding: Some(&base_v),
            },
            SearchItem {
                hash: [3; 32],
                representative: Path::new(r"F:\rot.png"),
                features: &f_rot_tiny,
                embedding: None,
            },
            SearchItem {
                hash: [4; 32],
                representative: Path::new(r"F:\crop.jpg"),
                features: &f_sscd_only,
                embedding: Some(&near_v),
            },
            SearchItem {
                hash: [5; 32],
                representative: Path::new(r"F:\other.jpg"),
                features: &f_unrelated,
                embedding: Some(&other_v),
            },
        ];

        let opts = KnnOptions {
            ep: KnnEpPreference::Cpu,
            ..KnnOptions::default()
        };
        let res = find_candidates(&items, &opts, &AtomicBool::new(false)).unwrap();
        // (a, a_same) is skipped as same_pixels.
        assert!(!res.candidates.iter().any(|c| {
            (c.hash_a == [1; 32] && c.hash_b == [2; 32])
                || (c.hash_a == [2; 32] && c.hash_b == [1; 32])
        }));
        // (a, crop) caught via SSCD only.
        let crop_pair = res
            .candidates
            .iter()
            .find(|c| c.hash_a == [1; 32] && c.hash_b == [4; 32])
            .expect("SSCD-only pair missing");
        assert!(crop_pair.sources.from_sscd);
        assert!(!crop_pair.sources.from_phash);
        assert!(crop_pair.sscd_cosine.unwrap() > 0.9);
        assert!(crop_pair.sscd_csls.is_some());

        // (a, rot) caught via pHash8 only with orientation 3.
        let rot_pair = res
            .candidates
            .iter()
            .find(|c| c.hash_a == [1; 32] && c.hash_b == [3; 32])
            .expect("pHash-only pair missing");
        assert!(!rot_pair.sources.from_sscd);
        assert!(rot_pair.sources.from_phash);
        assert_eq!(rot_pair.phash_best8, 0);
        assert_eq!(rot_pair.phash_orient, 3);

        // Permuting the input items must yield the exact same candidate list (canonical order).
        let reversed: Vec<SearchItem<'_>> = items.into_iter().rev().collect();
        let res_rev = find_candidates(&reversed, &opts, &AtomicBool::new(false)).unwrap();
        assert_eq!(res.candidates, res_rev.candidates);
    }

    #[test]
    fn phash_cap_bounds_dense_clusters_and_small_topk_still_computes_csls() {
        let mut feats = Vec::new();
        let mut vecs = Vec::new();
        for i in 0..16u8 {
            feats.push(ImageFeatures {
                width: 64,
                height: 64,
                attrs: GreenAttrs::default(),
                pixel_hash: Some([i; 32]),
                phash8: [[0x1234_5678_9ABC_DEF0; 4]; 8],
                dhash8: [[0; 4]; 8],
            });
            vecs.push(make_vec(u64::from(i) + 100));
        }
        let paths: Vec<std::path::PathBuf> = (0..16)
            .map(|i| std::path::PathBuf::from(format!(r"F:\sprite_{i:02}.png")))
            .collect();
        let items: Vec<SearchItem<'_>> = (0..16)
            .map(|i| SearchItem {
                hash: [i as u8 + 1; 32],
                representative: &paths[i],
                features: &feats[i],
                embedding: Some(&vecs[i]),
            })
            .collect();

        let opts = KnnOptions {
            ep: KnnEpPreference::Cpu,
            top_k: 2, // intentionally < CSLS_NEIGHBORS (10)
            phash_top_k: 3,
            min_cosine: 0.99,
            ..KnnOptions::default()
        };
        let res = find_candidates(&items, &opts, &AtomicBool::new(false)).unwrap();
        // Symmetric per-item cap bounds pairs on dense clusters (`<= n * phash_top_k`).
        assert!(res.stats.phash_pairs > 0 && res.stats.phash_pairs <= 16 * 3);
        assert!(
            res.candidates
                .iter()
                .all(|c| c.phash_best8 <= opts.max_phash)
        );
        assert!(res.candidates.iter().all(|c| c.sscd_csls.is_some()));
    }

    #[test]
    fn symmetric_phash_prevents_dense_hub_starvation_and_topk_skips_nan() {
        // Item 0 (hash 0) is surrounded by 4 hubs (items 1..5 at Hamming distance 1) and one
        // exact twin at item 6 (distance 0). With `phash_top_k = 2`, upper-triangle-only scanning
        // could drop a late twin when preceded by closer hubs; symmetric scanning lets item 6 find
        // item 0 directly.
        let mut feats = Vec::new();
        let make_feat = |w0: u64, id: u8| ImageFeatures {
            width: 64,
            height: 64,
            attrs: GreenAttrs::default(),
            pixel_hash: Some([id; 32]),
            phash8: [[w0, 0, 0, 0]; 8],
            dhash8: [[0; 4]; 8],
        };
        feats.push(make_feat(0, 1));
        for i in 1..=5u8 {
            feats.push(make_feat(1u64 << i, i + 1));
        }
        feats.push(make_feat(0, 99)); // exact twin of item 0 at the tail

        let paths: Vec<std::path::PathBuf> = (0..feats.len())
            .map(|i| std::path::PathBuf::from(format!(r"F:\hub_{i:02}.png")))
            .collect();
        let items: Vec<SearchItem<'_>> = (0..feats.len())
            .map(|i| SearchItem {
                hash: [i as u8 + 1; 32],
                representative: &paths[i],
                features: &feats[i],
                embedding: None,
            })
            .collect();

        let opts = KnnOptions {
            ep: KnnEpPreference::Cpu,
            phash_top_k: 2,
            max_phash: 4,
            ..KnnOptions::default()
        };
        let res = find_candidates(&items, &opts, &AtomicBool::new(false)).unwrap();
        assert!(
            res.candidates
                .iter()
                .any(|c| c.hash_a == [1; 32] && c.hash_b == [7; 32] && c.phash_best8 == 0),
            "symmetric scan must retain tail exact twin"
        );

        // `topk_cpu` must ignore NaN dot products without panicking or corrupting ordering.
        let mut nan_vec = [0.0f32; EMBED_DIM];
        nan_vec[0] = f32::NAN;
        let ok_vec = make_vec(7);
        let neighbors = topk_cpu(&[ok_vec, nan_vec], 2, &AtomicBool::new(false));
        assert_eq!(neighbors[0], vec![0]);
        assert!(neighbors[1].is_empty());
    }

    #[test]
    fn mih_matches_linear_scan_bit_for_bit_across_radii_and_orientations() {
        // Verify our 25 MIH bit-slices partition all 256 bits cleanly with zero overlap/gaps.
        let mut covered = [0u64; 4];
        for &(word, shift, width) in &MIH_SLICES {
            let mask = ((1u64 << width) - 1) << shift;
            assert_eq!(covered[word] & mask, 0, "overlapping MIH slice");
            covered[word] |= mask;
        }
        assert_eq!(covered, [u64::MAX; 4], "MIH slices must cover all 256 bits");

        // Build 96 deterministic 8-orientation hashes containing exact copies, rotated twins,
        // boundary pairs at distance 24, 25, 48, 49, and random distractors.
        let mut state = 0x5eed_cafe_1234_5678u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut hashes: Vec<Hash8> = Vec::with_capacity(96);
        for _ in 0..48 {
            let mut h8 = [[0u64; 4]; 8];
            for o in &mut h8 {
                *o = [next_u64(), next_u64(), next_u64(), next_u64()];
            }
            hashes.push(h8);
        }
        let mut flip_n = |mut h: phash::Hash256, nbits: u32| {
            let mut flipped = 0u32;
            while flipped < nbits {
                let bit = (next_u64() as usize) % 256;
                let w = bit / 64;
                let b = bit % 64;
                h[w] ^= 1u64 << b;
                flipped += 1;
            }
            h
        };
        // Add near-neighbors at exact distances across orientations (0, 12, 24, 25, 48, 49).
        for (idx, &dist) in [0u32, 12, 24, 25, 48, 49].iter().enumerate() {
            for k in 0..8 {
                let src = hashes[(idx * 8 + k) % 48];
                let mut mutated = src;
                // Place the mutated copy into a non-zero orientation slot to test 8-orient lookup.
                let target_o = (k + 3) % 8;
                mutated[target_o] = flip_n(src[0], dist);
                hashes.push(mutated);
            }
        }

        let cancel = AtomicBool::new(false);
        for max_dist in [0u32, 12, 24, 25, 48, 49] {
            let lin = phash_candidates_linear(&hashes, max_dist, 8, &cancel);
            let mih = phash_candidates_mih(&hashes, max_dist, 8, &cancel);
            assert_eq!(
                mih, lin,
                "MIH diverged from exact linear scan at max_dist={max_dist}"
            );
        }
    }
}
