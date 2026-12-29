//! The scan engine of Stage 1: enumeration, cache, streaming reads and exact duplicates.
//!
//! 1. List the roots ([`crate::scan`]): size, time and file key of every file, no file opened.
//! 2. Look every file up in the cache: same path, size and time is a hit; otherwise the same
//!    file key with the same size and time (a file moved or renamed on its volume) is a hit too.
//! 3. Read the misses ([`crate::read`]), one physical file once even if it has several hard
//!    links, and write their records to the cache in batches as they come (an interrupted scan
//!    resumes from the last batch).
//! 4. After a complete scan, prune the cache rows of files that are gone (never under a folder
//!    the scan skipped or could not list) and the features no content has any more.
//! 5. Group the images by content hash ([`crate::exact`]).
//!
//! Nothing here writes, moves or deletes the user's files: Stage 1 only reads.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::cache::{Cache, CacheError, FileRecord};
use crate::decode;
use crate::embed::{
    self, DEFAULT_BATCH_SIZE, EMBED_MIN_SIDE, EMBED_PIPELINE, EmbedBackend, EmbedError, Embedding,
    EpPreference, SscdEmbedder,
};
use crate::exact::{self, Grouping, HashedFile};
use crate::features::{
    self, ImageFeatures, STAGE2_MODEL, STAGE2_PIPELINE, SamePixelsGroup, SkipKind, Stage2Result,
};
use crate::format::Kind;
use crate::groups::{self, GreenGroup, GroupStats, YellowAlert};
use crate::knn::{self, CandidatePair, KnnError, KnnOptions, KnnStats, SearchItem};
use crate::paths::{is_drive_root, is_within, path_key, same_path, volume_prefix};
use crate::read::{self, Bytes, Opener, ReadError, ReadFile, ReadOptions};
use crate::scan::{
    self, FileKey, FoundFile, FsView, RealFs, ScanOptions, ScanOutcome, ScanProgress,
};
use crate::session::{ReviewSession, SessionError};
use crate::verify::{self, VerifyOptions, VerifyRep, VerifyStats};

/// Errors returned by [`run`].
#[derive(Debug)]
pub enum EngineError {
    Cache(CacheError),
    Embed(EmbedError),
    Knn(KnnError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cache(e) => write!(f, "{e}"),
            Self::Embed(e) => write!(f, "{e}"),
            Self::Knn(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<CacheError> for EngineError {
    fn from(e: CacheError) -> Self {
        Self::Cache(e)
    }
}

impl From<EmbedError> for EngineError {
    fn from(e: EmbedError) -> Self {
        Self::Embed(e)
    }
}

impl From<KnnError> for EngineError {
    fn from(e: KnnError) -> Self {
        Self::Knn(e)
    }
}

/// Sets a flag when dropped (also during a panic).
pub struct SetOnDrop<'a>(pub &'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// What the engine is doing now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    Listing = 0,
    Cache = 1,
    Reading = 2,
    Saving = 3,
    Searching = 4,
    Verifying = 5,
    Done = 6,
}

/// Live counters for a progress display (read from another thread).
#[derive(Debug, Default)]
pub struct Progress {
    pub scan: ScanProgress,
    phase: AtomicU8,
    /// Files to read (cache misses, one per physical file).
    pub to_read: AtomicU64,
    /// Files read so far (or failed).
    pub read: AtomicU64,
    pub read_bytes: AtomicU64,
    /// Files answered by the cache.
    pub cached: AtomicU64,
    /// Distinct image contents decoded in Stage 2 so far.
    pub decoded: AtomicU64,
    /// Distinct image contents whose Stage 2 features came from the cache.
    pub features_cached: AtomicU64,
    /// Distinct image contents skipped by the decoder (with reason).
    pub skipped_images: AtomicU64,
    /// Distinct image contents embedded in Stage 3 so far.
    pub embedded: AtomicU64,
    /// Distinct image contents whose Stage 3 embeddings came from the cache.
    pub embeddings_cached: AtomicU64,
    /// Candidate pairs scheduled for Stage 4 layered verification.
    pub to_verify: AtomicU64,
    /// Candidate pairs verified in Stage 4 so far.
    pub verified: AtomicU64,
}

impl Progress {
    #[must_use]
    pub fn phase(&self) -> Phase {
        match self.phase.load(Ordering::Relaxed) {
            0 => Phase::Listing,
            1 => Phase::Cache,
            2 => Phase::Reading,
            3 => Phase::Saving,
            4 => Phase::Searching,
            5 => Phase::Verifying,
            _ => Phase::Done,
        }
    }

    fn set_phase(&self, p: Phase) {
        self.phase.store(p as u8, Ordering::Relaxed);
    }
}

/// Stage 3 embedding and neighbor-search options.
#[derive(Debug, Clone, Copy)]
pub struct Stage3Options<'a> {
    /// Path to the SSCD ONNX model. When `None`, SSCD embedding is skipped and only pHash8
    /// candidate search runs.
    pub model_path: Option<&'a Path>,
    /// Execution provider preference for SSCD inference (`Auto` = DirectML -> CPU).
    pub embed_ep: EpPreference,
    /// Inference batch size (default 64).
    pub batch_size: usize,
    /// Shorter-side threshold below which images skip SSCD embedding (default 64; 0 embeds all).
    pub min_side: u32,
    /// Exact top-k + pHash8 candidate generation options.
    pub knn: KnnOptions,
}

impl Default for Stage3Options<'_> {
    fn default() -> Self {
        Self {
            model_path: None,
            embed_ep: EpPreference::Auto,
            batch_size: DEFAULT_BATCH_SIZE,
            min_side: EMBED_MIN_SIDE,
            knn: KnnOptions::default(),
        }
    }
}

/// Stage 4 layered verification and deterministic grouping options.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stage4Options {
    pub verify: VerifyOptions,
    /// Report every Yellow alert, also those [`groups::keep_review_sets`] would drop.
    pub all_alerts: bool,
}

/// Options of [`run`].
#[derive(Debug, Clone, Copy)]
pub struct EngineOptions<'a> {
    pub roots: &'a [PathBuf],
    pub exclude: &'a [PathBuf],
    pub read: ReadOptions,
    /// Run Stage 2 feature extraction (bounded decode, green-blocking attributes, native pixel
    /// hash, 8-orientation pHash/dHash, cached per content hash).
    pub decode: bool,
    /// Worker threads for Stage 2 decoding (`0` = available parallelism, capped at 16).
    pub decode_threads: usize,
    /// Optional Stage 3 GPU embeddings and exact neighbor search (requires `decode = true`).
    pub stage3: Option<Stage3Options<'a>>,
    /// Optional Stage 4 layered verification and deterministic grouping (requires `stage3`).
    pub stage4: Option<Stage4Options>,
    /// Cache rows per commit.
    pub batch: usize,
    pub cancel: &'a AtomicBool,
    pub progress: &'a Progress,
}

/// An image skipped by Stage 2 decoding (too large, corrupt, unsupported format, etc.).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedImage {
    pub path: PathBuf,
    pub kind: Kind,
    pub skip_kind: SkipKind,
    pub reason: String,
}

/// A file that could not be read (the scan goes on; it is not cached, so the next scan tries it
/// again).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub path: PathBuf,
    pub reason: String,
}

/// Numbers of a run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// Files listed.
    pub files: u64,
    /// Answered by the cache under the same path.
    pub from_cache: u64,
    /// Answered by the cache under another path (moved or renamed, same file key).
    pub moved: u64,
    /// Physical files read.
    pub read: u64,
    /// Paths answered by the read of a hard link of theirs.
    pub hard_link_reuse: u64,
    pub bytes_read: u64,
    /// Distinct image contents whose Stage 2 features came from the cache.
    pub features_from_cache: u64,
    /// Distinct image contents decoded in this run (ok + skipped).
    pub decoded: u64,
    /// Distinct image contents skipped by Stage 2 decoding (cache + this run).
    pub skipped_images: u64,
    /// Active Stage 3 embedding execution provider, if SSCD was loaded.
    pub embed_backend: Option<EmbedBackend>,
    /// Distinct image contents whose Stage 3 embeddings came from the cache.
    pub embeddings_from_cache: u64,
    /// Distinct image contents embedded in this run.
    pub embedded: u64,
    /// Stage 3 neighbor search metrics.
    pub knn: KnnStats,
    /// Stage 4 layered verification metrics.
    pub verify: VerifyStats,
    /// Stage 4 deterministic grouping metrics.
    pub groups: GroupStats,
    pub pruned_files: u64,
    pub pruned_features: u64,
    pub listing: Duration,
    pub lookup: Duration,
    pub reading: Duration,
    pub saving: Duration,
    pub searching: Duration,
    pub verifying: Duration,
}

/// What [`run`] found.
#[derive(Debug, Default)]
pub struct ScanReport {
    pub scan: ScanOutcome,
    /// Files per real format (failures not counted).
    pub kinds: BTreeMap<Kind, u64>,
    pub images: u64,
    pub grouping: Grouping,
    /// Distinct image contents with identical native pixels and green-compatible attributes.
    pub same_pixels: Vec<SamePixelsGroup>,
    /// Stage 3 candidate pairs (`SSCD >= min_cosine || best_hamming8(pHash) <= max_phash`).
    pub candidates: Vec<CandidatePair>,
    /// Stage 4 deterministic non-chaining green duplicate groups (exact + same-pixels + verified
    /// re-encoded). Highest-quality copy is always `members[0]`.
    pub green_groups: Vec<GreenGroup>,
    /// Stage 4 separate review alerts (`Edited` / `Similar`), never mixed into `green_groups`.
    pub yellow_alerts: Vec<YellowAlert>,
    /// Populated when Stage 3 `Auto` embedding fell back from DirectML to CPU.
    pub embed_fallback: Option<String>,
    /// Populated when Stage 3 `Auto` kNN fell back from CUDA to DirectML or CPU.
    pub knn_fallback: Option<String>,
    /// Image files skipped during Stage 2 decoding, with reason.
    pub skipped_images: Vec<SkippedImage>,
    pub failures: Vec<Failure>,
    pub stats: Stats,
    /// Cancelled: what was read so far is in the cache, but there are no groups and nothing was
    /// pruned.
    pub cancelled: bool,
}

/// Runs a scan. `on_read` sees every file read from the disk, with its bytes when
/// `opts.read.keep_bytes` is set (Stage 2 decodes them there; it may take them).
///
/// # Errors
/// When the cache cannot be read or written, or when an explicitly requested Stage 3 model or
/// execution provider fails; batches committed before an error stay in the cache.
pub fn run<F: FsView + Opener>(
    fs: &F,
    cache: &mut Cache,
    opts: &EngineOptions<'_>,
    mut on_read: impl FnMut(&FoundFile, &mut ReadFile),
) -> Result<ScanReport, EngineError> {
    let progress = opts.progress;
    let mut report = ScanReport::default();

    // Stage 3 config: defer loading the 98 MB ONNX session until Phase 3 so 100% warm scans
    // skip GPU session startup and VRAM allocation completely.
    let stage3 = if opts.decode { opts.stage3 } else { None };
    let model_path = stage3.and_then(|s| s.model_path);
    if let Some(p) = model_path {
        let _ = embed::discover_model(Some(p))?;
    }
    let initial_embed_backend: Option<EmbedBackend> =
        model_path.map(
            |_| match stage3.map_or(EpPreference::Auto, |s| s.embed_ep) {
                EpPreference::Auto | EpPreference::DirectMl => EmbedBackend::DirectMl,
                EpPreference::Cuda => EmbedBackend::CudaFp32,
                EpPreference::Cpu => EmbedBackend::Cpu,
            },
        );
    let mut embed_model_id: Option<&'static str> =
        initial_embed_backend.map(EmbedBackend::cache_model_id);
    let embed_min_side = stage3.map_or(EMBED_MIN_SIDE, |s| s.min_side);
    let embed_batch_size = stage3.map_or(DEFAULT_BATCH_SIZE, |s| s.batch_size).max(1);

    // 1. Listing.
    progress.set_phase(Phase::Listing);
    let t = Instant::now();
    report.scan = scan::scan(
        fs,
        opts.roots,
        ScanOptions {
            exclude: opts.exclude,
            cancel: Some(opts.cancel),
            progress: Some(&progress.scan),
        },
    );
    report.stats.listing = t.elapsed();
    report.stats.files = report.scan.files.len() as u64;
    if report.scan.cancelled {
        report.cancelled = true;
        return Ok(report);
    }
    let files = &report.scan.files;
    let keys: Vec<String> = files.iter().map(|f| path_key(&f.path)).collect();

    // 2. Cache lookup.
    progress.set_phase(Phase::Cache);
    let t = Instant::now();
    let mut records: Vec<Option<FileRecord>> = vec![None; files.len()];
    cache.get_many(keys.iter().map(String::as_str), |i, rec| {
        let f = &files[i];
        if rec.matches(f.size, f.mtime, f.file_key) {
            records[i] = Some(rec);
        }
    })?;
    let mut moved = vec![false; files.len()];
    for (i, f) in files.iter().enumerate() {
        if opts.cancel.load(Ordering::Relaxed) {
            report.cancelled = true;
            return Ok(report);
        }
        if records[i].is_some() {
            continue;
        }
        let Some(key) = f.file_key else { continue };
        if let Some((_, rec)) = cache
            .by_file_key(key)?
            .into_iter()
            .find(|(_, r)| r.matches(f.size, f.mtime, Some(key)))
        {
            records[i] = Some(rec);
            moved[i] = true;
        }
    }
    // Hard links are one physical file. The listing of a hard link keeps the size and time of
    // the last write through *that* name, so a hit on one path proves nothing for the others:
    // when any path of a physical file misses, or its paths disagree, all of them are read
    // again (once).
    let mut physical: HashMap<(String, FileKey), Vec<usize>> = HashMap::new();
    for (i, f) in files.iter().enumerate() {
        if let Some(k) = f.file_key {
            physical
                .entry((volume_prefix(&f.path), k))
                .or_default()
                .push(i);
        }
    }
    for members in physical.values().filter(|m| m.len() > 1) {
        let first = records[members[0]].map(|r| (r.kind, r.hash));
        let consistent = first.is_some()
            && members
                .iter()
                .all(|&j| records[j].map(|r| (r.kind, r.hash)) == first);
        if !consistent {
            for &j in members {
                records[j] = None;
            }
        }
    }
    let mut pending: Vec<(String, FileRecord)> = Vec::new();
    for (i, rec) in records.iter().enumerate() {
        match (rec, moved[i]) {
            (Some(rec), true) => {
                pending.push((keys[i].clone(), *rec));
                report.stats.moved += 1;
            }
            (Some(_), false) => report.stats.from_cache += 1,
            (None, _) => {}
        }
    }

    // Stage 2 feature & Stage 3 embedding cache lookup for images already known from `files`.
    let mut features_map: HashMap<[u8; 32], Stage2Result> = HashMap::new();
    let mut need_decode_hash: HashSet<[u8; 32]> = HashSet::new();
    let mut embeddings_map: HashMap<[u8; 32], Embedding> = HashMap::new();
    let mut need_embed_hash: HashSet<[u8; 32]> = HashSet::new();
    let mut cached_hashes: Vec<[u8; 32]> = Vec::new();
    if opts.decode {
        let mut seen_h: HashSet<[u8; 32]> = HashSet::new();
        for rec in records.iter().flatten() {
            if rec.kind.is_image()
                && let Some(h) = rec.hash
                && seen_h.insert(h)
            {
                cached_hashes.push(h);
            }
        }
        cache.get_features_many(
            cached_hashes.iter(),
            STAGE2_PIPELINE,
            STAGE2_MODEL,
            |idx, blob| {
                if let Some(res) = Stage2Result::decode(&blob) {
                    let retry = matches!(
                        res,
                        Stage2Result::Skipped {
                            kind: SkipKind::CodecUnavailable,
                            ..
                        }
                    );
                    if !retry {
                        features_map.insert(cached_hashes[idx], res);
                    }
                }
            },
        )?;
        if let Some(model_id) = embed_model_id {
            cache.get_features_many(
                cached_hashes.iter(),
                EMBED_PIPELINE,
                model_id,
                |idx, blob| {
                    if let Some(vec) = embed::decode_embedding(&blob) {
                        embeddings_map.insert(cached_hashes[idx], vec);
                    }
                },
            )?;
            report.stats.embeddings_from_cache = embeddings_map.len() as u64;
            progress
                .embeddings_cached
                .store(report.stats.embeddings_from_cache, Ordering::Relaxed);
        }
        for &h in &cached_hashes {
            match features_map.get(&h) {
                None => {
                    need_decode_hash.insert(h);
                }
                Some(Stage2Result::Ok(feat)) => {
                    if embed_model_id.is_some()
                        && feat.width.min(feat.height) >= embed_min_side
                        && !embeddings_map.contains_key(&h)
                    {
                        need_embed_hash.insert(h);
                    }
                }
                Some(Stage2Result::Skipped { .. }) => {}
            }
        }
        report.stats.features_from_cache = features_map.len() as u64;
        progress
            .features_cached
            .store(report.stats.features_from_cache, Ordering::Relaxed);
    }

    report.stats.lookup = t.elapsed();
    progress.cached.store(
        report.stats.from_cache + report.stats.moved,
        Ordering::Relaxed,
    );

    // 3. Reading (and parallel Stage 2 decoding + Stage 3 GPU embedding): one path per physical
    //    file; hard links take the same record. Cached files missing Stage 2 features or Stage 3
    //    embeddings read one representative per hash.
    let mut readers: Vec<usize> = Vec::new();
    let mut links: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, f) in files.iter().enumerate() {
        if let Some(rec) = records[i] {
            if opts.decode
                && rec.kind.is_image()
                && let Some(h) = rec.hash
            {
                let want_dec = need_decode_hash.remove(&h);
                let want_emb = need_embed_hash.remove(&h);
                if want_dec || want_emb {
                    readers.push(i);
                }
            }
            continue;
        }
        let first = f
            .file_key
            .and_then(|k| physical.get(&(volume_prefix(&f.path), k)))
            .map_or(i, |m| m[0]);
        if first == i {
            readers.push(i);
        } else {
            links.entry(first).or_default().push(i);
        }
    }

    // Load the SSCD ONNX session only if there is disk work that may produce new embeddings.
    let mut embedder: Option<SscdEmbedder> = if let (Some(s3), Some(mp)) = (stage3, model_path) {
        if readers.is_empty() {
            report.stats.embed_backend = initial_embed_backend;
            None
        } else {
            let emb = SscdEmbedder::load(mp, s3.embed_ep)?;
            let actual_backend = emb.backend();
            report.stats.embed_backend = Some(actual_backend);
            report.embed_fallback = emb.fallback_reason().map(str::to_owned);
            if Some(actual_backend) != initial_embed_backend {
                // `Auto` fell back from DirectML to CPU: reload cached embeddings under the CPU
                // model id and schedule any newly-missing representatives for reading.
                let new_model_id = emb.model_id();
                embed_model_id = Some(new_model_id);
                embeddings_map.clear();
                cache.get_features_many(
                    cached_hashes.iter(),
                    EMBED_PIPELINE,
                    new_model_id,
                    |idx, blob| {
                        if let Some(vec) = embed::decode_embedding(&blob) {
                            embeddings_map.insert(cached_hashes[idx], vec);
                        }
                    },
                )?;
                report.stats.embeddings_from_cache = embeddings_map.len() as u64;
                progress
                    .embeddings_cached
                    .store(report.stats.embeddings_from_cache, Ordering::Relaxed);
                let mut extra_need: HashSet<[u8; 32]> = HashSet::new();
                for &h in &cached_hashes {
                    if let Some(Stage2Result::Ok(feat)) = features_map.get(&h)
                        && feat.width.min(feat.height) >= embed_min_side
                        && !embeddings_map.contains_key(&h)
                    {
                        extra_need.insert(h);
                    }
                }
                let already_reading: HashSet<usize> = readers.iter().copied().collect();
                for (i, rec) in records.iter().enumerate() {
                    if let Some(rec) = rec
                        && rec.kind.is_image()
                        && let Some(h) = rec.hash
                        && extra_need.remove(&h)
                        && !already_reading.contains(&i)
                    {
                        readers.push(i);
                    }
                }
                readers.sort_unstable();
            }
            Some(emb)
        }
    } else {
        None
    };
    drop(cached_hashes);
    report.stats.hard_link_reuse = links.values().map(|v| v.len() as u64).sum();
    progress
        .to_read
        .store(readers.len() as u64, Ordering::Relaxed);
    progress.set_phase(Phase::Reading);
    let t = Instant::now();
    let paths: Vec<&std::path::Path> = readers.iter().map(|&i| files[i].path.as_path()).collect();
    let mut read_opts = opts.read;
    if opts.decode {
        read_opts.keep_bytes = true;
    }
    let stop = AtomicBool::new(false);
    let reading_done = AtomicBool::new(false);
    // Set even if the sink panics, so the watcher ends and the scope can unwind.
    let reading_done_guard = SetOnDrop(&reading_done);
    let mut cache_error: Option<CacheError> = None;
    let mut embed_error: Option<EmbedError> = None;
    let mut pending_features: Vec<([u8; 32], Vec<u8>)> = Vec::new();
    let mut pending_embeddings: Vec<([u8; 32], Vec<u8>)> = Vec::new();
    let mut queued_stage2: HashSet<[u8; 32]> = features_map.keys().copied().collect();
    let mut queued_embed: HashSet<[u8; 32]> = embeddings_map.keys().copied().collect();
    // Already-cached skipped images and sub-threshold sprites never need embedding, so mark them
    // queued up front to avoid re-decoding new copies of them.
    for (&h, res) in &features_map {
        match res {
            Stage2Result::Skipped { .. } => {
                queued_embed.insert(h);
            }
            Stage2Result::Ok(feat) if feat.width.min(feat.height) < embed_min_side => {
                queued_embed.insert(h);
            }
            Stage2Result::Ok(_) => {}
        }
    }
    let batch = opts.batch.max(1);

    struct DecodeJob {
        hash: [u8; 32],
        kind: Kind,
        bytes: Bytes,
        need_stage2: bool,
        need_embed: bool,
    }

    let drain_features = |rx: &crossbeam_channel::Receiver<([u8; 32], Stage2Result)>,
                          features_map: &mut HashMap<[u8; 32], Stage2Result>,
                          pending_features: &mut Vec<([u8; 32], Vec<u8>)>,
                          cache: &mut Cache,
                          cache_error: &mut Option<CacheError>,
                          stop: &AtomicBool,
                          decoded_count: &mut u64,
                          blocking: bool| {
        loop {
            let item = if blocking {
                rx.recv().ok()
            } else {
                rx.try_recv().ok()
            };
            let Some((hash, res)) = item else { break };
            *decoded_count += 1;
            let cacheable = !matches!(
                res,
                Stage2Result::Skipped {
                    kind: SkipKind::CodecUnavailable,
                    ..
                }
            );
            if cacheable {
                pending_features.push((hash, res.encode()));
            }
            features_map.insert(hash, res);
            if pending_features.len() >= batch && cache_error.is_none() {
                if let Err(e) =
                    cache.put_features_batch(pending_features, STAGE2_PIPELINE, STAGE2_MODEL)
                {
                    *cache_error = Some(e);
                    stop.store(true, Ordering::Relaxed);
                }
                pending_features.clear();
            }
        }
    };

    let drain_embeddings = |rx: &crossbeam_channel::Receiver<
        Result<([u8; 32], Embedding), EmbedError>,
    >,
                            embeddings_map: &mut HashMap<[u8; 32], Embedding>,
                            pending_embeddings: &mut Vec<([u8; 32], Vec<u8>)>,
                            cache: &mut Cache,
                            cache_error: &mut Option<CacheError>,
                            embed_error: &mut Option<EmbedError>,
                            stop: &AtomicBool,
                            embedded_count: &mut u64,
                            model_id: &'static str,
                            blocking: bool| {
        loop {
            let item = if blocking {
                rx.recv().ok()
            } else {
                rx.try_recv().ok()
            };
            let Some(msg) = item else { break };
            match msg {
                Ok((hash, emb)) => {
                    *embedded_count += 1;
                    pending_embeddings.push((hash, embed::encode_embedding(&emb)));
                    embeddings_map.insert(hash, emb);
                    if pending_embeddings.len() >= batch && cache_error.is_none() {
                        if let Err(e) =
                            cache.put_features_batch(pending_embeddings, EMBED_PIPELINE, model_id)
                        {
                            *cache_error = Some(e);
                            stop.store(true, Ordering::Relaxed);
                        }
                        pending_embeddings.clear();
                    }
                }
                Err(e) => {
                    if embed_error.is_none() {
                        *embed_error = Some(e);
                    }
                    stop.store(true, Ordering::Relaxed);
                }
            }
        }
    };

    let decode_budget = read::Budget::new(decode::DECODE_BUDGET);
    std::thread::scope(|s| {
        // The readers, decoders and embedder watch `stop`: user cancel, cache or embed error.
        s.spawn(|| {
            while !reading_done.load(Ordering::Relaxed) {
                if opts.cancel.load(Ordering::Relaxed) {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        });

        // Optional single GPU inference thread consuming preprocessed letterbox tensors from
        // decoder workers and sending L2-normalized embeddings back on an unbounded channel
        // (deadlock-free: inference never blocks on the main thread).
        let (ten_tx_opt, emb_res_rx) = if let Some(mut emb) = embedder.take() {
            let (ttx, trx) =
                crossbeam_channel::bounded::<([u8; 32], Vec<f32>)>((embed_batch_size * 2).max(16));
            let (etx, erx) =
                crossbeam_channel::unbounded::<Result<([u8; 32], Embedding), EmbedError>>();
            let stop = &stop;
            let side = embed::EMBED_SIZE as usize;
            let tensor_elems = 3 * side * side;
            s.spawn(move || {
                let mut hashes: Vec<[u8; 32]> = Vec::with_capacity(embed_batch_size);
                let mut batch_buf: Vec<f32> = Vec::with_capacity(embed_batch_size * tensor_elems);
                let flush = |emb: &mut SscdEmbedder,
                             hashes: &mut Vec<[u8; 32]>,
                             buf: &mut Vec<f32>|
                 -> bool {
                    if hashes.is_empty() {
                        return true;
                    }
                    let count = hashes.len();
                    let owned = std::mem::take(buf);
                    match emb.embed_batch_owned(owned, count) {
                        Ok(vecs) => {
                            progress
                                .embedded
                                .fetch_add(vecs.len() as u64, Ordering::Relaxed);
                            for (&h, v) in hashes.iter().zip(vecs) {
                                if etx.send(Ok((h, v))).is_err() {
                                    return false;
                                }
                            }
                            hashes.clear();
                            buf.reserve(embed_batch_size * tensor_elems);
                            true
                        }
                        Err(e) => {
                            let _ = etx.send(Err(e));
                            stop.store(true, Ordering::Relaxed);
                            hashes.clear();
                            false
                        }
                    }
                };
                for (hash, tensor) in trx {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    hashes.push(hash);
                    batch_buf.extend_from_slice(&tensor);
                    if hashes.len() >= embed_batch_size
                        && !flush(&mut emb, &mut hashes, &mut batch_buf)
                    {
                        break;
                    }
                }
                if !stop.load(Ordering::Relaxed) {
                    let _ = flush(&mut emb, &mut hashes, &mut batch_buf);
                }
            });
            (Some(ttx), Some(erx))
        } else {
            (None, None)
        };

        // Bounded jobs channel -> worker pool -> unbounded results channel (no deadlock possible:
        // workers never block on sending results and always drop `Bytes` to release read permits).
        let (mut dec_tx, res_rx) = if opts.decode {
            let workers = if opts.decode_threads == 0 {
                std::thread::available_parallelism()
                    .map_or(8, usize::from)
                    .clamp(1, 16)
            } else {
                opts.decode_threads.clamp(1, 64)
            };
            let (dtx, drx) = crossbeam_channel::bounded::<DecodeJob>(workers * 2);
            let (rtx, rrx) = crossbeam_channel::unbounded::<([u8; 32], Stage2Result)>();
            for _ in 0..workers {
                let decode_budget = &decode_budget;
                let drx = drx.clone();
                let rtx = rtx.clone();
                let ttx = ten_tx_opt.clone();
                let stop = &stop;
                s.spawn(move || {
                    for job in drx {
                        if stop.load(Ordering::Relaxed) {
                            drop(job.bytes);
                            break;
                        }
                        let need = decode::memory_needed(job.kind, &job.bytes, false);
                        let Some(permit) = decode_budget.acquire(need, stop) else {
                            break;
                        };
                        let decoded = decode::decode_image(job.kind, &job.bytes);
                        drop(permit);
                        // Return the read memory budget permit immediately after decoding.
                        drop(job.bytes);
                        match decoded {
                            Ok(d) => {
                                if job.need_embed
                                    && let Some(tx) = &ttx
                                    && d.features.width.min(d.features.height) >= embed_min_side
                                    && let Some(thumb) = d.thumbs.first()
                                    && let Ok(tensor) = embed::preprocess_letterbox(thumb)
                                    && !stop.load(Ordering::Relaxed)
                                {
                                    let _ = tx.send((job.hash, tensor));
                                }
                                if job.need_stage2 {
                                    progress.decoded.fetch_add(1, Ordering::Relaxed);
                                    if rtx
                                        .send((job.hash, Stage2Result::Ok(Box::new(d.features))))
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                            }
                            Err(skip) => {
                                if job.need_stage2 {
                                    progress.skipped_images.fetch_add(1, Ordering::Relaxed);
                                    progress.decoded.fetch_add(1, Ordering::Relaxed);
                                    let res = Stage2Result::Skipped {
                                        kind: skip.kind,
                                        reason: skip.reason,
                                    };
                                    if rtx.send((job.hash, res)).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                });
            }
            drop(drx);
            drop(rtx);
            drop(ten_tx_opt);
            (Some(dtx), Some(rrx))
        } else {
            drop(ten_tx_opt);
            (None, None)
        };

        read::read_files(fs, &paths, &read_opts, &stop, |done| {
            let i = readers[done.job];
            progress.read.fetch_add(1, Ordering::Relaxed);
            match done.result {
                Ok(mut rf) => {
                    progress
                        .read_bytes
                        .fetch_add(rf.bytes_read, Ordering::Relaxed);
                    report.stats.read += 1;
                    report.stats.bytes_read += rf.bytes_read;
                    let rec = FileRecord {
                        file_key: rf.meta.file_key.or(files[i].file_key),
                        size: rf.meta.size,
                        mtime: rf.meta.mtime,
                        kind: rf.kind,
                        hash: rf.hash,
                    };
                    if records[i] != Some(rec) {
                        records[i] = Some(rec);
                        pending.push((keys[i].clone(), rec));
                    }
                    // The links take the result only if the file read is still the one listed
                    // (a path replaced between the listing and the read is another file).
                    let same = match (rf.meta.file_key, files[i].file_key) {
                        (Some(a), Some(b)) => a == b,
                        _ => true,
                    };
                    for &j in links.get(&i).into_iter().flatten() {
                        if same {
                            // Each name keeps the size and time its own listing shows, so the
                            // next scan hits; the contents are the physical file's.
                            let link = FileRecord {
                                size: files[j].size,
                                mtime: files[j].mtime,
                                ..rec
                            };
                            records[j] = Some(link);
                            pending.push((keys[j].clone(), link));
                        } else {
                            report.failures.push(Failure {
                                path: files[j].path.clone(),
                                reason:
                                    "a hard link of it was replaced during the scan: scan again"
                                        .into(),
                            });
                        }
                    }
                    on_read(&files[i], &mut rf);
                    if let Some(dtx) = &dec_tx
                        && !stop.load(Ordering::Relaxed)
                        && rf.kind.is_image()
                        && let Some(hash) = rf.hash
                    {
                        let need_stage2 = queued_stage2.insert(hash);
                        let need_embed = embed_model_id.is_some() && queued_embed.insert(hash);
                        if need_stage2 || need_embed {
                            if let Some(bytes) = rf.bytes.take() {
                                let _ = dtx.send(DecodeJob {
                                    hash,
                                    kind: rf.kind,
                                    bytes,
                                    need_stage2,
                                    need_embed,
                                });
                            } else if need_stage2 {
                                let res = Stage2Result::Skipped {
                                    kind: SkipKind::ExceedsReadBudget,
                                    reason: format!(
                                        "file ({} bytes) exceeds read memory budget",
                                        rf.meta.size
                                    ),
                                };
                                report.stats.decoded += 1;
                                progress.decoded.fetch_add(1, Ordering::Relaxed);
                                progress.skipped_images.fetch_add(1, Ordering::Relaxed);
                                pending_features.push((hash, res.encode()));
                                features_map.insert(hash, res);
                            } else if need_embed {
                                report.failures.push(Failure {
                                    path: files[i].path.clone(),
                                    reason: format!(
                                        "file ({} bytes) exceeds read memory budget for embedding",
                                        rf.meta.size
                                    ),
                                });
                            }
                        }
                    }
                }
                Err(ReadError::Cancelled) => {}
                Err(e) => {
                    let reason = e.to_string();
                    for &j in std::iter::once(&i).chain(links.get(&i).into_iter().flatten()) {
                        report.failures.push(Failure {
                            path: files[j].path.clone(),
                            reason: reason.clone(),
                        });
                    }
                }
            }
            if let Some(rrx) = &res_rx {
                drain_features(
                    rrx,
                    &mut features_map,
                    &mut pending_features,
                    cache,
                    &mut cache_error,
                    &stop,
                    &mut report.stats.decoded,
                    false,
                );
            }
            if let (Some(erx), Some(model_id)) = (&emb_res_rx, embed_model_id) {
                drain_embeddings(
                    erx,
                    &mut embeddings_map,
                    &mut pending_embeddings,
                    cache,
                    &mut cache_error,
                    &mut embed_error,
                    &stop,
                    &mut report.stats.embedded,
                    model_id,
                    false,
                );
            }
            if pending.len() >= batch && cache_error.is_none() {
                if let Err(e) = cache.put_batch(&pending) {
                    cache_error = Some(e);
                    stop.store(true, Ordering::Relaxed);
                }
                pending.clear();
            }
        });
        // Close the job channel so workers finish in-flight images and exit, then drain results.
        drop(dec_tx.take());
        if let Some(rrx) = &res_rx {
            drain_features(
                rrx,
                &mut features_map,
                &mut pending_features,
                cache,
                &mut cache_error,
                &stop,
                &mut report.stats.decoded,
                true,
            );
        }
        if let (Some(erx), Some(model_id)) = (&emb_res_rx, embed_model_id) {
            drain_embeddings(
                erx,
                &mut embeddings_map,
                &mut pending_embeddings,
                cache,
                &mut cache_error,
                &mut embed_error,
                &stop,
                &mut report.stats.embedded,
                model_id,
                true,
            );
        }
        drop(reading_done_guard);
    });
    report.stats.reading = t.elapsed();
    if let Some(e) = cache_error {
        return Err(EngineError::Cache(e));
    }
    if let Some(e) = embed_error {
        // Persist all file records, Stage 2 features, and embeddings completed before the error
        // so the next scan resumes without redoing them.
        let _ = cache.put_batch(&pending);
        let _ = cache.put_features_batch(&pending_features, STAGE2_PIPELINE, STAGE2_MODEL);
        if let Some(model_id) = embed_model_id {
            let _ = cache.put_features_batch(&pending_embeddings, EMBED_PIPELINE, model_id);
        }
        let _ = cache.checkpoint();
        return Err(EngineError::Embed(e));
    }

    // 4. Saving: last batch, and pruning after a complete scan only.
    progress.set_phase(Phase::Saving);
    let t = Instant::now();
    cache.put_batch(&pending)?;
    drop(pending);
    cache.put_features_batch(&pending_features, STAGE2_PIPELINE, STAGE2_MODEL)?;
    drop(pending_features);
    if let Some(model_id) = embed_model_id {
        cache.put_features_batch(&pending_embeddings, EMBED_PIPELINE, model_id)?;
    }
    drop(pending_embeddings);
    report.cancelled = opts.cancel.load(Ordering::Relaxed);
    if !report.cancelled {
        let seen: HashSet<String> = keys.into_iter().collect();
        let keep_under: Vec<PathBuf> = report.scan.skipped.iter().map(|s| s.path.clone()).collect();
        report.stats.pruned_files = cache.prune_files(opts.roots, &seen, &keep_under)?;
        report.stats.pruned_features = cache.prune_features()?;
    }
    cache.checkpoint()?;
    report.stats.saving = t.elapsed();

    // 5. Exact duplicates & Stage 2 same-pixels groups / skipped images.
    let mut hashed = Vec::new();
    let mut skipped_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut kinds_by_hash: HashMap<[u8; 32], (Kind, u64)> = HashMap::new();
    for (f, rec) in report.scan.files.iter().zip(&records) {
        let Some(rec) = rec else { continue };
        *report.kinds.entry(rec.kind).or_default() += 1;
        if let (true, Some(hash)) = (rec.kind.is_image(), rec.hash) {
            kinds_by_hash.entry(hash).or_insert((rec.kind, rec.size));
            hashed.push(HashedFile {
                path: f.path.clone(),
                size: rec.size,
                file_key: f.file_key.or(rec.file_key),
                hash,
            });
            if opts.decode
                && let Some(Stage2Result::Skipped { kind, reason }) = features_map.get(&hash)
            {
                skipped_hashes.insert(hash);
                report.skipped_images.push(SkippedImage {
                    path: f.path.clone(),
                    kind: rec.kind,
                    skip_kind: *kind,
                    reason: reason.clone(),
                });
            }
        }
    }
    report
        .skipped_images
        .sort_by_cached_key(|s| path_key(&s.path));
    report.stats.skipped_images = skipped_hashes.len() as u64;
    report.images = hashed.len() as u64;
    if !report.cancelled {
        report.grouping = exact::group(&hashed);
        if opts.decode {
            let items: Vec<(PathBuf, [u8; 32], &ImageFeatures)> = report
                .grouping
                .representatives
                .iter()
                .filter_map(|(path, hash)| match features_map.get(hash) {
                    Some(Stage2Result::Ok(feat)) => Some((path.clone(), *hash, feat.as_ref())),
                    _ => None,
                })
                .collect();
            report.same_pixels = features::group_same_pixels(&items);

            if let Some(s3) = stage3 {
                run_stage3_search(
                    &items,
                    &embeddings_map,
                    &s3.knn,
                    progress,
                    opts.cancel,
                    &mut report,
                )?;
            }

            if !report.cancelled
                && let Some(s4) = opts.stage4
            {
                run_stage4_verify_and_group(
                    fs,
                    &items,
                    &kinds_by_hash,
                    &s4,
                    opts,
                    progress,
                    &mut report,
                );
            }
        }
    }
    progress.set_phase(Phase::Done);
    Ok(report)
}

fn run_stage3_search(
    items: &[(PathBuf, [u8; 32], &ImageFeatures)],
    embeddings_map: &HashMap<[u8; 32], Embedding>,
    knn_opts: &KnnOptions,
    progress: &Progress,
    cancel: &AtomicBool,
    report: &mut ScanReport,
) -> Result<(), EngineError> {
    progress.set_phase(Phase::Searching);
    let t = Instant::now();
    // Collapse `same_pixels` equivalence classes to their canonical representative (`members[0]`)
    // before kNN so identical-pixel copies in different formats never crowd out true re-encoded or
    // edited neighbors.
    let mut same_px_non_canon: HashSet<[u8; 32]> = HashSet::new();
    let mut same_px_emb_fallback: HashMap<[u8; 32], [u8; 32]> = HashMap::new();
    for group in &report.same_pixels {
        let Some(canon) = group.members.first() else {
            continue;
        };
        for m in group.members.iter().skip(1) {
            same_px_non_canon.insert(m.content_hash);
        }
        if !embeddings_map.contains_key(&canon.content_hash)
            && let Some(donor) = group
                .members
                .iter()
                .skip(1)
                .find(|m| embeddings_map.contains_key(&m.content_hash))
        {
            same_px_emb_fallback.insert(canon.content_hash, donor.content_hash);
        }
    }
    let search_items: Vec<SearchItem<'_>> = items
        .iter()
        .filter(|(_, hash, _)| !same_px_non_canon.contains(hash))
        .map(|(path, hash, feat)| {
            let emb_key = same_px_emb_fallback.get(hash).unwrap_or(hash);
            SearchItem {
                hash: *hash,
                representative: path.as_path(),
                features: feat,
                embedding: embeddings_map.get(emb_key),
            }
        })
        .collect();
    let knn_out = knn::find_candidates(&search_items, knn_opts, cancel)?;
    report.stats.searching = t.elapsed();
    report.stats.knn = knn_out.stats;
    report.knn_fallback = knn_out.fallback_reason;
    if knn_out.cancelled {
        report.cancelled = true;
    } else {
        report.candidates = knn_out.candidates;
    }
    Ok(())
}

fn run_stage4_verify_and_group<F: FsView + Opener>(
    fs: &F,
    items: &[(PathBuf, [u8; 32], &ImageFeatures)],
    kinds_by_hash: &HashMap<[u8; 32], (Kind, u64)>,
    s4: &Stage4Options,
    opts: &EngineOptions<'_>,
    progress: &Progress,
    report: &mut ScanReport,
) {
    progress.set_phase(Phase::Verifying);
    progress
        .to_verify
        .store(report.candidates.len() as u64, Ordering::Relaxed);
    let t = Instant::now();
    let reps: HashMap<[u8; 32], VerifyRep<'_>> = items
        .iter()
        .map(|(path, hash, feat)| {
            let kind = kinds_by_hash.get(hash).map_or(Kind::Unknown, |&(k, _)| k);
            (
                *hash,
                VerifyRep {
                    path: path.as_path(),
                    kind,
                    features: feat,
                },
            )
        })
        .collect();
    let v_out = verify::verify_candidates(
        fs,
        &report.candidates,
        &reps,
        &verify::VerifyContext {
            opts: &s4.verify,
            read_opts: &opts.read,
            decode_threads: opts.decode_threads,
            cancel: opts.cancel,
            progress: Some(&progress.verified),
        },
    );
    report.stats.verify = v_out.stats;
    if v_out.cancelled {
        report.cancelled = true;
    } else {
        let features_ref: HashMap<[u8; 32], &ImageFeatures> =
            items.iter().map(|(_, hash, feat)| (*hash, *feat)).collect();
        let kind_only: HashMap<[u8; 32], Kind> =
            kinds_by_hash.iter().map(|(&h, &(k, _))| (h, k)).collect();
        let size_only: HashMap<[u8; 32], u64> =
            kinds_by_hash.iter().map(|(&h, &(_, sz))| (h, sz)).collect();
        let contents =
            groups::collect_content_meta(&report.grouping, &features_ref, &kind_only, &size_only);
        let mut grouped = groups::build_groups(&contents, &report.same_pixels, &v_out.verdicts);
        if !s4.all_alerts {
            groups::keep_review_sets(&mut grouped);
        }
        report.stats.groups = grouped.stats;
        report.green_groups = grouped.green_groups;
        report.yellow_alerts = grouped.yellow_alerts;
    }
    report.stats.verifying = t.elapsed();
}

// ---- Unified ScanJob seam shared by CLI (`main.rs`) and UI (`workspace.rs`) ----------------

/// High-level scan job configuration shared by both the CLI and desktop UI so safety checks
/// (`is_drive_root`, output paths outside scanned roots, model discovery, cache & session saving)
/// stay in one single source of truth.
#[derive(Debug, Clone)]
pub struct ScanJobConfig {
    pub roots: Vec<PathBuf>,
    pub exclude: Vec<PathBuf>,
    pub cache_path: PathBuf,
    pub session_path: Option<PathBuf>,
    /// Extra output files (e.g. JSON/CSV reports) checked for non-existence and root isolation.
    pub report_outputs: Vec<(&'static str, PathBuf)>,
    pub read: ReadOptions,
    pub decode: bool,
    pub decode_threads: usize,
    pub run_stage3: bool,
    pub run_stage4: bool,
    pub model_path: Option<PathBuf>,
    pub embed_ep: EpPreference,
    pub embed_min_side: u32,
    pub knn: KnnOptions,
    pub verify: VerifyOptions,
    /// See [`Stage4Options::all_alerts`].
    pub all_alerts: bool,
    pub allow_drive_root: bool,
}

/// Validated absolute paths ready for [`run_scan_job`].
#[derive(Debug, Clone)]
pub struct ValidatedScanJob {
    pub roots: Vec<PathBuf>,
    pub exclude: Vec<PathBuf>,
    pub cache_path: PathBuf,
    pub session_path: Option<PathBuf>,
    pub report_outputs: Vec<(&'static str, PathBuf)>,
    pub model_path: Option<PathBuf>,
}

/// Result of [`run_scan_job`].
#[derive(Debug)]
pub struct ScanJobOutcome {
    pub validated: ValidatedScanJob,
    pub report: ScanReport,
    pub warnings: Vec<String>,
}

/// Errors returned while validating or executing a [`ScanJobConfig`].
#[derive(Debug)]
pub enum ScanJobError {
    EmptyRoots,
    NotAFolder(PathBuf),
    DriveRootNotAllowed(PathBuf),
    OutputExists(PathBuf),
    OutputParentMissing {
        what: &'static str,
        path: PathBuf,
    },
    OutputInsideRoot {
        what: &'static str,
        path: PathBuf,
        root: PathBuf,
    },
    DuplicateOutput(PathBuf),
    Io(std::io::Error),
    Engine(EngineError),
    Session(SessionError),
}

impl std::fmt::Display for ScanJobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyRoots => f.write_str("scan needs at least one folder"),
            Self::NotAFolder(p) => write!(f, "not a folder: {}", p.display()),
            Self::DriveRootNotAllowed(p) => write!(
                f,
                "{} is a whole drive: pass --allow-drive-root to scan it",
                p.display()
            ),
            Self::OutputExists(p) => {
                write!(
                    f,
                    "{} already exists (reports never overwrite)",
                    p.display()
                )
            }
            Self::OutputParentMissing { what, path } => {
                write!(
                    f,
                    "the folder of the {what} does not exist: {}",
                    path.display()
                )
            }
            Self::OutputInsideRoot { what, path, root } => write!(
                f,
                "the {what} {} is inside the scanned folder {}: put it elsewhere",
                path.display(),
                root.display()
            ),
            Self::DuplicateOutput(p) => write!(f, "{} is given twice", p.display()),
            Self::Io(e) => write!(f, "scan I/O error: {e}"),
            Self::Engine(e) => write!(f, "{e}"),
            Self::Session(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ScanJobError {}

impl From<std::io::Error> for ScanJobError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<EngineError> for ScanJobError {
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}

impl From<CacheError> for ScanJobError {
    fn from(e: CacheError) -> Self {
        Self::Engine(EngineError::Cache(e))
    }
}

impl From<EmbedError> for ScanJobError {
    fn from(e: EmbedError) -> Self {
        Self::Engine(EngineError::Embed(e))
    }
}

impl From<SessionError> for ScanJobError {
    fn from(e: SessionError) -> Self {
        Self::Session(e)
    }
}

/// Validates every root, exclusion, cache, session, and report path for a [`ScanJobConfig`]
/// before opening any file or database.
///
/// # Errors
/// Returns [`ScanJobError`] if any root is invalid/whole-drive, if any output lies inside a
/// scanned root, if two outputs collide, or if an explicit SSCD model path is missing.
pub fn validate_scan_job(cfg: &ScanJobConfig) -> Result<ValidatedScanJob, ScanJobError> {
    if cfg.roots.is_empty() {
        return Err(ScanJobError::EmptyRoots);
    }
    let mut roots = Vec::with_capacity(cfg.roots.len());
    for r in &cfg.roots {
        let abs = std::path::absolute(r)?;
        if !std::fs::metadata(&abs).is_ok_and(|m| m.is_dir()) {
            return Err(ScanJobError::NotAFolder(abs));
        }
        if is_drive_root(&abs) && !cfg.allow_drive_root {
            return Err(ScanJobError::DriveRootNotAllowed(abs));
        }
        roots.push(abs);
    }
    let exclude: Vec<PathBuf> = cfg
        .exclude
        .iter()
        .map(std::path::absolute)
        .collect::<Result<_, _>>()?;
    let cache_path = std::path::absolute(&cfg.cache_path)?;
    let mut outputs: Vec<(&'static str, PathBuf)> = vec![("cache", cache_path.clone())];
    let session_path = match &cfg.session_path {
        Some(p) => {
            let abs = std::path::absolute(p)?;
            outputs.push(("session", abs.clone()));
            Some(abs)
        }
        None => None,
    };
    let mut report_outputs = Vec::with_capacity(cfg.report_outputs.len());
    for &(what, ref out) in &cfg.report_outputs {
        let abs = std::path::absolute(out)?;
        if abs.try_exists()? {
            return Err(ScanJobError::OutputExists(abs));
        }
        if !abs.parent().is_some_and(Path::is_dir) {
            return Err(ScanJobError::OutputParentMissing { what, path: abs });
        }
        outputs.push((what, abs.clone()));
        report_outputs.push((what, abs));
    }
    for (i, &(what, ref out)) in outputs.iter().enumerate() {
        if let Some(root) = roots.iter().find(|r| is_within(out, r)) {
            return Err(ScanJobError::OutputInsideRoot {
                what,
                path: out.clone(),
                root: root.clone(),
            });
        }
        if outputs[..i].iter().any(|(_, o)| same_path(o, out)) {
            return Err(ScanJobError::DuplicateOutput(out.clone()));
        }
    }
    let model_path = if cfg.decode && cfg.run_stage3 {
        embed::discover_model(cfg.model_path.as_deref())?
    } else {
        None
    };
    Ok(ValidatedScanJob {
        roots,
        exclude,
        cache_path,
        session_path,
        report_outputs,
        model_path,
    })
}

/// Validates and runs a complete Stage 1–4 scan job on `RealFs`, opening the cache, checkpointing
/// on completion, and persisting the SQLite [`ReviewSession`] when `session_path` is set.
///
/// # Errors
/// Returns [`ScanJobError`] on validation, cache, engine, or session save failure.
pub fn run_scan_job(
    cfg: &ScanJobConfig,
    cancel: &AtomicBool,
    progress: &Progress,
) -> Result<ScanJobOutcome, ScanJobError> {
    let validated = validate_scan_job(cfg)?;
    if let Some(dir) = validated
        .cache_path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
    {
        std::fs::create_dir_all(dir)?;
    }
    let mut cache = Cache::open(&validated.cache_path)?;

    let stage3 = if cfg.decode && cfg.run_stage3 {
        Some(Stage3Options {
            model_path: validated.model_path.as_deref(),
            embed_ep: cfg.embed_ep,
            batch_size: DEFAULT_BATCH_SIZE,
            min_side: cfg.embed_min_side,
            knn: cfg.knn,
        })
    } else {
        None
    };
    let stage4 = if stage3.is_some() && cfg.run_stage4 {
        Some(Stage4Options {
            verify: cfg.verify,
            all_alerts: cfg.all_alerts,
        })
    } else {
        None
    };

    let opts = EngineOptions {
        roots: &validated.roots,
        exclude: &validated.exclude,
        read: cfg.read,
        decode: cfg.decode,
        decode_threads: cfg.decode_threads,
        stage3,
        stage4,
        batch: 5000,
        cancel,
        progress,
    };
    let report = run(&RealFs, &mut cache, &opts, |_, _| {})?;
    let mut warnings = Vec::new();
    if let Some(msg) = &report.embed_fallback {
        warnings.push(msg.clone());
    }
    if let Some(msg) = &report.knn_fallback {
        warnings.push(msg.clone());
    }
    if !report.cancelled
        && let Some(sess_path) = &validated.session_path
    {
        if let Some(dir) = sess_path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let mut sess = ReviewSession::open(sess_path)?;
        sess.save_scan(&validated.roots, &report)?;
    }
    Ok(ScanJobOutcome {
        validated,
        report,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::MemFs;
    use proptest::prelude::*;
    use std::path::Path;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR";

    fn png(tag: u8) -> Vec<u8> {
        let mut v = PNG.to_vec();
        v.extend_from_slice(&[tag; 50]);
        v
    }

    fn key(id: u128) -> Option<FileKey> {
        Some(FileKey { volume: 1, id })
    }

    struct Run {
        report: ScanReport,
        opens: usize,
    }

    fn run_on(fs: &MemFs, cache: &mut Cache, cancel: &AtomicBool) -> Run {
        let before = fs.open_count();
        let roots = [PathBuf::from(r"F:\lib")];
        let progress = Progress::default();
        let opts = EngineOptions {
            roots: &roots,
            exclude: &[],
            read: ReadOptions {
                threads: 3,
                ..ReadOptions::default()
            },
            decode: false,
            decode_threads: 0,
            stage3: None,
            stage4: None,
            batch: 2,
            cancel,
            progress: &progress,
        };
        let report = run(fs, cache, &opts, |_, _| {}).unwrap();
        Run {
            report,
            opens: fs.open_count() - before,
        }
    }

    fn library() -> MemFs {
        let mut fs = MemFs::default();
        fs.put(Path::new(r"F:\lib\a\1.png"), &png(1), 10, key(1));
        fs.put(Path::new(r"F:\lib\b\1 copy.png"), &png(1), 11, key(2));
        fs.put(Path::new(r"F:\lib\b\2.png"), &png(2), 12, key(3));
        // A hard link of a\1.png: the same physical file.
        fs.put(Path::new(r"F:\lib\c\link.png"), &png(1), 10, key(1));
        fs.put(
            Path::new(r"F:\lib\c\video.mp4"),
            b"not an image at all",
            13,
            key(5),
        );
        fs.put(Path::new(r"F:\lib\d\3.png"), &png(1), 14, None);
        fs
    }

    #[test]
    fn first_scan_reads_each_physical_file_once_and_groups() {
        let fs = library();
        let mut cache = Cache::in_memory().unwrap();
        let r = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(r.opens, 5, "the hard link is not read twice");
        let s = r.report.stats;
        assert_eq!((s.files, s.read, s.hard_link_reuse), (6, 5, 1));
        assert_eq!(r.report.images, 5);
        assert_eq!(r.report.kinds[&Kind::Unknown], 1);
        let groups = &r.report.grouping.groups;
        assert_eq!(groups.len(), 1);
        let paths: Vec<Vec<PathBuf>> = groups[0].copies.iter().map(|c| c.paths.clone()).collect();
        assert_eq!(
            paths,
            [
                vec![
                    PathBuf::from(r"F:\lib\a\1.png"),
                    PathBuf::from(r"F:\lib\c\link.png")
                ],
                vec![PathBuf::from(r"F:\lib\b\1 copy.png")],
                vec![PathBuf::from(r"F:\lib\d\3.png")],
            ]
        );
        assert_eq!(r.report.grouping.hard_links.len(), 1);
        assert_eq!(cache.file_count().unwrap(), 6);
    }

    #[test]
    fn second_scan_reads_nothing_and_finds_the_same_groups() {
        let fs = library();
        let mut cache = Cache::in_memory().unwrap();
        let first = run_on(&fs, &mut cache, &AtomicBool::new(false));
        let second = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(second.opens, 0);
        assert_eq!(second.report.stats.from_cache, 6);
        assert_eq!(second.report.grouping, first.report.grouping);
    }

    #[test]
    fn changed_moved_and_deleted_files() {
        let mut fs = library();
        let mut cache = Cache::in_memory().unwrap();
        run_on(&fs, &mut cache, &AtomicBool::new(false));
        // Changed: new time and contents -> read again.
        fs.put(Path::new(r"F:\lib\b\2.png"), &png(9), 99, key(3));
        // Moved: same file key, size and time under a new path -> not read.
        fs.forget(Path::new(r"F:\lib\b\1 copy.png"));
        fs.put(Path::new(r"F:\lib\e\moved.png"), &png(1), 11, key(2));
        // Deleted.
        fs.forget(Path::new(r"F:\lib\d\3.png"));
        let r = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(r.opens, 1);
        assert_eq!((r.report.stats.moved, r.report.stats.read), (1, 1));
        assert_eq!(
            r.report.stats.pruned_files, 2,
            "old path of the move and the deleted file"
        );
        assert_eq!(cache.get(r"f:\lib\d\3.png").unwrap(), None);
        assert_eq!(cache.file_count().unwrap(), 5);
        assert_eq!(r.report.grouping.groups[0].copies.len(), 2);
    }

    #[test]
    fn a_stale_hard_link_is_read_again_with_its_physical_file() {
        let mut fs = MemFs::default();
        fs.put(Path::new(r"F:\lib\a.png"), &png(1), 10, key(1));
        fs.put(Path::new(r"F:\lib\b.png"), &png(1), 10, key(1));
        fs.put(Path::new(r"F:\lib\c.png"), &png(1), 10, key(2));
        let mut cache = Cache::in_memory().unwrap();
        run_on(&fs, &mut cache, &AtomicBool::new(false));
        // a.png is rewritten through its own name: NTFS updates that entry only, so b.png
        // still lists the old size and time while its contents are the new ones.
        let mut new = png(7);
        new.push(0);
        fs.put(Path::new(r"F:\lib\a.png"), &new, 20, key(1));
        fs.set_listing(Path::new(r"F:\lib\b.png"), png(1).len() as u64, 10);
        let r = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(r.opens, 1, "one read for the physical file");
        assert!(
            r.report.grouping.groups.is_empty(),
            "the physical file a+b must not join c: {:?}",
            r.report.grouping.groups
        );
        assert_eq!(r.report.grouping.hard_links.len(), 1);
        let again = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(again.opens, 0, "each name is cached with its own listing");
    }

    #[test]
    fn failures_are_reported_and_retried() {
        let mut fs = library();
        fs.set_open_error(Path::new(r"F:\lib\b\2.png"), "access denied");
        let mut cache = Cache::in_memory().unwrap();
        let r = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(
            r.report.failures,
            [Failure {
                path: PathBuf::from(r"F:\lib\b\2.png"),
                reason: "cannot open: access denied".into()
            }]
        );
        let r = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(r.opens, 1, "the failed file is tried again");
    }

    #[test]
    fn unlistable_folders_keep_their_cache_rows() {
        let mut fs = library();
        let mut cache = Cache::in_memory().unwrap();
        run_on(&fs, &mut cache, &AtomicBool::new(false));
        fs.set_error(Path::new(r"F:\lib\b"), "access denied");
        let r = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(r.report.stats.pruned_files, 0);
        assert_eq!(cache.file_count().unwrap(), 6);
    }

    #[test]
    fn a_cancelled_listing_writes_nothing() {
        let fs = library();
        let mut cache = Cache::in_memory().unwrap();
        let r = run_on(&fs, &mut cache, &AtomicBool::new(true));
        assert!(r.report.cancelled);
        assert_eq!((r.opens, cache.file_count().unwrap()), (0, 0));
    }

    fn real_png(w: u32, h: u32, seed: u8) -> (Vec<u8>, Vec<u8>) {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (x as u8).wrapping_add(seed);
                let g = (y as u8).wrapping_mul(3);
                let b = (x.wrapping_add(y) as u8).wrapping_add(seed);
                rgba.extend_from_slice(&[r, g, b, 255]);
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
        let mut png_bytes = Vec::new();
        let mut enc = png::Encoder::new(&mut png_bytes, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&rgba).unwrap();
        drop(writer);
        let bmp_img = image::RgbImage::from_raw(w, h, rgb).unwrap();
        let mut bmp_bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(bmp_img)
            .write_to(&mut bmp_bytes, image::ImageFormat::Bmp)
            .unwrap();
        (png_bytes, bmp_bytes.into_inner())
    }

    fn run_stage2(fs: &MemFs, cache: &mut Cache) -> Run {
        let before = fs.open_count();
        let roots = [PathBuf::from(r"F:\lib")];
        let progress = Progress::default();
        let cancel = AtomicBool::new(false);
        let opts = EngineOptions {
            roots: &roots,
            exclude: &[],
            read: ReadOptions {
                threads: 2,
                ..ReadOptions::default()
            },
            decode: true,
            decode_threads: 2,
            stage3: None,
            stage4: None,
            batch: 2,
            cancel: &cancel,
            progress: &progress,
        };
        let report = run(fs, cache, &opts, |_, _| {}).unwrap();
        Run {
            report,
            opens: fs.open_count() - before,
        }
    }

    #[test]
    fn stage2_decodes_once_per_hash_groups_same_pixels_and_skips_corrupt() {
        let (png1, bmp1) = real_png(24, 24, 10);
        let (png2, _) = real_png(24, 24, 90);
        let mut fs = MemFs::default();
        fs.put(Path::new(r"F:\lib\a.png"), &png1, 10, key(1));
        fs.put(Path::new(r"F:\lib\a_copy.png"), &png1, 11, key(2));
        fs.put(Path::new(r"F:\lib\a_same_px.bmp"), &bmp1, 12, key(3));
        fs.put(Path::new(r"F:\lib\other.png"), &png2, 13, key(4));
        fs.put(Path::new(r"F:\lib\bad.png"), &png(5), 14, key(5));
        fs.put(Path::new(r"F:\lib\notes.txt"), b"hello", 15, key(6));

        let mut cache = Cache::in_memory().unwrap();
        let first = run_stage2(&fs, &mut cache);
        assert_eq!(first.opens, 6);
        // 4 unique image hashes (png1 shared by a.png & a_copy.png, bmp1, png2, bad.png).
        assert_eq!(first.report.stats.decoded, 4);
        assert_eq!(first.report.stats.skipped_images, 1);
        assert_eq!(first.report.skipped_images.len(), 1);
        assert_eq!(
            first.report.skipped_images[0].path,
            PathBuf::from(r"F:\lib\bad.png")
        );
        assert_eq!(first.report.grouping.groups.len(), 1);
        assert_eq!(first.report.same_pixels.len(), 1);
        assert_eq!(first.report.same_pixels[0].members.len(), 2);

        // Second scan: 0 reads, all features from cache, identical groups & skips.
        let second = run_stage2(&fs, &mut cache);
        assert_eq!(second.opens, 0);
        assert_eq!(second.report.stats.decoded, 0);
        assert_eq!(second.report.stats.features_from_cache, 4);
        assert_eq!(second.report.same_pixels, first.report.same_pixels);
        assert_eq!(second.report.skipped_images, first.report.skipped_images);
    }

    #[test]
    fn stage2_upgrades_stage1_cache_reading_one_copy_per_hash() {
        let (png1, bmp1) = real_png(20, 20, 42);
        let mut fs = MemFs::default();
        fs.put(Path::new(r"F:\lib\a.png"), &png1, 10, key(1));
        fs.put(Path::new(r"F:\lib\a_copy.png"), &png1, 11, key(2));
        fs.put(Path::new(r"F:\lib\a.bmp"), &bmp1, 12, key(3));
        fs.put(Path::new(r"F:\lib\video.mp4"), b"not image", 13, key(4));

        let mut cache = Cache::in_memory().unwrap();
        let s1 = run_on(&fs, &mut cache, &AtomicBool::new(false));
        assert_eq!(s1.opens, 4);

        // Now run Stage 2 on the Stage 1 cache: reads only 1 copy of png1 + bmp1 (skips a_copy and video).
        let s2 = run_stage2(&fs, &mut cache);
        assert_eq!(s2.opens, 2);
        assert_eq!(s2.report.stats.decoded, 2);
        assert_eq!(s2.report.same_pixels.len(), 1);

        // Third run: 0 reads.
        let s3 = run_stage2(&fs, &mut cache);
        assert_eq!(s3.opens, 0);
        assert_eq!(s3.report.stats.features_from_cache, 2);
        assert_eq!(s3.report.same_pixels.len(), 1);
    }

    #[test]
    fn stage3_finds_phash_candidates_without_model_and_skips_same_pixels() {
        // Textured 64x64 image with strong multi-frequency DCT energy so a 1-pixel tweak keeps
        // pHash nearly identical while changing pixel_hash.
        let make_rgba = |tweak: bool| {
            let mut rgba = Vec::with_capacity(64 * 64 * 4);
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let wave = ((x as f32 * 0.25).sin() * 60.0 + (y as f32 * 0.19).cos() * 50.0)
                        + if (x / 16 + y / 16).is_multiple_of(2) {
                            40.0
                        } else {
                            -20.0
                        };
                    let mut r = (128.0 + wave).clamp(0.0, 255.0) as u8;
                    let g = (100.0 + ((x * 5 + y * 3) % 97) as f32).clamp(0.0, 255.0) as u8;
                    let b = (80.0 + ((x * 7 + y * 11) % 131) as f32).clamp(0.0, 255.0) as u8;
                    if tweak && x == 0 && y == 0 {
                        r = r.wrapping_add(40);
                    }
                    rgba.extend_from_slice(&[r, g, b, 255]);
                }
            }
            rgba
        };
        let encode_png = |rgba: &[u8]| {
            let mut out = Vec::new();
            let mut enc = png::Encoder::new(&mut out, 64, 64);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(rgba).unwrap();
            out
        };
        let rgba1 = make_rgba(false);
        let png1 = encode_png(&rgba1);
        let rgb1: Vec<u8> = rgba1
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let mut bmp_cur = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(64, 64, rgb1).unwrap())
            .write_to(&mut bmp_cur, image::ImageFormat::Bmp)
            .unwrap();
        let bmp1 = bmp_cur.into_inner();
        let png_edit = encode_png(&make_rgba(true));

        let mut fs = MemFs::default();
        fs.put(Path::new(r"F:\lib\a.png"), &png1, 10, key(1));
        fs.put(Path::new(r"F:\lib\a_same.bmp"), &bmp1, 11, key(2));
        fs.put(Path::new(r"F:\lib\a_edit.png"), &png_edit, 12, key(3));

        let mut cache = Cache::in_memory().unwrap();
        let roots = [PathBuf::from(r"F:\lib")];
        let progress = Progress::default();
        let cancel = AtomicBool::new(false);
        let opts = EngineOptions {
            roots: &roots,
            exclude: &[],
            read: ReadOptions {
                threads: 2,
                ..ReadOptions::default()
            },
            decode: true,
            decode_threads: 2,
            stage3: Some(Stage3Options::default()),
            stage4: None,
            batch: 2,
            cancel: &cancel,
            progress: &progress,
        };
        let report = run(&fs, &mut cache, &opts, |_, _| {}).unwrap();
        assert_eq!(report.same_pixels.len(), 1);
        // a.png and a_same.bmp collapse into one canonical representative (a.png) before kNN,
        // leaving exactly 1 candidate pair: (a.png, a_edit.png).
        assert_eq!(report.candidates.len(), 1);
        assert_eq!(
            report.candidates[0].rep_a.as_ref(),
            Path::new(r"F:\lib\a.png")
        );
        assert_eq!(
            report.candidates[0].rep_b.as_ref(),
            Path::new(r"F:\lib\a_edit.png")
        );
        assert!(
            report
                .candidates
                .iter()
                .all(|c| c.sources.from_phash && !c.sources.from_sscd)
        );
    }

    #[test]
    fn stage4_verifies_candidates_into_green_groups_and_separate_yellow_alerts() {
        // 128x96 textured source, a near-lossless +-1 noise re-encode (Green / Reencoded),
        // and a local bright patch edit (Yellow / Edited).
        let (w, h) = (128u32, 96u32);
        let mut base = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (128.0 + (x as f32 * 0.17).sin() * 70.0 + (y as f32 * 0.11).cos() * 40.0)
                    .clamp(0.0, 255.0) as u8;
                let g = (110.0 + ((x * 5 + y * 3) % 100) as f32).clamp(0.0, 255.0) as u8;
                let b = (90.0 + (x as f32 * 0.09 + y as f32 * 0.13).cos() * 60.0).clamp(0.0, 255.0)
                    as u8;
                base.extend_from_slice(&[r, g, b, 255]);
            }
        }
        let mut reenc = base.clone();
        for (i, ch) in reenc.iter_mut().enumerate() {
            if i % 4 != 3 {
                *ch = if (i / 4).is_multiple_of(2) {
                    ch.saturating_add(1)
                } else {
                    ch.saturating_sub(1)
                };
            }
        }
        let mut patch = base.clone();
        // Local 10x10 bright red patch: trips Oklab worst-cell error/bias (> 0.0206 / 0.0028)
        // while keeping global 256-bit pHash within <= 48 bits so Stage 3 proposes it even
        // without the SSCD model.
        for y in 80..90usize {
            for x in 110..120usize {
                let off = (y * w as usize + x) * 4;
                patch[off] = 245;
                patch[off + 1] = 20;
                patch[off + 2] = 20;
            }
        }
        let encode_png = |rgba: &[u8]| {
            let mut out = Vec::new();
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(rgba).unwrap();
            out
        };

        let mut fs = MemFs::default();
        fs.put(
            Path::new(r"F:\lib\orig.png"),
            &encode_png(&base),
            10,
            key(1),
        );
        fs.put(
            Path::new(r"F:\lib\reenc.png"),
            &encode_png(&reenc),
            11,
            key(2),
        );
        fs.put(
            Path::new(r"F:\lib\edited.png"),
            &encode_png(&patch),
            12,
            key(3),
        );

        let mut cache = Cache::in_memory().unwrap();
        let roots = [PathBuf::from(r"F:\lib")];
        let progress = Progress::default();
        let cancel = AtomicBool::new(false);
        let opts = EngineOptions {
            roots: &roots,
            exclude: &[],
            read: ReadOptions {
                threads: 2,
                ..ReadOptions::default()
            },
            decode: true,
            decode_threads: 2,
            stage3: Some(Stage3Options::default()),
            stage4: Some(Stage4Options::default()),
            batch: 2,
            cancel: &cancel,
            progress: &progress,
        };
        let report = run(&fs, &mut cache, &opts, |_, _| {}).unwrap();
        assert_eq!(report.green_groups.len(), 1);
        assert_eq!(report.green_groups[0].members.len(), 2);
        assert!(
            report.green_groups[0].members.iter().all(|m| {
                m.copies
                    .iter()
                    .all(|c| c.paths[0] != Path::new(r"F:\lib\edited.png"))
            }),
            "edited image must never enter a green group"
        );
        assert!(!report.yellow_alerts.is_empty());
        assert!(
            report
                .yellow_alerts
                .iter()
                .any(|a| a.rep_a.as_ref() == Path::new(r"F:\lib\edited.png")
                    || a.rep_b.as_ref() == Path::new(r"F:\lib\edited.png"))
        );
    }

    /// A library of `n` files, `dupes` of which repeat the contents of earlier ones.
    fn big_library(n: usize, dupes: usize) -> MemFs {
        let mut fs = MemFs::default();
        for i in 0..n {
            let tag = u8::try_from(if i < dupes { i % 3 } else { i % 251 }).unwrap();
            let mut data = png(tag);
            if i >= dupes {
                data.extend_from_slice(&i.to_le_bytes());
            }
            let path = PathBuf::from(format!(r"F:\lib\d{}\f{i}.png", i % 5));
            fs.put(&path, &data, 1000 + i as i64, key(i as u128 + 1));
        }
        fs
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// A scan cancelled at any point, then run again, reads every file exactly once in total
        /// and ends with the same groups as an uninterrupted scan.
        #[test]
        fn interrupted_scans_resume_from_the_cache(stop_after in 0usize..40, n in 1usize..40) {
            let fs = big_library(n, n / 3);
            let mut clean = Cache::in_memory().unwrap();
            let expected = run_on(&fs, &mut clean, &AtomicBool::new(false)).report.grouping;

            let mut cache = Cache::in_memory().unwrap();
            let roots = [PathBuf::from(r"F:\lib")];
            let progress = Progress::default();
            let cancel = AtomicBool::new(false);
            let opts = EngineOptions {
                roots: &roots,
                exclude: &[],
                read: ReadOptions { threads: 1, ..ReadOptions::default() },
                decode: false,
                decode_threads: 0,
                stage3: None,
                stage4: None,
                batch: 3,
                cancel: &cancel,
                progress: &progress,
            };
            let mut seen = 0usize;
            let before = fs.open_count();
            let first = run(&fs, &mut cache, &opts, |_, _| {
                seen += 1;
                if seen > stop_after {
                    cancel.store(true, Ordering::Relaxed);
                }
            }).unwrap();
            let opened_first = fs.open_count() - before;
            let saved = cache.file_count().unwrap();
            prop_assert!(saved as usize <= n);
            if first.cancelled {
                prop_assert!(first.grouping.groups.is_empty());
            }
            let resumed = run_on(&fs, &mut cache, &AtomicBool::new(false));
            // Files whose record was committed are never read again.
            prop_assert_eq!(resumed.opens, n - saved as usize);
            prop_assert!(opened_first + resumed.opens >= n);
            prop_assert_eq!(resumed.report.grouping, expected);
        }
    }

    #[test]
    fn validate_scan_job_enforces_root_isolation_and_drive_root_guard() {
        let dir = crate::testdir::TestDir::new("scanjob");
        let make_cfg =
            |roots: Vec<PathBuf>, cache: PathBuf, session: Option<PathBuf>| ScanJobConfig {
                roots,
                exclude: Vec::new(),
                cache_path: cache,
                session_path: session,
                report_outputs: Vec::new(),
                read: ReadOptions::default(),
                decode: true,
                decode_threads: 0,
                run_stage3: false,
                run_stage4: false,
                model_path: None,
                embed_ep: EpPreference::Auto,
                embed_min_side: EMBED_MIN_SIDE,
                knn: KnnOptions::default(),
                verify: VerifyOptions::default(),
                all_alerts: false,
                allow_drive_root: false,
            };

        // 1. Empty roots rejected.
        let c_empty = make_cfg(Vec::new(), dir.join("cache.sqlite"), None);
        assert!(matches!(
            validate_scan_job(&c_empty),
            Err(ScanJobError::EmptyRoots)
        ));

        // 2. Cache inside scanned folder rejected.
        let c_inside = make_cfg(vec![dir.clone()], dir.join("cache.sqlite"), None);
        assert!(matches!(
            validate_scan_job(&c_inside),
            Err(ScanJobError::OutputInsideRoot { what: "cache", .. })
        ));

        // 3. Session colliding with cache rejected.
        let ext_cache = std::env::temp_dir().join(format!(
            "mediadiff-scanjob-cache-{}.sqlite",
            std::process::id()
        ));
        let c_dup = make_cfg(
            vec![dir.clone()],
            ext_cache.clone(),
            Some(ext_cache.clone()),
        );
        assert!(matches!(
            validate_scan_job(&c_dup),
            Err(ScanJobError::DuplicateOutput(_))
        ));

        // 4. Whole drive root rejected unless allow_drive_root is true.
        #[cfg(windows)]
        {
            let drive = dir.components().take(2).collect::<PathBuf>();
            let c_drive = make_cfg(vec![drive], ext_cache.clone(), None);
            assert!(matches!(
                validate_scan_job(&c_drive),
                Err(ScanJobError::DriveRootNotAllowed(_))
            ));
        }

        // 5. Valid configuration succeeds.
        let ext_sess = std::env::temp_dir().join(format!(
            "mediadiff-scanjob-sess-{}.sqlite",
            std::process::id()
        ));
        let c_ok = make_cfg(vec![dir.clone()], ext_cache, Some(ext_sess));
        let v = validate_scan_job(&c_ok).unwrap();
        assert_eq!(v.roots.len(), 1);
    }
}
