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
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::cache::{Cache, CacheError, FileRecord};
use crate::decode;
use crate::exact::{self, Grouping, HashedFile};
use crate::features::{
    self, ImageFeatures, STAGE2_MODEL, STAGE2_PIPELINE, SamePixelsGroup, SkipKind, Stage2Result,
};
use crate::format::Kind;
use crate::paths::{path_key, volume_prefix};
use crate::read::{self, Bytes, Opener, ReadError, ReadFile, ReadOptions};
use crate::scan::{self, FileKey, FoundFile, FsView, ScanOptions, ScanOutcome, ScanProgress};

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
    Done = 4,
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
}

impl Progress {
    #[must_use]
    pub fn phase(&self) -> Phase {
        match self.phase.load(Ordering::Relaxed) {
            0 => Phase::Listing,
            1 => Phase::Cache,
            2 => Phase::Reading,
            3 => Phase::Saving,
            _ => Phase::Done,
        }
    }

    fn set_phase(&self, p: Phase) {
        self.phase.store(p as u8, Ordering::Relaxed);
    }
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
    pub pruned_files: u64,
    pub pruned_features: u64,
    pub listing: Duration,
    pub lookup: Duration,
    pub reading: Duration,
    pub saving: Duration,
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
/// When the cache cannot be read or written; the batches committed before stay.
pub fn run<F: FsView + Opener>(
    fs: &F,
    cache: &mut Cache,
    opts: &EngineOptions<'_>,
    mut on_read: impl FnMut(&FoundFile, &mut ReadFile),
) -> Result<ScanReport, CacheError> {
    let progress = opts.progress;
    let mut report = ScanReport::default();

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

    // Stage 2 feature cache lookup for images already known from the `files` cache.
    let mut features_map: HashMap<[u8; 32], Stage2Result> = HashMap::new();
    let mut need_decode_hash: HashSet<[u8; 32]> = HashSet::new();
    if opts.decode {
        let mut cached_hashes: Vec<[u8; 32]> = Vec::new();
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
        for h in cached_hashes {
            if !features_map.contains_key(&h) {
                need_decode_hash.insert(h);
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

    // 3. Reading (and parallel Stage 2 decoding): one path per physical file; its hard links take
    //    the same record. Cached files missing Stage 2 features read one representative per hash.
    let mut readers: Vec<usize> = Vec::new();
    let mut links: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, f) in files.iter().enumerate() {
        if let Some(rec) = records[i] {
            if opts.decode
                && rec.kind.is_image()
                && let Some(h) = rec.hash
                && need_decode_hash.remove(&h)
            {
                readers.push(i);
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
    let mut pending_features: Vec<([u8; 32], Vec<u8>)> = Vec::new();
    let mut queued_hashes: HashSet<[u8; 32]> = features_map.keys().copied().collect();
    let batch = opts.batch.max(1);

    struct DecodeJob {
        hash: [u8; 32],
        kind: Kind,
        bytes: Bytes,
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

    std::thread::scope(|s| {
        // The readers and decoders watch `stop`: the user's cancel, or a cache error below.
        s.spawn(|| {
            while !reading_done.load(Ordering::Relaxed) {
                if opts.cancel.load(Ordering::Relaxed) {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        });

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
                let drx = drx.clone();
                let rtx = rtx.clone();
                let stop = &stop;
                s.spawn(move || {
                    for job in drx {
                        if stop.load(Ordering::Relaxed) {
                            drop(job.bytes);
                            break;
                        }
                        let res = match decode::decode_image(job.kind, &job.bytes) {
                            Ok(d) => Stage2Result::Ok(Box::new(d.features)),
                            Err(skip) => {
                                progress.skipped_images.fetch_add(1, Ordering::Relaxed);
                                Stage2Result::Skipped {
                                    kind: skip.kind,
                                    reason: skip.reason,
                                }
                            }
                        };
                        // Return the read memory budget permit before sending the result.
                        drop(job.bytes);
                        progress.decoded.fetch_add(1, Ordering::Relaxed);
                        if rtx.send((job.hash, res)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(drx);
            drop(rtx);
            (Some(dtx), Some(rrx))
        } else {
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
                        && queued_hashes.insert(hash)
                    {
                        if let Some(bytes) = rf.bytes.take() {
                            let _ = dtx.send(DecodeJob {
                                hash,
                                kind: rf.kind,
                                bytes,
                            });
                        } else {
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
        drop(reading_done_guard);
    });
    report.stats.reading = t.elapsed();
    if let Some(e) = cache_error {
        return Err(e);
    }

    // 4. Saving: last batch, and pruning after a complete scan only.
    progress.set_phase(Phase::Saving);
    let t = Instant::now();
    cache.put_batch(&pending)?;
    drop(pending);
    cache.put_features_batch(&pending_features, STAGE2_PIPELINE, STAGE2_MODEL)?;
    drop(pending_features);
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
    for (f, rec) in report.scan.files.iter().zip(&records) {
        let Some(rec) = rec else { continue };
        *report.kinds.entry(rec.kind).or_default() += 1;
        if let (true, Some(hash)) = (rec.kind.is_image(), rec.hash) {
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
        }
    }
    progress.set_phase(Phase::Done);
    Ok(report)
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
}
