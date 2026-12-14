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
use crate::exact::{self, Grouping, HashedFile};
use crate::format::Kind;
use crate::paths::{path_key, volume_prefix};
use crate::read::{self, Opener, ReadError, ReadFile, ReadOptions};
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
    /// Cache rows per commit.
    pub batch: usize,
    pub cancel: &'a AtomicBool,
    pub progress: &'a Progress,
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
    report.stats.lookup = t.elapsed();
    progress.cached.store(
        report.stats.from_cache + report.stats.moved,
        Ordering::Relaxed,
    );

    // 3. Reading: one path per physical file; its hard links take the same record.
    let mut readers: Vec<usize> = Vec::new();
    let mut links: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, f) in files.iter().enumerate() {
        if records[i].is_some() {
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
    let stop = AtomicBool::new(false);
    let reading_done = AtomicBool::new(false);
    // Set even if the sink panics, so the watcher ends and the scope can unwind.
    let reading_done_guard = SetOnDrop(&reading_done);
    let mut cache_error: Option<CacheError> = None;
    let batch = opts.batch.max(1);
    std::thread::scope(|s| {
        // The readers watch `stop`: the user's cancel, or a cache error below.
        s.spawn(|| {
            while !reading_done.load(Ordering::Relaxed) {
                if opts.cancel.load(Ordering::Relaxed) {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        });
        read::read_files(fs, &paths, &opts.read, &stop, |done| {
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
                    records[i] = Some(rec);
                    pending.push((keys[i].clone(), rec));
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
            if pending.len() >= batch && cache_error.is_none() {
                if let Err(e) = cache.put_batch(&pending) {
                    cache_error = Some(e);
                    stop.store(true, Ordering::Relaxed);
                }
                pending.clear();
            }
        });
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
    report.cancelled = opts.cancel.load(Ordering::Relaxed);
    if !report.cancelled {
        let seen: HashSet<String> = keys.into_iter().collect();
        let keep_under: Vec<PathBuf> = report.scan.skipped.iter().map(|s| s.path.clone()).collect();
        report.stats.pruned_files = cache.prune_files(opts.roots, &seen, &keep_under)?;
        report.stats.pruned_features = cache.prune_features()?;
    }
    cache.checkpoint()?;
    report.stats.saving = t.elapsed();

    // 5. Exact duplicates.
    let mut hashed = Vec::new();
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
        }
    }
    report.images = hashed.len() as u64;
    if !report.cancelled {
        report.grouping = exact::group(&hashed);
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
