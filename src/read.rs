//! Streaming whole-file reads (v2 plan, step 2; spike a): `threads` readers (8 by default) take
//! the files in listing order, read each one **once**, sniff its real format, and hash the images
//! with BLAKE3 from the same buffer. The bytes can be handed on (`keep_bytes`) so the decoder of
//! Stage 2 never reads the disk again.
//!
//! Memory in transit is bounded by a [`Budget`]: a reader waits until the bytes it needs fit
//! (a file larger than the whole budget waits until nothing else is in transit). The bytes carry
//! their [`Permit`], so the budget is given back only when the consumer drops them. Images larger
//! than the budget are hashed in chunks and not kept.
//!
//! Only the leading bytes of non-image files are read: the format comes from the signature, so
//! every file is opened once, but a video costs one small read, not its whole size.

use std::io::{self, Read};
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::format::{self, Kind};
use crate::scan::FileKey;

/// Bytes read first from every file: enough to sniff any format, and the whole file for most
/// images of the library (709k of 1.17M are under 16 KiB).
pub const HEAD_LEN: usize = 64 * 1024;

/// Chunk size when an image is larger than the budget and is hashed without being kept.
const CHUNK: usize = 4 * 1024 * 1024;

/// What an open file says about itself, from its handle (not from the listing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileMeta {
    pub size: u64,
    /// `FILETIME` ticks; 0 when unknown.
    pub mtime: i64,
    pub file_key: Option<FileKey>,
}

/// Opens files for reading. Implemented by [`crate::scan::RealFs`] and by the in-memory test
/// filesystem.
pub trait Opener: Sync {
    type File: Read;

    /// Opens `path` read-only, sharing it with every other reader and writer.
    ///
    /// # Errors
    /// When the file cannot be opened or its metadata read.
    fn open(&self, path: &Path) -> io::Result<(Self::File, FileMeta)>;
}

impl Opener for crate::scan::RealFs {
    type File = std::fs::File;

    fn open(&self, path: &Path) -> io::Result<(Self::File, FileMeta)> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            /// `FILE_FLAG_SEQUENTIAL_SCAN`: read-ahead for the whole-file read.
            const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
            opts.custom_flags(FILE_FLAG_SEQUENTIAL_SCAN);
        }
        let file = opts.open(path)?;
        let m = file.metadata()?;
        #[cfg(windows)]
        let file_key = crate::win::file_key(&file);
        #[cfg(not(windows))]
        let file_key = None;
        let meta = FileMeta {
            size: m.len(),
            mtime: crate::scan::filetime(m.modified().ok()),
            file_key,
        };
        Ok((file, meta))
    }
}

/// A bound on the bytes in transit between the readers and their consumer.
#[derive(Debug)]
pub struct Budget {
    limit: u64,
    used: Mutex<u64>,
    freed: Condvar,
}

impl Budget {
    #[must_use]
    pub fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            limit: limit.max(1),
            used: Mutex::new(0),
            freed: Condvar::new(),
        })
    }

    /// Bytes in transit now.
    #[must_use]
    pub fn used(&self) -> u64 {
        *self.used.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits until `n` bytes fit (or nothing else is in transit, for `n` over the limit) and
    /// takes them. `None` when `cancel` is set while waiting.
    #[must_use]
    pub fn acquire(self: &Arc<Self>, n: u64, cancel: &AtomicBool) -> Option<Permit> {
        let n = n.min(self.limit);
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        while *used > 0 && *used + n > self.limit {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            used = self
                .freed
                .wait_timeout(used, Duration::from_millis(50))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        *used += n;
        Some(Permit {
            budget: Arc::clone(self),
            n,
        })
    }
}

/// Bytes taken from a [`Budget`]; given back on drop.
#[derive(Debug)]
pub struct Permit {
    budget: Arc<Budget>,
    n: u64,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut used = self
            .budget
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *used = used.saturating_sub(self.n);
        drop(used);
        self.budget.freed.notify_all();
    }
}

/// The whole contents of a file, holding their share of the budget until dropped.
#[derive(Debug)]
pub struct Bytes {
    data: Vec<u8>,
    _permit: Permit,
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.data
    }
}

/// A file read by [`read_files`].
#[derive(Debug)]
pub struct ReadFile {
    /// Metadata of the open file at the time of the read.
    pub meta: FileMeta,
    /// Real format, from the signature.
    pub kind: Kind,
    /// BLAKE3 of the whole contents (images only).
    pub hash: Option<[u8; 32]>,
    /// The whole contents (images only, with `keep_bytes`, and only when they fit the budget).
    pub bytes: Option<Bytes>,
    /// Bytes read from the disk.
    pub bytes_read: u64,
}

/// Why a file could not be read.
#[derive(Debug)]
pub enum ReadError {
    Open(io::Error),
    Read(io::Error),
    /// The file changed size while it was read.
    Changed {
        expected: u64,
        got: u64,
    },
    /// The scan was cancelled before this file was done.
    Cancelled,
    /// A bug: a panic while reading this file (the scan goes on).
    Internal(String),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(e) => write!(f, "cannot open: {e}"),
            Self::Read(e) => write!(f, "cannot read: {e}"),
            Self::Changed { expected, got } => {
                write!(
                    f,
                    "changed while read ({expected} bytes expected, {got} read)"
                )
            }
            Self::Cancelled => f.write_str("cancelled"),
            Self::Internal(e) => write!(f, "internal error: {e}"),
        }
    }
}

/// One result of [`read_files`]: `job` is the index in the input.
#[derive(Debug)]
pub struct ReadDone {
    pub job: usize,
    pub result: Result<ReadFile, ReadError>,
}

/// Options of [`read_files`].
#[derive(Debug, Clone, Copy)]
pub struct ReadOptions {
    /// Files read at the same time (8 is best on the HDD library, spike a).
    pub threads: usize,
    /// Bytes in transit at most.
    pub budget: u64,
    /// Hand the bytes of images to the consumer (Stage 2 decoding) instead of dropping them.
    pub keep_bytes: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            threads: 8,
            budget: 1024 * 1024 * 1024,
            keep_bytes: false,
        }
    }
}

/// Reads `paths` with `opts.threads` readers that take them in order, and calls `sink` on the
/// calling thread for each result, in completion order. Stops taking new files when `cancel`
/// is set; the files in flight end as [`ReadError::Cancelled`] or complete.
///
/// With `keep_bytes`, the sink must not hold the bytes until the end: the readers wait for the
/// budget the held bytes take, so holding more than the budget stops them (set `cancel` to get
/// out).
pub fn read_files<O: Opener, P: AsRef<Path> + Sync>(
    opener: &O,
    paths: &[P],
    opts: &ReadOptions,
    cancel: &AtomicBool,
    mut sink: impl FnMut(ReadDone),
) {
    let budget = Budget::new(opts.budget);
    let next = AtomicUsize::new(0);
    let threads = opts.threads.clamp(1, 256);
    let (tx, rx) = crossbeam_channel::bounded::<ReadDone>(threads * 4);
    std::thread::scope(|s| {
        for _ in 0..threads {
            let tx = tx.clone();
            let (next, budget) = (&next, &budget);
            s.spawn(move || {
                while !cancel.load(Ordering::Relaxed) {
                    let job = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = paths.get(job) else { break };
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        read_one(opener, path.as_ref(), budget, opts, cancel)
                    }))
                    .unwrap_or_else(|p| Err(ReadError::Internal(panic_text(&*p))));
                    if tx.send(ReadDone { job, result }).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for done in rx {
            sink(done);
        }
    });
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".to_owned())
}

/// Reads up to `buf.len()` bytes; fewer only at the end of the file.
fn read_full(f: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match f.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

fn read_one<O: Opener>(
    opener: &O,
    path: &Path,
    budget: &Arc<Budget>,
    opts: &ReadOptions,
    cancel: &AtomicBool,
) -> Result<ReadFile, ReadError> {
    let (mut f, meta) = opener.open(path).map_err(ReadError::Open)?;
    let size = meta.size;
    let head_len = usize::try_from(size).map_or(HEAD_LEN, |s| s.min(HEAD_LEN));
    let mut head = vec![0u8; head_len];
    let got = read_full(&mut f, &mut head).map_err(ReadError::Read)?;
    let changed = |got: u64| ReadError::Changed {
        expected: size,
        got,
    };
    if got < head_len {
        return Err(changed(got as u64));
    }
    let kind = format::sniff(&head, path);
    if !kind.is_image() {
        return Ok(ReadFile {
            meta,
            kind,
            hash: None,
            bytes: None,
            bytes_read: got as u64,
        });
    }

    if size <= budget.limit {
        let permit = budget.acquire(size, cancel).ok_or(ReadError::Cancelled)?;
        let mut data = if head_len as u64 == size {
            head
        } else {
            // `size` is at most the budget here, so this allocation is bounded by it.
            let cap = usize::try_from(size).map_err(|_| changed(0))?;
            let mut data = Vec::with_capacity(cap);
            data.extend_from_slice(&head);
            drop(head);
            data
        };
        // One byte more than expected: a file that grew is caught, not silently cut.
        let rest = size - data.len() as u64 + 1;
        (&mut f)
            .take(rest)
            .read_to_end(&mut data)
            .map_err(ReadError::Read)?;
        if data.len() as u64 != size {
            return Err(changed(data.len() as u64));
        }
        let hash = *blake3::hash(&data).as_bytes();
        let bytes_read = data.len() as u64;
        let bytes = opts.keep_bytes.then(|| Bytes {
            data,
            _permit: permit,
        });
        return Ok(ReadFile {
            meta,
            kind,
            hash: Some(hash),
            bytes,
            bytes_read,
        });
    }

    // Larger than the whole budget: hash in chunks, keep nothing.
    let mut hasher = blake3::Hasher::new();
    hasher.update(&head);
    let mut total = head_len as u64;
    drop(head);
    let _permit = budget
        .acquire(CHUNK as u64, cancel)
        .ok_or(ReadError::Cancelled)?;
    let mut chunk = vec![0u8; CHUNK];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(ReadError::Cancelled);
        }
        let n = read_full(&mut f, &mut chunk).map_err(ReadError::Read)?;
        hasher.update(&chunk[..n]);
        total += n as u64;
        if n < CHUNK || total > size {
            break;
        }
    }
    if total != size {
        return Err(changed(total));
    }
    Ok(ReadFile {
        meta,
        kind,
        hash: Some(*hasher.finalize().as_bytes()),
        bytes: None,
        bytes_read: total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::MemFs;
    use std::path::PathBuf;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR";

    fn png(n: usize, fill: u8) -> Vec<u8> {
        let mut v = PNG.to_vec();
        v.resize(n, fill);
        v
    }

    fn read_all(
        fs: &MemFs,
        paths: &[PathBuf],
        opts: &ReadOptions,
    ) -> Vec<Result<ReadFile, ReadError>> {
        let mut out: Vec<Option<Result<ReadFile, ReadError>>> =
            (0..paths.len()).map(|_| None).collect();
        read_files(fs, paths, opts, &AtomicBool::new(false), |d| {
            out[d.job] = Some(d.result);
        });
        out.into_iter().map(Option::unwrap).collect()
    }

    #[test]
    fn hashes_images_and_only_sniffs_the_rest() {
        let mut fs = MemFs::default();
        let big = png(HEAD_LEN * 3 + 17, 7);
        fs.put(Path::new(r"F:\a.png"), &big, 1, None);
        fs.put(Path::new(r"F:\b.txt"), b"plain text, not an image", 1, None);
        fs.put(Path::new(r"F:\c.jpg"), &png(100, 1), 1, None);
        let paths = [r"F:\a.png", r"F:\b.txt", r"F:\c.jpg"].map(PathBuf::from);
        let out = read_all(&fs, &paths, &ReadOptions::default());
        let a = out[0].as_ref().unwrap();
        assert_eq!(a.kind, Kind::Png);
        assert_eq!(a.hash, Some(*blake3::hash(&big).as_bytes()));
        assert_eq!(a.bytes_read, big.len() as u64);
        assert!(a.bytes.is_none(), "not kept without keep_bytes");
        let b = out[1].as_ref().unwrap();
        assert_eq!((b.kind, b.hash), (Kind::Unknown, None));
        // The real format comes from the signature, not the extension.
        assert_eq!(out[2].as_ref().unwrap().kind, Kind::Png);
    }

    #[test]
    fn keeps_bytes_within_the_budget_and_streams_larger_images() {
        let mut fs = MemFs::default();
        let small = png(5000, 3);
        let large = png(CHUNK * 2 + 5, 9);
        fs.put(Path::new(r"F:\s.png"), &small, 1, None);
        fs.put(Path::new(r"F:\l.png"), &large, 1, None);
        let paths = [r"F:\s.png", r"F:\l.png"].map(PathBuf::from);
        // The kept small file holds its share until the end; the large one streams in chunks
        // that fit beside it.
        let opts = ReadOptions {
            threads: 2,
            budget: CHUNK as u64 + 100_000,
            keep_bytes: true,
        };
        let out = read_all(&fs, &paths, &opts);
        let s = out[0].as_ref().unwrap();
        assert_eq!(s.bytes.as_deref(), Some(&small[..]));
        let l = out[1].as_ref().unwrap();
        assert!(l.bytes.is_none());
        assert_eq!(l.hash, Some(*blake3::hash(&large).as_bytes()));
        assert_eq!(l.bytes_read, large.len() as u64);
    }

    #[test]
    fn budget_bounds_the_bytes_in_transit() {
        let mut fs = MemFs::default();
        let paths: Vec<PathBuf> = (0..40)
            .map(|i| PathBuf::from(format!(r"F:\{i}.png")))
            .collect();
        for (i, p) in paths.iter().enumerate() {
            fs.put(p, &png(30_000 + i, 1), 1, None);
        }
        let opts = ReadOptions {
            threads: 8,
            budget: 100_000,
            keep_bytes: true,
        };
        let cancel = AtomicBool::new(false);
        let mut kept = Vec::new();
        let mut peak = 0u64;
        read_files(&fs, &paths, &opts, &cancel, |d| {
            let bytes = d.result.unwrap().bytes.unwrap();
            peak = peak.max(bytes.budget_used());
            kept.push(bytes);
            // Hold at most two files: the readers must wait for the budget.
            if kept.len() > 2 {
                kept.remove(0);
            }
        });
        assert!(peak <= 100_000, "peak {peak}");
    }

    impl Bytes {
        fn budget_used(&self) -> u64 {
            self._permit.budget.used()
        }
    }

    #[test]
    fn errors_are_per_file_and_changes_are_caught() {
        let mut fs = MemFs::default();
        fs.put(Path::new(r"F:\ok.png"), &png(50, 0), 1, None);
        fs.put(Path::new(r"F:\locked.png"), &png(50, 0), 1, None);
        fs.set_open_error(Path::new(r"F:\locked.png"), "sharing violation");
        let paths = [r"F:\ok.png", r"F:\locked.png", r"F:\gone.png"].map(PathBuf::from);
        let out = read_all(&fs, &paths, &ReadOptions::default());
        assert!(out[0].is_ok());
        assert!(matches!(out[1], Err(ReadError::Open(_))));
        assert!(matches!(out[2], Err(ReadError::Open(_))));
    }

    /// A file whose handle reports one size and whose contents have another.
    struct Liar;

    impl Opener for Liar {
        type File = io::Cursor<Vec<u8>>;

        fn open(&self, path: &Path) -> io::Result<(Self::File, FileMeta)> {
            let grew = path.ends_with("grew.png");
            let meta = FileMeta {
                size: 40,
                mtime: 0,
                file_key: None,
            };
            Ok((io::Cursor::new(png(if grew { 41 } else { 30 }, 0)), meta))
        }
    }

    #[test]
    fn a_file_that_grew_or_shrank_is_changed() {
        let paths = ["grew.png", "shrank.png"].map(PathBuf::from);
        let mut errs = Vec::new();
        read_files(
            &Liar,
            &paths,
            &ReadOptions::default(),
            &AtomicBool::new(false),
            |d| errs.push(d.result.unwrap_err().to_string()),
        );
        errs.sort();
        assert_eq!(
            errs,
            [
                "changed while read (40 bytes expected, 30 read)",
                "changed while read (40 bytes expected, 41 read)"
            ]
        );
    }

    #[test]
    fn cancel_stops_taking_files() {
        let mut fs = MemFs::default();
        let paths: Vec<PathBuf> = (0..100)
            .map(|i| PathBuf::from(format!(r"F:\{i}.png")))
            .collect();
        for p in &paths {
            fs.put(p, &png(100, 1), 1, None);
        }
        let cancel = AtomicBool::new(false);
        let mut n = 0;
        read_files(
            &fs,
            &paths,
            &ReadOptions {
                threads: 1,
                ..ReadOptions::default()
            },
            &cancel,
            |_| {
                n += 1;
                cancel.store(true, Ordering::Relaxed);
            },
        );
        assert!(n < 10, "{n} files read after cancel");
    }

    #[test]
    fn a_waiting_reader_gives_up_on_cancel() {
        let budget = Budget::new(10);
        let cancel = AtomicBool::new(false);
        let held = budget.acquire(10, &cancel).unwrap();
        cancel.store(true, Ordering::Relaxed);
        assert!(budget.acquire(5, &cancel).is_none());
        drop(held);
        assert_eq!(budget.used(), 0);
        // Over the limit: taken alone when nothing else is in transit.
        let big = budget.acquire(1000, &AtomicBool::new(false)).unwrap();
        assert_eq!(budget.used(), 10);
        drop(big);
    }

    #[test]
    fn real_files_are_read_with_their_file_key() {
        use crate::scan::RealFs;
        let dir = std::env::temp_dir().join(format!("mediadiff-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("x.png");
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            f.write_all(&png(1000, 5)).unwrap();
        }
        let mut got = None;
        read_files(
            &RealFs,
            std::slice::from_ref(&path),
            &ReadOptions::default(),
            &AtomicBool::new(false),
            |d| got = Some(d.result.unwrap()),
        );
        let got = got.unwrap();
        assert_eq!(got.hash, Some(*blake3::hash(&png(1000, 5)).as_bytes()));
        #[cfg(windows)]
        assert!(got.meta.file_key.is_some());
        #[expect(
            clippy::disallowed_methods,
            reason = "removes the test's own temp folder"
        )]
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
