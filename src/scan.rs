//! Recursive enumeration of the folders the user picked.
//!
//! The filesystem is behind [`FsView`] (the pattern from compact-runner `discovery.rs`), so the
//! rules are tested on an in-memory tree ([`MemFs`]) without touching a disk. Rules (from
//! mediaopti `engine/scan.rs` and the v2 plan, step 1):
//! - links (name-surrogate reparse points: junctions, symlinks, mount points) are **never**
//!   followed or listed: a linked folder would show the same files twice and make a file a
//!   "duplicate of itself". Other reparse points (files compressed by `compact /EXE`,
//!   deduplicated files, downloaded cloud files) are plain files and folders;
//! - folders that are hidden **and** system (`$RECYCLE.BIN`, `System Volume Information`) and
//!   names starting with `.` are skipped;
//! - files the cloud has not downloaded (offline / recall on data access) are skipped: reading
//!   them would download the whole library;
//! - excluded folders (and everything under them) are skipped;
//! - size, date and (on Windows) the volume serial and file id come from the directory listing
//!   itself, with no extra I/O per file: two paths with the same [`FileKey`] are hard links of
//!   one physical file, known before anything is read;
//! - the order is deterministic (children sorted by name), and a path reached twice (a root
//!   inside another root) is listed once.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use crate::paths::{is_within, path_key};

/// `FILE_ATTRIBUTE_HIDDEN`.
pub const ATTR_HIDDEN: u32 = 0x2;
/// `FILE_ATTRIBUTE_SYSTEM`.
pub const ATTR_SYSTEM: u32 = 0x4;
/// `FILE_ATTRIBUTE_OFFLINE`.
pub const ATTR_OFFLINE: u32 = 0x1000;
/// `FILE_ATTRIBUTE_RECALL_ON_OPEN`.
pub const ATTR_RECALL_ON_OPEN: u32 = 0x4_0000;
/// `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS`.
pub const ATTR_RECALL_ON_DATA_ACCESS: u32 = 0x40_0000;

/// The identity of a physical file: the serial number of its volume and its file id (128 bits,
/// so ReFS ids fit). Two paths with the same key are hard links of one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FileKey {
    pub volume: u64,
    pub id: u128,
}

/// 100-nanosecond ticks between 1601-01-01 (the `FILETIME` epoch) and 1970-01-01.
const FILETIME_UNIX_EPOCH: i64 = 116_444_736_000_000_000;

/// A time as Windows stores it (`FILETIME`: 100 ns ticks since 1601), exact on Windows. 0 when
/// unknown or out of range.
#[must_use]
pub fn filetime(t: Option<SystemTime>) -> i64 {
    let ticks = |d: Duration| i64::try_from(d.as_nanos() / 100).ok();
    let Some(t) = t else { return 0 };
    let v = match t.duration_since(SystemTime::UNIX_EPOCH) {
        Ok(after) => ticks(after).and_then(|x| FILETIME_UNIX_EPOCH.checked_add(x)),
        Err(before) => ticks(before.duration()).and_then(|x| FILETIME_UNIX_EPOCH.checked_sub(x)),
    };
    v.unwrap_or(0)
}

/// What a directory entry is, without following it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    File,
    Dir,
    /// A reparse point of any kind (symlink, junction, mount point): never followed.
    Link,
}

/// One entry of a directory listing.
#[derive(Debug, Clone)]
pub struct EntryInfo {
    pub path: PathBuf,
    pub kind: EntryKind,
    pub size: u64,
    /// Last write time, `FILETIME` ticks ([`filetime`]); 0 when unknown.
    pub mtime: i64,
    /// Windows file attributes (`FILE_ATTRIBUTE_*`); 0 elsewhere.
    pub attributes: u32,
    /// Volume serial and file id, when the listing gives them (NTFS and ReFS on Windows).
    pub file_key: Option<FileKey>,
}

/// The filesystem as the scan sees it.
pub trait FsView {
    /// The entries of `dir`, in any order.
    ///
    /// # Errors
    /// When the folder cannot be listed.
    fn read_dir(&self, dir: &Path) -> io::Result<Vec<EntryInfo>>;
}

/// The real filesystem. On Windows the listing (`GetFileInformationByHandleEx` with
/// `FileIdExtdDirectoryInfo`) already carries size, date, attributes and file id, so no file is
/// opened; volumes that do not give file ids (FAT, some shares) fall back to `std::fs::read_dir`.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealFs;

impl FsView for RealFs {
    fn read_dir(&self, dir: &Path) -> io::Result<Vec<EntryInfo>> {
        #[cfg(windows)]
        if let Some(entries) = crate::win::list_dir(dir)? {
            return Ok(entries);
        }
        std_read_dir(dir)
    }
}

/// The portable listing: no file ids.
fn std_read_dir(dir: &Path) -> io::Result<Vec<EntryInfo>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        let attributes = attributes_of(&meta);
        // `is_symlink` is true for name-surrogate reparse points only (symlinks, junctions,
        // mount points), the same rule as `win::list_dir`: compressed (WOF), deduplicated and
        // cloud files are reparse points too, and they are plain files.
        let kind = if meta.file_type().is_symlink() {
            EntryKind::Link
        } else if meta.is_dir() {
            EntryKind::Dir
        } else {
            EntryKind::File
        };
        out.push(EntryInfo {
            path: entry.path(),
            kind,
            size: meta.len(),
            mtime: filetime(meta.modified().ok()),
            attributes,
            file_key: None,
        });
    }
    Ok(out)
}

/// `FILE_ATTRIBUTE_REPARSE_POINT`.
pub const ATTR_REPARSE: u32 = 0x400;

/// The bit of a reparse tag that marks a name surrogate: the entry stands for another file or
/// folder (symlink `0xA000000C`, junction and mount point `0xA0000003`). Only those are links;
/// other reparse points (WOF compression `0x80000017`, dedup, cloud files) are the file itself.
pub const TAG_NAME_SURROGATE: u32 = 0x2000_0000;

/// Whether an entry with these attributes and reparse tag is a link that must not be followed.
#[must_use]
pub const fn is_link(attributes: u32, reparse_tag: u32) -> bool {
    attributes & ATTR_REPARSE != 0 && reparse_tag & TAG_NAME_SURROGATE != 0
}

#[cfg(windows)]
fn attributes_of(meta: &std::fs::Metadata) -> u32 {
    use std::os::windows::fs::MetadataExt;
    meta.file_attributes()
}

#[cfg(not(windows))]
fn attributes_of(_meta: &std::fs::Metadata) -> u32 {
    0
}

/// Why a folder or file was left out (only folders and errors are recorded one by one; skipped
/// files are counted).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    /// Junction, symlink or mount point: never followed.
    ReparsePoint,
    /// Hidden and system (`$RECYCLE.BIN`, `System Volume Information`).
    SystemFolder,
    /// Name starts with `.`.
    DotName,
    /// Inside an excluded folder.
    Excluded,
    /// The folder could not be listed.
    Unreadable(String),
}

/// A folder (or a root) left out of the scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skipped {
    pub path: PathBuf,
    pub reason: SkipReason,
}

/// A file found by the scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoundFile {
    pub path: PathBuf,
    pub size: u64,
    /// `FILETIME` ticks; 0 when unknown.
    pub mtime: i64,
    pub file_key: Option<FileKey>,
}

/// Counts of files left out without a record each.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SkipCounts {
    pub empty: u64,
    pub links: u64,
    pub dot_names: u64,
    pub cloud_placeholders: u64,
}

/// What [`scan`] found.
#[derive(Debug, Default)]
pub struct ScanOutcome {
    pub files: Vec<FoundFile>,
    pub skipped: Vec<Skipped>,
    pub counts: SkipCounts,
    pub folders: u64,
    pub cancelled: bool,
}

/// Live counters of a scan, for a progress display.
#[derive(Debug, Default)]
pub struct ScanProgress {
    pub folders: AtomicU64,
    pub files: AtomicU64,
}

/// Options of a scan.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScanOptions<'a> {
    pub exclude: &'a [PathBuf],
    pub cancel: Option<&'a AtomicBool>,
    pub progress: Option<&'a ScanProgress>,
}

/// Lists every file under `roots`, following the rules in the module docs. The roots themselves
/// are walked as given (the user picked them), even if one is a link.
pub fn scan(fs: &impl FsView, roots: &[PathBuf], opts: ScanOptions<'_>) -> ScanOutcome {
    let mut out = ScanOutcome::default();
    let mut seen_dirs: HashSet<String> = HashSet::new();
    let mut seen_files: HashSet<String> = HashSet::new();
    let excluded = |p: &Path| opts.exclude.iter().any(|e| is_within(p, e));

    for root in roots {
        if excluded(root) {
            out.skipped.push(Skipped {
                path: root.clone(),
                reason: SkipReason::Excluded,
            });
            continue;
        }
        // Depth-first, children in reverse-sorted order on the stack so they pop sorted.
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            if opts.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                out.cancelled = true;
                return out;
            }
            if !seen_dirs.insert(path_key(&dir)) {
                continue;
            }
            let mut entries = match fs.read_dir(&dir) {
                Ok(entries) => entries,
                Err(err) => {
                    out.skipped.push(Skipped {
                        path: dir,
                        reason: SkipReason::Unreadable(err.to_string()),
                    });
                    continue;
                }
            };
            out.folders += 1;
            if let Some(p) = opts.progress {
                p.folders.fetch_add(1, Ordering::Relaxed);
            }
            entries.sort_by_cached_key(|e| path_key(&e.path));
            let mut subdirs = Vec::new();
            for e in entries {
                let dot = e
                    .path
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with('.'));
                match e.kind {
                    EntryKind::Link => {
                        if e.attributes & ATTR_DIRECTORY != 0 {
                            out.skipped.push(Skipped {
                                path: e.path,
                                reason: SkipReason::ReparsePoint,
                            });
                        } else {
                            out.counts.links += 1;
                        }
                    }
                    EntryKind::Dir => {
                        let reason = if dot {
                            Some(SkipReason::DotName)
                        } else if e.attributes & (ATTR_HIDDEN | ATTR_SYSTEM)
                            == ATTR_HIDDEN | ATTR_SYSTEM
                        {
                            Some(SkipReason::SystemFolder)
                        } else if excluded(&e.path) {
                            Some(SkipReason::Excluded)
                        } else {
                            None
                        };
                        match reason {
                            Some(reason) => out.skipped.push(Skipped {
                                path: e.path,
                                reason,
                            }),
                            None => subdirs.push(e.path),
                        }
                    }
                    EntryKind::File => {
                        if dot {
                            out.counts.dot_names += 1;
                        } else if e.attributes
                            & (ATTR_OFFLINE | ATTR_RECALL_ON_OPEN | ATTR_RECALL_ON_DATA_ACCESS)
                            != 0
                        {
                            out.counts.cloud_placeholders += 1;
                        } else if e.size == 0 {
                            out.counts.empty += 1;
                        } else if seen_files.insert(path_key(&e.path)) {
                            if let Some(p) = opts.progress {
                                p.files.fetch_add(1, Ordering::Relaxed);
                            }
                            out.files.push(FoundFile {
                                path: e.path,
                                size: e.size,
                                mtime: e.mtime,
                                file_key: e.file_key,
                            });
                        }
                    }
                }
            }
            stack.extend(subdirs.into_iter().rev());
        }
    }
    out
}

/// `FILE_ATTRIBUTE_DIRECTORY`.
pub const ATTR_DIRECTORY: u32 = 0x10;

/// In-memory filesystem for tests (and, later, fuzzing). Files can carry contents (for the
/// reader), a file key (hard links share one) and a time; every open is counted.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct MemFs {
    entries: std::collections::BTreeMap<String, EntryInfo>,
    errors: std::collections::HashMap<String, String>,
    contents: std::collections::HashMap<String, Vec<u8>>,
    open_errors: std::collections::HashMap<String, String>,
    pub opens: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl MemFs {
    fn insert(&mut self, path: &Path, kind: EntryKind, size: u64, attributes: u32) {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && !self.entries.contains_key(&path_key(parent))
        {
            self.add_dir(parent);
        }
        self.entries.insert(
            path_key(path),
            EntryInfo {
                path: path.to_path_buf(),
                kind,
                size,
                mtime: 0,
                attributes,
                file_key: None,
            },
        );
    }

    pub fn add_dir(&mut self, path: &Path) {
        self.insert(path, EntryKind::Dir, 0, ATTR_DIRECTORY);
    }

    pub fn add_dir_with(&mut self, path: &Path, attributes: u32) {
        self.insert(path, EntryKind::Dir, 0, ATTR_DIRECTORY | attributes);
    }

    pub fn add_file(&mut self, path: &Path, size: u64) {
        self.insert(path, EntryKind::File, size, 0);
    }

    pub fn add_file_with(&mut self, path: &Path, size: u64, attributes: u32) {
        self.insert(path, EntryKind::File, size, attributes);
    }

    pub fn add_link_dir(&mut self, path: &Path) {
        self.insert(path, EntryKind::Link, 0, ATTR_DIRECTORY | ATTR_REPARSE);
    }

    pub fn add_link_file(&mut self, path: &Path) {
        self.insert(path, EntryKind::Link, 10, ATTR_REPARSE);
    }

    /// A folder that is a reparse point but not a link (a cloud or deduplicated folder).
    pub fn add_reparse_dir(&mut self, path: &Path) {
        self.insert(path, EntryKind::Dir, 0, ATTR_DIRECTORY | ATTR_REPARSE);
    }

    pub fn set_error(&mut self, dir: &Path, err: &str) {
        self.errors.insert(path_key(dir), err.to_owned());
    }

    /// A file with contents, a time and optionally a file key (hard links share one; with a
    /// key, the contents are shared by every path that has it).
    pub fn put(&mut self, path: &Path, data: &[u8], mtime: i64, key: Option<FileKey>) {
        self.insert(path, EntryKind::File, data.len() as u64, 0);
        if let Some(e) = self.entries.get_mut(&path_key(path)) {
            e.mtime = mtime;
            e.file_key = key;
        }
        self.contents.insert(path_key(path), data.to_vec());
        if let Some(key) = key {
            let peers: Vec<String> = self
                .entries
                .iter()
                .filter(|(_, e)| e.file_key == Some(key))
                .map(|(k, _)| k.clone())
                .collect();
            for k in peers {
                self.contents.insert(k.clone(), data.to_vec());
                if let Some(e) = self.entries.get_mut(&k) {
                    e.size = data.len() as u64;
                    e.mtime = mtime;
                }
            }
        }
    }

    /// Changes what the listing says about a file (not its contents).
    pub fn set_listing(&mut self, path: &Path, size: u64, mtime: i64) {
        if let Some(e) = self.entries.get_mut(&path_key(path)) {
            e.size = size;
            e.mtime = mtime;
        }
    }

    /// Removes a file (as if it was deleted or moved away).
    pub fn forget(&mut self, path: &Path) {
        self.entries.remove(&path_key(path));
        self.contents.remove(&path_key(path));
    }

    /// Opening `path` fails with `err`.
    pub fn set_open_error(&mut self, path: &Path, err: &str) {
        self.open_errors.insert(path_key(path), err.to_owned());
    }

    pub fn open_count(&self) -> usize {
        self.opens.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
impl crate::read::Opener for MemFs {
    type File = io::Cursor<Vec<u8>>;

    fn open(&self, path: &Path) -> io::Result<(Self::File, crate::read::FileMeta)> {
        self.opens
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let key = path_key(path);
        if let Some(err) = self.open_errors.get(&key) {
            return Err(io::Error::other(err.clone()));
        }
        let (Some(e), Some(data)) = (self.entries.get(&key), self.contents.get(&key)) else {
            return Err(io::Error::new(io::ErrorKind::NotFound, "not found"));
        };
        let meta = crate::read::FileMeta {
            size: data.len() as u64,
            mtime: e.mtime,
            file_key: e.file_key,
        };
        Ok((io::Cursor::new(data.clone()), meta))
    }
}

#[cfg(test)]
impl FsView for MemFs {
    fn read_dir(&self, dir: &Path) -> io::Result<Vec<EntryInfo>> {
        let key = path_key(dir);
        if let Some(err) = self.errors.get(&key) {
            return Err(io::Error::other(err.clone()));
        }
        match self.entries.get(&key) {
            Some(e) if e.kind == EntryKind::Dir || e.kind == EntryKind::Link => {}
            Some(_) => return Err(io::Error::other("not a directory")),
            None => return Err(io::Error::new(io::ErrorKind::NotFound, "not found")),
        }
        Ok(self
            .entries
            .values()
            .filter(|e| e.path.parent().is_some_and(|p| path_key(p) == key))
            .cloned()
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> PathBuf {
        PathBuf::from(s)
    }

    fn names(out: &ScanOutcome) -> Vec<String> {
        out.files
            .iter()
            .map(|f| f.path.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn filetime_matches_the_windows_epoch() {
        assert_eq!(filetime(None), 0);
        assert_eq!(filetime(Some(SystemTime::UNIX_EPOCH)), FILETIME_UNIX_EPOCH);
        let t = SystemTime::UNIX_EPOCH + Duration::from_nanos(1_234_567_800);
        assert_eq!(filetime(Some(t)), FILETIME_UNIX_EPOCH + 12_345_678);
        let before = SystemTime::UNIX_EPOCH - Duration::from_secs(1);
        assert_eq!(filetime(Some(before)), FILETIME_UNIX_EPOCH - 10_000_000);
    }

    #[test]
    fn progress_counts_folders_and_files() {
        let mut fs = MemFs::default();
        fs.add_file(&p(r"F:\lib\a.jpg"), 5);
        fs.add_file(&p(r"F:\lib\s\b.jpg"), 5);
        let progress = ScanProgress::default();
        let out = scan(
            &fs,
            &[p(r"F:\lib")],
            ScanOptions {
                progress: Some(&progress),
                ..ScanOptions::default()
            },
        );
        assert_eq!(progress.folders.load(Ordering::Relaxed), out.folders);
        assert_eq!(progress.files.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn walks_recursively_in_sorted_order() {
        let mut fs = MemFs::default();
        fs.add_file(&p(r"F:\lib\b.jpg"), 5);
        fs.add_file(&p(r"F:\lib\A\z.png"), 5);
        fs.add_file(&p(r"F:\lib\a.jpg"), 5);
        fs.add_file(&p(r"F:\lib\A\B\c.gif"), 5);
        let out = scan(&fs, &[p(r"F:\lib")], ScanOptions::default());
        assert_eq!(
            names(&out),
            [
                r"F:\lib\a.jpg",
                r"F:\lib\b.jpg",
                r"F:\lib\A\z.png",
                r"F:\lib\A\B\c.gif"
            ]
        );
        assert_eq!(out.folders, 3);
        assert!(out.skipped.is_empty());
    }

    #[test]
    fn never_follows_reparse_points() {
        let mut fs = MemFs::default();
        fs.add_file(&p(r"F:\lib\a.jpg"), 5);
        fs.add_link_dir(&p(r"F:\lib\junction"));
        fs.add_file(&p(r"F:\lib\junction\a.jpg"), 5);
        fs.add_link_file(&p(r"F:\lib\link.jpg"));
        let out = scan(&fs, &[p(r"F:\lib")], ScanOptions::default());
        assert_eq!(names(&out), [r"F:\lib\a.jpg"]);
        assert_eq!(
            out.skipped,
            [Skipped {
                path: p(r"F:\lib\junction"),
                reason: SkipReason::ReparsePoint
            }]
        );
        assert_eq!(out.counts.links, 1);
    }

    #[test]
    fn reparse_points_that_are_not_links_are_walked() {
        let mut fs = MemFs::default();
        fs.add_reparse_dir(&p(r"F:\lib\cloud"));
        fs.add_file(&p(r"F:\lib\cloud\a.jpg"), 5);
        let out = scan(&fs, &[p(r"F:\lib")], ScanOptions::default());
        assert_eq!(names(&out), [r"F:\lib\cloud\a.jpg"]);
        assert!(is_link(ATTR_REPARSE, 0xA000_0003));
        assert!(!is_link(ATTR_REPARSE, 0x8000_0017));
        assert!(!is_link(0, 0xA000_0003));
    }

    #[test]
    fn skips_system_dot_excluded_cloud_and_empty() {
        let mut fs = MemFs::default();
        fs.add_dir_with(&p(r"F:\lib\$RECYCLE.BIN"), ATTR_HIDDEN | ATTR_SYSTEM);
        fs.add_file(&p(r"F:\lib\$RECYCLE.BIN\x.jpg"), 5);
        // Hidden only (not system) is the user's own folder: walked.
        fs.add_dir_with(&p(r"F:\lib\hidden"), ATTR_HIDDEN);
        fs.add_file(&p(r"F:\lib\hidden\h.jpg"), 5);
        fs.add_file(&p(r"F:\lib\.thumbs\t.jpg"), 5);
        fs.add_file(&p(r"F:\lib\.x.jpg"), 5);
        fs.add_file(&p(r"F:\lib\skip\s.jpg"), 5);
        fs.add_file_with(&p(r"F:\lib\cloud.jpg"), 5, ATTR_RECALL_ON_DATA_ACCESS);
        fs.add_file(&p(r"F:\lib\empty.jpg"), 0);
        let exclude = [p(r"f:/LIB/skip/")];
        let out = scan(
            &fs,
            &[p(r"F:\lib")],
            ScanOptions {
                exclude: &exclude,
                ..ScanOptions::default()
            },
        );
        assert_eq!(names(&out), [r"F:\lib\hidden\h.jpg"]);
        let reasons: Vec<_> = out.skipped.iter().map(|s| s.reason.clone()).collect();
        assert_eq!(
            reasons,
            [
                SkipReason::SystemFolder,
                SkipReason::DotName,
                SkipReason::Excluded
            ]
        );
        assert_eq!(
            out.counts,
            SkipCounts {
                empty: 1,
                links: 0,
                dot_names: 1,
                cloud_placeholders: 1
            }
        );
    }

    #[test]
    fn nested_roots_list_each_file_once() {
        let mut fs = MemFs::default();
        fs.add_file(&p(r"F:\lib\a.jpg"), 5);
        fs.add_file(&p(r"F:\lib\sub\b.jpg"), 5);
        let out = scan(
            &fs,
            &[p(r"F:\lib\sub"), p(r"F:\LIB")],
            ScanOptions::default(),
        );
        assert_eq!(names(&out), [r"F:\lib\sub\b.jpg", r"F:\lib\a.jpg"]);
    }

    #[test]
    fn unreadable_folder_is_recorded_and_the_rest_continues() {
        let mut fs = MemFs::default();
        fs.add_file(&p(r"F:\lib\locked\a.jpg"), 5);
        fs.add_file(&p(r"F:\lib\ok\b.jpg"), 5);
        fs.set_error(&p(r"F:\lib\locked"), "access denied");
        let out = scan(&fs, &[p(r"F:\lib")], ScanOptions::default());
        assert_eq!(names(&out), [r"F:\lib\ok\b.jpg"]);
        assert_eq!(
            out.skipped[0].reason,
            SkipReason::Unreadable("access denied".into())
        );
    }

    #[test]
    fn excluded_root_and_cancel() {
        let mut fs = MemFs::default();
        fs.add_file(&p(r"F:\lib\a.jpg"), 5);
        let exclude = [p(r"F:\")];
        let out = scan(
            &fs,
            &[p(r"F:\lib")],
            ScanOptions {
                exclude: &exclude,
                ..ScanOptions::default()
            },
        );
        assert!(out.files.is_empty());
        assert_eq!(out.skipped[0].reason, SkipReason::Excluded);

        let cancel = AtomicBool::new(true);
        let out = scan(
            &fs,
            &[p(r"F:\lib")],
            ScanOptions {
                cancel: Some(&cancel),
                ..ScanOptions::default()
            },
        );
        assert!(out.cancelled && out.files.is_empty());
    }

    #[test]
    fn real_fs_lists_a_temp_tree() {
        let dir = std::env::temp_dir().join(format!("mediadiff-scan-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for (name, body) in [("a.jpg", &b"x"[..]), ("sub/b.png", b"yy"), ("e.gif", b"")] {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(dir.join(name))
                .unwrap();
            f.write_all(body).unwrap();
        }
        let out = scan(&RealFs, std::slice::from_ref(&dir), ScanOptions::default());
        let sizes: Vec<u64> = out.files.iter().map(|f| f.size).collect();
        assert_eq!(sizes, [1, 2]);
        assert_eq!(out.counts.empty, 1);
        assert!(out.files.iter().all(|f| f.mtime > FILETIME_UNIX_EPOCH));
        // NTFS gives file ids in the listing; different files never share one.
        #[cfg(windows)]
        {
            let keys: Vec<_> = out.files.iter().map(|f| f.file_key).collect();
            assert!(keys.iter().all(Option::is_some), "{keys:?}");
            assert_ne!(keys[0], keys[1]);
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "removes the test's own temp folder"
        )]
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
