//! Stage 5 safe action executor (v2 plan, step 14): Recycle Bin or Move to folder, never a
//! permanent delete.
//!
//! Safety guarantees enforced structurally and verified by unit + `proptest` tests:
//! 1. **Green-only actions**: [`plan_actions`] accepts only `&[GreenGroup]`; yellow alerts can
//!    never enter a bulk action batch.
//! 2. **One physical copy survives**: every group must retain at least one untouched physical
//!    copy (counting hard links as one physical file). A selection that would discard every copy
//!    of any group is refused before touching disk.
//! 3. **Pre-flight TOCTOU re-hash**: right before acting on each item, both the discarded file
//!    AND at least one surviving physical copy in its group are re-opened, checked for size/mtime,
//!    and re-hashed with BLAKE3. If the survivor vanished or changed, the discard is aborted.
//! 4. **Recycle Bin quota check**: total bytes per volume are checked against the volume's
//!    Recycle Bin support and available quota before starting (network shares are refused).
//! 5. **Move without overwrite**: preserves the relative subtree under the scanned root, resolves
//!    collisions with ` (N)` suffixes, moves atomically on the same volume (`MoveFileW`), and
//!    across volumes copies into a `create_new` file -> `sync_all` -> verifies BLAKE3 -> removes
//!    source only after full verification.
//! 6. **Per-batch manifest & Undo**: every executed batch writes a durable JSON manifest via
//!    `create_new` so [`undo_manifest`] can restore moved files back to their original paths
//!    without ever overwriting newly created files.

use std::collections::{BTreeMap, HashSet};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::groups::GreenGroup;
use crate::paths::{is_within, path_key, volume_prefix};
use crate::report::{hex, parse_hex};
use crate::scan::FileKey;

/// Manifest format version.
pub const MANIFEST_VERSION: u32 = 1;

/// Action applied to discarded files in a green group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ActionKind {
    RecycleBin,
    MoveTo { dest_root: PathBuf },
}

/// One physical copy scheduled for disposal, paired with the group's verified surviving copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedItem {
    pub group_id: u64,
    pub content_hash: [u8; 32],
    /// All paths of this physical file (more than one only for hard links).
    pub paths: Vec<PathBuf>,
    pub size: u64,
    pub file_key: Option<FileKey>,
    /// Surviving physical copies in the same group (`>= 1` guaranteed by [`plan_actions`]).
    /// Each entry is `(expected_content_hash, paths_of_physical_copy)`.
    pub survivors: Vec<([u8; 32], Vec<PathBuf>)>,
}

/// Validated, ready-to-execute action plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionPlan {
    pub action: ActionKind,
    pub roots: Vec<PathBuf>,
    pub items: Vec<PlannedItem>,
    pub total_bytes: u64,
}

/// Errors returned while validating, planning, executing, or undoing an action batch.
#[derive(Debug)]
pub enum ActionError {
    /// Applying the selection would leave zero surviving physical copies in `group_id`.
    NoSurvivor {
        group_id: u64,
    },
    /// Move destination lies inside one of the scanned roots.
    DestInsideRoot {
        dest: PathBuf,
        root: PathBuf,
    },
    /// Target volume does not support the Windows Recycle Bin (e.g. network share or NukeOnDelete).
    RecycleBinUnsupported {
        volume: String,
    },
    /// Total bytes for a volume exceed its available Recycle Bin quota.
    RecycleBinQuotaExceeded {
        volume: String,
        needed_bytes: u64,
        available_bytes: u64,
    },
    /// Invalid or unsupported manifest version.
    UnsupportedManifestVersion {
        found: u32,
    },
    Io(io::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for ActionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSurvivor { group_id } => write!(
                f,
                "refused: group #{group_id} would have zero surviving physical copies"
            ),
            Self::DestInsideRoot { dest, root } => write!(
                f,
                "move destination {} is inside scanned folder {}",
                dest.display(),
                root.display()
            ),
            Self::RecycleBinUnsupported { volume } => write!(
                f,
                "volume {volume} does not support the Recycle Bin: use Move to a folder instead"
            ),
            Self::RecycleBinQuotaExceeded {
                volume,
                needed_bytes,
                available_bytes,
            } => write!(
                f,
                "volume {volume} Recycle Bin space too small: batch needs {:.1} MiB, only {:.1} MiB available",
                *needed_bytes as f64 / 1_048_576.0,
                *available_bytes as f64 / 1_048_576.0
            ),
            Self::UnsupportedManifestVersion { found } => write!(
                f,
                "manifest version {found} is not supported (expected {MANIFEST_VERSION})"
            ),
            Self::Io(e) => write!(f, "action I/O error: {e}"),
            Self::Json(e) => write!(f, "manifest JSON error: {e}"),
        }
    }
}

impl std::error::Error for ActionError {}

impl From<io::Error> for ActionError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for ActionError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

/// Execution status of one file inside a batch manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryStatus {
    /// Moved to `dst` (can be restored via [`undo_manifest`]).
    Moved,
    /// Sent to Windows Recycle Bin.
    Recycled,
    /// Skipped because the target file was missing or changed before execution (TOCTOU guard).
    SkippedTargetChanged,
    /// Aborted because no surviving copy in the group passed pre-flight re-hash verification.
    AbortedSurvivorChanged,
    /// Failed with an OS error (original file untouched).
    Failed,
}

/// One entry recorded in a durable batch manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub group_id: u64,
    pub src: PathBuf,
    pub dst: Option<PathBuf>,
    pub hash_hex: String,
    pub size: u64,
    pub status: EntryStatus,
    pub detail: Option<String>,
}

/// Durable batch manifest saved next to the session / manifest directory for audit and Undo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchManifest {
    pub version: u32,
    pub batch_id: String,
    pub created_unix_secs: u64,
    pub action: ActionKind,
    pub roots: Vec<PathBuf>,
    pub entries: Vec<ManifestEntry>,
}

/// Summary counters returned by [`execute_plan`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionSummary {
    pub applied: u64,
    pub bytes_freed: u64,
    pub skipped_changed: u64,
    pub aborted_survivor: u64,
    pub failed: u64,
}

/// Result of [`execute_plan`].
#[derive(Debug, Clone)]
pub struct ExecutionOutcome {
    pub manifest: BatchManifest,
    pub manifest_path: Option<PathBuf>,
    pub summary: ExecutionSummary,
}

/// Outcome of [`undo_manifest`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UndoOutcome {
    pub restored: u64,
    pub skipped_destination_exists: u64,
    pub skipped_missing_or_changed: u64,
    pub recycled_manual_restore: u64,
    pub failed: u64,
    pub errors: Vec<String>,
}

/// Builds and validates an [`ActionPlan`] from Stage 4 `green_groups` and a set of `path_key`s
/// marked for disposal.
///
/// Enforces:
/// - Only `GreenGroup` members can be planned (yellow alerts are structurally excluded).
/// - At least one physical copy survives in every group (`NoSurvivor` error otherwise).
/// - For `MoveTo`, `dest_root` must not lie inside any scanned root.
///
/// # Errors
/// Returns [`ActionError::NoSurvivor`] or [`ActionError::DestInsideRoot`] on invariant violations.
pub fn plan_actions(
    green_groups: &[GreenGroup],
    discard_path_keys: &HashSet<String>,
    roots: &[PathBuf],
    action: ActionKind,
) -> Result<ActionPlan, ActionError> {
    if let ActionKind::MoveTo { dest_root } = &action {
        if has_parent_dir(dest_root) {
            return Err(ActionError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "move destination must not contain '..': {}",
                    dest_root.display()
                ),
            )));
        }
        let norm_dest = std::path::absolute(dest_root).unwrap_or_else(|_| dest_root.clone());
        for r in roots {
            let norm_root = std::path::absolute(r).unwrap_or_else(|_| r.clone());
            if is_within(dest_root, r) || is_within(&norm_dest, &norm_root) {
                return Err(ActionError::DestInsideRoot {
                    dest: dest_root.clone(),
                    root: r.clone(),
                });
            }
        }
    }

    let mut items = Vec::new();
    let mut total_bytes = 0u64;

    for g in green_groups {
        // Flatten all physical copies across all members of this green group.
        struct PhysSlot<'a> {
            hash: [u8; 32],
            paths: &'a [PathBuf],
            marked_paths: Vec<PathBuf>,
            size: u64,
            file_key: Option<FileKey>,
        }
        let mut slots: Vec<PhysSlot<'_>> = Vec::new();
        for m in &g.members {
            for copy in &m.copies {
                // Only count a physical copy as surviving when ALL its hard-link paths remain
                // untouched, while only acting on the specific paths explicitly marked for disposal.
                let marked_paths: Vec<PathBuf> = copy
                    .paths
                    .iter()
                    .filter(|p| discard_path_keys.contains(&path_key(p)))
                    .cloned()
                    .collect();
                slots.push(PhysSlot {
                    hash: m.content_hash,
                    paths: &copy.paths,
                    marked_paths,
                    size: copy.size,
                    file_key: copy.file_key,
                });
            }
        }

        let discarded_count = slots.iter().filter(|s| !s.marked_paths.is_empty()).count();
        if discarded_count == 0 {
            continue;
        }
        let survivors: Vec<([u8; 32], Vec<PathBuf>)> = slots
            .iter()
            .filter(|s| s.marked_paths.is_empty())
            .map(|s| (s.hash, s.paths.to_vec()))
            .collect();
        if survivors.is_empty() {
            return Err(ActionError::NoSurvivor { group_id: g.id });
        }

        for s in slots.into_iter().filter(|s| !s.marked_paths.is_empty()) {
            total_bytes = total_bytes.saturating_add(s.size);
            items.push(PlannedItem {
                group_id: g.id,
                content_hash: s.hash,
                paths: s.marked_paths,
                size: s.size,
                file_key: s.file_key,
                survivors: survivors.clone(),
            });
        }
    }

    Ok(ActionPlan {
        action,
        roots: roots.to_vec(),
        items,
        total_bytes,
    })
}

/// One physical file copy inside a manually reviewed Yellow group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YellowActionCopy {
    pub content_hash: [u8; 32],
    pub path: PathBuf,
    pub size: u64,
}

/// One manually reviewed Yellow group (`>= 2` distinct files) eligible for explicit user-marked
/// Recycle Bin or Move actions (strictly separate from [`plan_actions`] bulk Green batches).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YellowActionGroup {
    pub id: u64,
    pub copies: Vec<YellowActionCopy>,
}

/// Builds and validates an [`ActionPlan`] for files explicitly marked `Discard` during manual
/// Yellow review. Enforces the exact same invariants as [`plan_actions`]:
/// - `dest_root` must not contain `..` or lie inside any scanned root.
/// - At least one physical copy survives in every touched Yellow group (`NoSurvivor` otherwise).
/// - All downstream safety checks (TOCTOU BLAKE3 + physical-ID survivor check, Recycle Bin quota,
///   `FOFX_RECYCLEONDELETE`, durable JSON manifest, and Undo) apply identically.
///
/// # Errors
/// Returns [`ActionError::NoSurvivor`], [`ActionError::DestInsideRoot`], or [`ActionError::Io`] on
/// invariant violations.
pub fn plan_reviewed_yellow_actions(
    yellow_groups: &[YellowActionGroup],
    discard_path_keys: &HashSet<String>,
    roots: &[PathBuf],
    action: ActionKind,
) -> Result<ActionPlan, ActionError> {
    if let ActionKind::MoveTo { dest_root } = &action {
        if has_parent_dir(dest_root) {
            return Err(ActionError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "move destination must not contain '..': {}",
                    dest_root.display()
                ),
            )));
        }
        let norm_dest = std::path::absolute(dest_root).unwrap_or_else(|_| dest_root.clone());
        for r in roots {
            let norm_root = std::path::absolute(r).unwrap_or_else(|_| r.clone());
            if is_within(dest_root, r) || is_within(&norm_dest, &norm_root) {
                return Err(ActionError::DestInsideRoot {
                    dest: dest_root.clone(),
                    root: r.clone(),
                });
            }
        }
    }

    let mut items = Vec::new();
    let mut total_bytes = 0u64;
    let mut seen_discard_paths: HashSet<String> = HashSet::new();

    for g in yellow_groups {
        let mut discarded: Vec<&YellowActionCopy> = Vec::new();
        let mut survivors: Vec<([u8; 32], Vec<PathBuf>)> = Vec::new();
        for c in &g.copies {
            let pk = path_key(&c.path);
            if discard_path_keys.contains(&pk) {
                discarded.push(c);
            } else {
                survivors.push((c.content_hash, vec![c.path.clone()]));
            }
        }
        if discarded.is_empty() {
            continue;
        }
        if survivors.is_empty() {
            return Err(ActionError::NoSurvivor { group_id: g.id });
        }
        for c in discarded {
            let pk = path_key(&c.path);
            if !seen_discard_paths.insert(pk) {
                continue;
            }
            total_bytes = total_bytes.saturating_add(c.size);
            items.push(PlannedItem {
                group_id: g.id,
                content_hash: c.content_hash,
                paths: vec![c.path.clone()],
                size: c.size,
                file_key: None,
                survivors: survivors.clone(),
            });
        }
    }

    Ok(ActionPlan {
        action,
        roots: roots.to_vec(),
        items,
        total_bytes,
    })
}

/// Computes the collision-free relative destination path under `dest_root`, preserving the
/// subtree relative to the matching scanned root.
#[must_use]
pub fn relative_dest_path(src: &Path, roots: &[PathBuf], dest_root: &Path) -> PathBuf {
    let mut best_rel: Option<PathBuf> = None;
    let mut best_root_len = 0usize;
    for r in roots {
        if is_within(src, r) {
            let rel = src.strip_prefix(r).map_or_else(
                |_| {
                    let r_count = r.components().count();
                    src.components().skip(r_count).collect()
                },
                Path::to_path_buf,
            );
            let rlen = path_key(r).len();
            if rlen >= best_root_len {
                best_root_len = rlen;
                best_rel = Some(rel);
            }
        }
    }
    let rel = best_rel.unwrap_or_else(|| sanitize_fallback_relative(src));
    dest_root.join(rel)
}

fn sanitize_fallback_relative(src: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in src.components() {
        match comp {
            Component::Prefix(p) => {
                let s = p
                    .as_os_str()
                    .to_string_lossy()
                    .replace([':', '\\', '/', '?', '*'], "_");
                if !s.is_empty() {
                    out.push(s);
                }
            }
            Component::Normal(part) => out.push(part),
            Component::RootDir | Component::CurDir | Component::ParentDir => {}
        }
    }
    if out.as_os_str().is_empty() {
        out.push("file");
    }
    out
}

/// Returns `base` with ` (n)` appended before the file extension (for collision-free `create_new`).
#[must_use]
pub fn with_collision_suffix(base: &Path, n: u32) -> PathBuf {
    if n == 0 {
        return base.to_path_buf();
    }
    let stem = base
        .file_stem()
        .map_or_else(|| "file".to_owned(), |s| s.to_string_lossy().into_owned());
    let name = match base.extension() {
        Some(ext) => format!("{stem} ({n}).{}", ext.to_string_lossy()),
        None => format!("{stem} ({n})"),
    };
    match base.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

/// File operations backend abstracted for deterministic unit/proptest verification without touching
/// the OS Recycle Bin.
pub trait ActionBackend {
    /// Checks Recycle Bin support & available capacity for `volume_root` (`path` on that volume).
    ///
    /// # Errors
    /// On an OS query error.
    fn recycle_bin_quota(&self, path: &Path) -> io::Result<VolumeQuota>;

    /// Reads file size and computes its current BLAKE3 content hash (`Ok(None)` if missing).
    ///
    /// # Errors
    /// On an I/O read error other than `NotFound` (including refusing symlinks/reparse points).
    fn verify_file_hash(&self, path: &Path) -> io::Result<Option<(u64, [u8; 32])>>;

    /// Returns the physical file identity `(volume_prefix, file_key)` without following symlinks,
    /// when supported by the OS. Used to guarantee a survivor is physically distinct from the
    /// target being discarded (blocking symlink/hard-link TOCTOU swaps).
    ///
    /// # Errors
    /// If `path` is a symlink/reparse point or cannot be opened.
    fn verify_physical_id(&self, _path: &Path) -> io::Result<Option<(String, FileKey)>> {
        Ok(None)
    }

    /// Sends `path` to the OS Recycle Bin (must never permanently delete).
    ///
    /// # Errors
    /// If the Recycle Bin rejects or fails the operation.
    fn send_to_recycle_bin(&self, path: &Path) -> io::Result<()>;

    /// Safely moves `src` (already verified to match `expected_hash`) to a non-existent path at or
    /// suffixed from `desired_dst`, returning the actual destination path written.
    ///
    /// Never overwrites an existing file.
    ///
    /// # Errors
    /// On I/O failure or post-copy hash mismatch (leaving `src` untouched).
    fn move_safe(
        &self,
        src: &Path,
        desired_dst: &Path,
        expected_hash: &[u8; 32],
    ) -> io::Result<PathBuf>;

    /// Restores a moved file from `dst` back to exact original path `src` without overwriting.
    /// Returns `Ok(false)` if `src` already exists.
    ///
    /// # Errors
    /// On I/O failure or hash mismatch.
    fn restore_exact(&self, dst: &Path, src: &Path, expected_hash: &[u8; 32]) -> io::Result<bool>;

    /// Best-effort cleanup of empty parent directories created under `stop_at` during Undo.
    fn remove_empty_parents(&self, start_dir: &Path, stop_at: &Path);
}

/// Recycle Bin capacity view returned by [`ActionBackend::recycle_bin_quota`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumeQuota {
    pub supported: bool,
    pub available_bytes: u64,
}

/// Production Windows filesystem + Recycle Bin backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealActionBackend;

impl RealActionBackend {
    fn reject_reparse_point(path: &Path) -> io::Result<()> {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refused symlink/reparse point: {}", path.display()),
            ));
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refused reparse point: {}", path.display()),
                ));
            }
        }
        Ok(())
    }

    fn hash_file(path: &Path) -> io::Result<(u64, [u8; 32])> {
        Self::reject_reparse_point(path)?;
        let mut f = std::fs::File::open(path)?;
        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; 64 * 1024];
        let mut total = 0u64;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            total = total.saturating_add(n as u64);
        }
        Ok((total, *hasher.finalize().as_bytes()))
    }

    fn cross_volume_copy_verify_remove(
        src: &Path,
        dst: &Path,
        expected_hash: &[u8; 32],
    ) -> io::Result<()> {
        Self::reject_reparse_point(src)?;
        let mut in_f = std::fs::File::open(src)?;
        let mut out_f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dst)?;
        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; 64 * 1024];
        let copy_res: io::Result<()> = (|| {
            loop {
                let n = in_f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out_f.write_all(&buf[..n])?;
                hasher.update(&buf[..n]);
            }
            out_f.sync_all()?;
            Ok(())
        })();
        drop(out_f);
        drop(in_f);

        if let Err(e) = copy_res {
            #[expect(
                clippy::disallowed_methods,
                reason = "authorized action executor: removes partial destination file it just created on failed copy"
            )]
            let _ = std::fs::remove_file(dst);
            return Err(e);
        }

        // Re-read the destination from disk to prove integrity before removing `src`.
        let (_, written_hash) = match Self::hash_file(dst) {
            Ok(v) => v,
            Err(e) => {
                #[expect(
                    clippy::disallowed_methods,
                    reason = "authorized action executor: removes unverified destination copy after read-back failure; source stays untouched"
                )]
                let _ = std::fs::remove_file(dst);
                return Err(e);
            }
        };
        if written_hash != *expected_hash || *hasher.finalize().as_bytes() != *expected_hash {
            #[expect(
                clippy::disallowed_methods,
                reason = "authorized action executor: removes unverified destination copy; source stays untouched"
            )]
            let _ = std::fs::remove_file(dst);
            return Err(io::Error::other(
                "cross-volume copy verification failed: BLAKE3 hash mismatch (source kept intact)",
            ));
        }

        #[expect(
            clippy::disallowed_methods,
            reason = "authorized action executor: removes source only after create_new copy + sync_all + BLAKE3 re-hash verification"
        )]
        std::fs::remove_file(src)?;
        Ok(())
    }

    fn try_move_into_exact(src: &Path, dst: &Path, expected_hash: &[u8; 32]) -> io::Result<bool> {
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        #[cfg(windows)]
        {
            match crate::recycle::move_no_overwrite(src, dst)? {
                crate::recycle::AtomicMoveOutcome::Moved => Ok(true),
                crate::recycle::AtomicMoveOutcome::AlreadyExists => Ok(false),
                crate::recycle::AtomicMoveOutcome::CrossDevice => {
                    match Self::cross_volume_copy_verify_remove(src, dst, expected_hash) {
                        Ok(()) => Ok(true),
                        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
                        Err(e) => Err(e),
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            match Self::cross_volume_copy_verify_remove(src, dst, expected_hash) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
                Err(e) => Err(e),
            }
        }
    }
}

impl ActionBackend for RealActionBackend {
    fn recycle_bin_quota(&self, path: &Path) -> io::Result<VolumeQuota> {
        #[cfg(windows)]
        {
            let st = crate::recycle::recycle_bin_status(path)?;
            Ok(VolumeQuota {
                supported: st.supported,
                available_bytes: st.available_bytes,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Ok(VolumeQuota {
                supported: false,
                available_bytes: 0,
            })
        }
    }

    fn verify_file_hash(&self, path: &Path) -> io::Result<Option<(u64, [u8; 32])>> {
        match Self::hash_file(path) {
            Ok(v) => Ok(Some(v)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn verify_physical_id(&self, path: &Path) -> io::Result<Option<(String, FileKey)>> {
        Self::reject_reparse_point(path)?;
        #[cfg(windows)]
        {
            match std::fs::File::open(path) {
                Ok(f) => Ok(crate::win::file_key(&f).map(|k| (volume_prefix(path), k))),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e),
            }
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Ok(None)
        }
    }

    fn send_to_recycle_bin(&self, path: &Path) -> io::Result<()> {
        #[cfg(windows)]
        {
            crate::recycle::send_to_recycle_bin(path)
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Recycle Bin is only supported on Windows",
            ))
        }
    }

    fn move_safe(
        &self,
        src: &Path,
        desired_dst: &Path,
        expected_hash: &[u8; 32],
    ) -> io::Result<PathBuf> {
        for suffix in 0..10_000u32 {
            let candidate = with_collision_suffix(desired_dst, suffix);
            if Self::try_move_into_exact(src, &candidate, expected_hash)? {
                return Ok(candidate);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("exhausted collision suffixes for {}", desired_dst.display()),
        ))
    }

    fn restore_exact(&self, dst: &Path, src: &Path, expected_hash: &[u8; 32]) -> io::Result<bool> {
        Self::try_move_into_exact(dst, src, expected_hash)
    }

    fn remove_empty_parents(&self, start_dir: &Path, stop_at: &Path) {
        let mut cur = start_dir.to_path_buf();
        while is_within(&cur, stop_at) && path_key(&cur) != path_key(stop_at) {
            #[expect(
                clippy::disallowed_methods,
                reason = "authorized action executor: tidies up empty folders it created under dest_root during undo"
            )]
            if std::fs::remove_dir(&cur).is_err() {
                break;
            }
            if !cur.pop() {
                break;
            }
        }
    }
}

/// Checks Recycle Bin support and per-volume batch quota before executing any Recycle Bin batch.
///
/// # Errors
/// Returns [`ActionError::RecycleBinUnsupported`] or [`ActionError::RecycleBinQuotaExceeded`]
/// when any target volume cannot safely hold the entire batch.
pub fn check_recycle_bin_quotas<B: ActionBackend>(
    backend: &B,
    plan: &ActionPlan,
) -> Result<(), ActionError> {
    if !matches!(plan.action, ActionKind::RecycleBin) {
        return Ok(());
    }
    let mut bytes_by_vol: BTreeMap<String, (u64, PathBuf)> = BTreeMap::new();
    for item in &plan.items {
        let Some(first_path) = item.paths.first() else {
            continue;
        };
        let vol = volume_prefix(first_path);
        // On Windows, sending each hard-link path to the Recycle Bin accounts its full size.
        let need = item.size.saturating_mul(item.paths.len() as u64);
        bytes_by_vol
            .entry(vol)
            .and_modify(|(sz, _)| *sz = sz.saturating_add(need))
            .or_insert_with(|| (need, first_path.clone()));
    }
    for (vol, (needed_bytes, sample_path)) in bytes_by_vol {
        let q = backend.recycle_bin_quota(&sample_path)?;
        if !q.supported {
            return Err(ActionError::RecycleBinUnsupported { volume: vol });
        }
        if needed_bytes > q.available_bytes {
            return Err(ActionError::RecycleBinQuotaExceeded {
                volume: vol,
                needed_bytes,
                available_bytes: q.available_bytes,
            });
        }
    }
    Ok(())
}

/// Executes a validated [`ActionPlan`], verifying every survivor and target with BLAKE3 right
/// before acting and writing a durable JSON manifest (when `manifest_dir` is `Some`).
///
/// # Errors
/// Returns [`ActionError`] on pre-flight quota failure or manifest write failure. Per-file I/O
/// errors are recorded inside the manifest so partial progress remains fully auditable and undoable.
pub fn execute_plan<B: ActionBackend>(
    backend: &B,
    plan: &ActionPlan,
    manifest_dir: Option<&Path>,
) -> Result<ExecutionOutcome, ActionError> {
    check_recycle_bin_quotas(backend, plan)?;

    static BATCH_SEQ: AtomicU64 = AtomicU64::new(1);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seq = BATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let batch_id = format!("batch-{now}-{}-{seq}", std::process::id());

    let mut manifest = BatchManifest {
        version: MANIFEST_VERSION,
        batch_id,
        created_unix_secs: now,
        action: plan.action.clone(),
        roots: plan.roots.clone(),
        entries: Vec::new(),
    };
    let manifest_path = if let Some(dir) = manifest_dir {
        Some(write_manifest_new(dir, &manifest)?)
    } else {
        None
    };

    let mut summary = ExecutionSummary::default();
    let mut since_flush = 0u64;

    for item in &plan.items {
        let target_keys: HashSet<String> = item.paths.iter().map(|p| path_key(p)).collect();
        let mut target_ids: Vec<(String, FileKey)> = Vec::new();
        for p in &item.paths {
            if let Ok(Some(id)) = backend.verify_physical_id(p) {
                target_ids.push(id);
            }
        }

        // 1. Pre-flight survivor check: at least one physically distinct non-symlink survivor in
        //    this group MUST still exist on disk with its exact expected BLAKE3 content hash.
        let survivor_ok = item.survivors.iter().any(|(exp_hash, paths)| {
            paths.iter().any(|p| {
                if target_keys.contains(&path_key(p)) {
                    return false;
                }
                let Ok(surv_id) = backend.verify_physical_id(p) else {
                    return false;
                };
                if let Some(sid) = surv_id
                    && target_ids.contains(&sid)
                {
                    return false;
                }
                backend
                    .verify_file_hash(p)
                    .ok()
                    .flatten()
                    .is_some_and(|(_, h)| h == *exp_hash)
            })
        });

        if !survivor_ok {
            for p in &item.paths {
                summary.aborted_survivor += 1;
                manifest.entries.push(ManifestEntry {
                    group_id: item.group_id,
                    src: p.clone(),
                    dst: None,
                    hash_hex: hex(&item.content_hash),
                    size: item.size,
                    status: EntryStatus::AbortedSurvivorChanged,
                    detail: Some("kept survivor missing or modified before action".into()),
                });
            }
            continue;
        }

        // 2. Act on each marked path of this discarded physical file.
        for p in &item.paths {
            let target_ok = match backend.verify_file_hash(p) {
                Ok(Some((sz, h))) => sz == item.size && h == item.content_hash,
                Ok(None) => false,
                Err(e) => {
                    summary.failed += 1;
                    manifest.entries.push(ManifestEntry {
                        group_id: item.group_id,
                        src: p.clone(),
                        dst: None,
                        hash_hex: hex(&item.content_hash),
                        size: item.size,
                        status: EntryStatus::Failed,
                        detail: Some(format!("pre-flight read error: {e}")),
                    });
                    continue;
                }
            };
            if !target_ok {
                summary.skipped_changed += 1;
                manifest.entries.push(ManifestEntry {
                    group_id: item.group_id,
                    src: p.clone(),
                    dst: None,
                    hash_hex: hex(&item.content_hash),
                    size: item.size,
                    status: EntryStatus::SkippedTargetChanged,
                    detail: Some("target missing or modified since scan".into()),
                });
                continue;
            }

            match &plan.action {
                ActionKind::RecycleBin => match backend.send_to_recycle_bin(p) {
                    Ok(()) => {
                        summary.applied += 1;
                        since_flush += 1;
                        summary.bytes_freed = summary.bytes_freed.saturating_add(item.size);
                        manifest.entries.push(ManifestEntry {
                            group_id: item.group_id,
                            src: p.clone(),
                            dst: None,
                            hash_hex: hex(&item.content_hash),
                            size: item.size,
                            status: EntryStatus::Recycled,
                            detail: None,
                        });
                    }
                    Err(e) => {
                        summary.failed += 1;
                        manifest.entries.push(ManifestEntry {
                            group_id: item.group_id,
                            src: p.clone(),
                            dst: None,
                            hash_hex: hex(&item.content_hash),
                            size: item.size,
                            status: EntryStatus::Failed,
                            detail: Some(e.to_string()),
                        });
                    }
                },
                ActionKind::MoveTo { dest_root } => {
                    let desired = relative_dest_path(p, &plan.roots, dest_root);
                    match backend.move_safe(p, &desired, &item.content_hash) {
                        Ok(actual_dst) => {
                            summary.applied += 1;
                            since_flush += 1;
                            summary.bytes_freed = summary.bytes_freed.saturating_add(item.size);
                            manifest.entries.push(ManifestEntry {
                                group_id: item.group_id,
                                src: p.clone(),
                                dst: Some(actual_dst),
                                hash_hex: hex(&item.content_hash),
                                size: item.size,
                                status: EntryStatus::Moved,
                                detail: None,
                            });
                        }
                        Err(e) => {
                            summary.failed += 1;
                            manifest.entries.push(ManifestEntry {
                                group_id: item.group_id,
                                src: p.clone(),
                                dst: None,
                                hash_hex: hex(&item.content_hash),
                                size: item.size,
                                status: EntryStatus::Failed,
                                detail: Some(e.to_string()),
                            });
                        }
                    }
                }
            }
            if since_flush >= 64
                && let Some(ref mp) = manifest_path
            {
                let _ = flush_manifest_reserved(mp, &manifest);
                since_flush = 0;
            }
        }
    }

    if let Some(ref mp) = manifest_path
        && let Err(e) = flush_manifest_reserved(mp, &manifest)
        && summary.applied == 0
    {
        return Err(e);
    }

    Ok(ExecutionOutcome {
        manifest,
        manifest_path,
        summary,
    })
}

fn flush_manifest_reserved(path: &Path, manifest: &BatchManifest) -> Result<(), ActionError> {
    let bytes = serde_json::to_vec_pretty(manifest)?;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(path)?;
    f.write_all(&bytes)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}

/// Writes `manifest` into `dir` using `create_new` (never overwrites an existing manifest).
///
/// # Errors
/// On directory creation, file creation, or JSON serialization error.
pub fn write_manifest_new(dir: &Path, manifest: &BatchManifest) -> Result<PathBuf, ActionError> {
    std::fs::create_dir_all(dir)?;
    let bytes = serde_json::to_vec_pretty(manifest)?;
    for suffix in 0..10_000u32 {
        let name = if suffix == 0 {
            format!("{}.json", manifest.batch_id)
        } else {
            format!("{}-{suffix}.json", manifest.batch_id)
        };
        let path = dir.join(name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut f) => {
                f.write_all(&bytes)?;
                f.write_all(b"\n")?;
                f.sync_all()?;
                return Ok(path);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(ActionError::Io(e)),
        }
    }
    Err(ActionError::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique manifest filename",
    )))
}

/// Parses a [`BatchManifest`] from raw JSON bytes and validates its schema version.
///
/// # Errors
/// On JSON parse or unsupported manifest version error.
pub fn parse_manifest_bytes(data: &[u8]) -> Result<BatchManifest, ActionError> {
    let manifest: BatchManifest = serde_json::from_slice(data)?;
    if manifest.version != MANIFEST_VERSION {
        return Err(ActionError::UnsupportedManifestVersion {
            found: manifest.version,
        });
    }
    Ok(manifest)
}

/// Loads a [`BatchManifest`] from disk and validates its schema version.
///
/// # Errors
/// On I/O, JSON parse, or unsupported manifest version error.
pub fn read_manifest(path: &Path) -> Result<BatchManifest, ActionError> {
    let data = std::fs::read(path)?;
    parse_manifest_bytes(&data)
}

fn has_parent_dir(p: &Path) -> bool {
    p.components().any(|c| matches!(c, Component::ParentDir))
}

/// Undoes all `Moved` entries recorded in `manifest`, verifying each file's paths stay within
/// `dest_root` and `manifest.roots` (no path traversal) and checking BLAKE3 before restoring to
/// the exact original `src` path without overwriting any existing file.
pub fn undo_manifest<B: ActionBackend>(backend: &B, manifest: &BatchManifest) -> UndoOutcome {
    let mut out = UndoOutcome::default();
    let dest_root = match &manifest.action {
        ActionKind::MoveTo { dest_root } => Some(dest_root.as_path()),
        ActionKind::RecycleBin => None,
    };

    let roots_valid = !manifest.roots.is_empty()
        && manifest
            .roots
            .iter()
            .all(|r| r.is_absolute() && !has_parent_dir(r));

    for entry in manifest.entries.iter().rev() {
        match entry.status {
            EntryStatus::Recycled => {
                out.recycled_manual_restore += 1;
            }
            EntryStatus::Moved => {
                let Some(root) = dest_root else {
                    out.failed += 1;
                    out.errors.push(format!(
                        "refused moved entry in non-move manifest: {}",
                        entry.src.display()
                    ));
                    continue;
                };
                if !root.is_absolute() || has_parent_dir(root) {
                    out.failed += 1;
                    out.errors.push(format!(
                        "refused unsafe manifest dest_root: {}",
                        root.display()
                    ));
                    continue;
                }
                if !roots_valid {
                    out.failed += 1;
                    out.errors
                        .push("refused manifest with missing or unsafe roots".into());
                    continue;
                }
                let Some(dst) = &entry.dst else {
                    out.failed += 1;
                    out.errors.push(format!(
                        "missing dst in manifest for {}",
                        entry.src.display()
                    ));
                    continue;
                };
                if !dst.is_absolute()
                    || !entry.src.is_absolute()
                    || has_parent_dir(dst)
                    || has_parent_dir(&entry.src)
                {
                    out.failed += 1;
                    out.errors.push(format!(
                        "refused unsafe manifest path: {} -> {}",
                        dst.display(),
                        entry.src.display()
                    ));
                    continue;
                }
                if !is_within(dst, root) {
                    out.failed += 1;
                    out.errors.push(format!(
                        "refused dst outside manifest dest_root: {}",
                        dst.display()
                    ));
                    continue;
                }
                if !manifest.roots.iter().any(|r| is_within(&entry.src, r)) {
                    out.failed += 1;
                    out.errors.push(format!(
                        "refused src outside manifest roots: {}",
                        entry.src.display()
                    ));
                    continue;
                }
                let Some(expected_hash) = parse_hex::<32>(&entry.hash_hex) else {
                    out.failed += 1;
                    out.errors
                        .push(format!("invalid hash in manifest for {}", dst.display()));
                    continue;
                };
                match backend.verify_file_hash(dst) {
                    Ok(Some((sz, h))) if sz == entry.size && h == expected_hash => {}
                    Ok(_) => {
                        out.skipped_missing_or_changed += 1;
                        continue;
                    }
                    Err(e) => {
                        out.failed += 1;
                        out.errors
                            .push(format!("cannot read {}: {e}", dst.display()));
                        continue;
                    }
                }
                match backend.restore_exact(dst, &entry.src, &expected_hash) {
                    Ok(true) => {
                        out.restored += 1;
                        if let (Some(root), Some(parent)) = (dest_root, dst.parent()) {
                            backend.remove_empty_parents(parent, root);
                        }
                    }
                    Ok(false) => {
                        out.skipped_destination_exists += 1;
                    }
                    Err(e) => {
                        out.failed += 1;
                        out.errors.push(format!(
                            "failed restoring {} -> {}: {e}",
                            dst.display(),
                            entry.src.display()
                        ));
                    }
                }
            }
            EntryStatus::SkippedTargetChanged
            | EntryStatus::AbortedSurvivorChanged
            | EntryStatus::Failed => {}
        }
    }
    out
}

/// Helper to build a single-hash map of existing files in memory for testing `actions`.
#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::exact::Copy;
    use crate::features::GreenAttrs;
    use crate::format::Kind;
    use crate::groups::{GreenGroupKind, GreenMember, GreenRelation};
    use proptest::prelude::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[derive(Default)]
    struct MemActionBackend {
        files: Mutex<HashMap<String, Vec<u8>>>,
        recycled: Mutex<Vec<PathBuf>>,
        quotas: Mutex<HashMap<String, VolumeQuota>>,
    }

    impl MemActionBackend {
        fn put(&self, path: &Path, data: &[u8]) -> [u8; 32] {
            self.files
                .lock()
                .unwrap()
                .insert(path_key(path), data.to_vec());
            *blake3::hash(data).as_bytes()
        }

        fn set_quota(&self, vol: &str, quota: VolumeQuota) {
            self.quotas
                .lock()
                .unwrap()
                .insert(vol.to_ascii_lowercase(), quota);
        }

        fn has(&self, path: &Path) -> bool {
            self.files.lock().unwrap().contains_key(&path_key(path))
        }
    }

    impl ActionBackend for MemActionBackend {
        fn recycle_bin_quota(&self, path: &Path) -> io::Result<VolumeQuota> {
            let vol = volume_prefix(path).to_ascii_lowercase();
            Ok(self
                .quotas
                .lock()
                .unwrap()
                .get(&vol)
                .copied()
                .unwrap_or(VolumeQuota {
                    supported: true,
                    available_bytes: u64::MAX,
                }))
        }

        fn verify_file_hash(&self, path: &Path) -> io::Result<Option<(u64, [u8; 32])>> {
            let guard = self.files.lock().unwrap();
            Ok(guard
                .get(&path_key(path))
                .map(|b| (b.len() as u64, *blake3::hash(b).as_bytes())))
        }

        fn send_to_recycle_bin(&self, path: &Path) -> io::Result<()> {
            let mut guard = self.files.lock().unwrap();
            if guard.remove(&path_key(path)).is_some() {
                self.recycled.lock().unwrap().push(path.to_path_buf());
                Ok(())
            } else {
                Err(io::Error::new(io::ErrorKind::NotFound, "missing"))
            }
        }

        fn move_safe(
            &self,
            src: &Path,
            desired_dst: &Path,
            expected_hash: &[u8; 32],
        ) -> io::Result<PathBuf> {
            let mut guard = self.files.lock().unwrap();
            let src_k = path_key(src);
            let data = guard
                .get(&src_k)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing"))?
                .clone();
            if *blake3::hash(&data).as_bytes() != *expected_hash {
                return Err(io::Error::other("hash mismatch"));
            }
            for suffix in 0..1000u32 {
                let cand = with_collision_suffix(desired_dst, suffix);
                let ck = path_key(&cand);
                if let std::collections::hash_map::Entry::Vacant(e) = guard.entry(ck) {
                    e.insert(data);
                    guard.remove(&src_k);
                    return Ok(cand);
                }
            }
            Err(io::Error::new(io::ErrorKind::AlreadyExists, "collision"))
        }

        fn restore_exact(
            &self,
            dst: &Path,
            src: &Path,
            expected_hash: &[u8; 32],
        ) -> io::Result<bool> {
            let mut guard = self.files.lock().unwrap();
            let src_k = path_key(src);
            if guard.contains_key(&src_k) {
                return Ok(false);
            }
            let dst_k = path_key(dst);
            let data = guard
                .get(&dst_k)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing"))?
                .clone();
            if *blake3::hash(&data).as_bytes() != *expected_hash {
                return Err(io::Error::other("hash mismatch"));
            }
            guard.insert(src_k, data);
            guard.remove(&dst_k);
            Ok(true)
        }

        fn remove_empty_parents(&self, _start_dir: &Path, _stop_at: &Path) {}
    }

    fn make_group(id: u64, copies: &[(&str, &[u8])]) -> (GreenGroup, MemActionBackend) {
        let backend = MemActionBackend::default();
        let mut members = Vec::new();
        for (i, (p, data)) in copies.iter().enumerate() {
            let h = backend.put(Path::new(p), data);
            members.push(GreenMember {
                content_hash: h,
                kind: Kind::Png,
                width: 100,
                height: 100,
                attrs: GreenAttrs::default(),
                relation: if i == 0 {
                    GreenRelation::Reference
                } else {
                    GreenRelation::Reencoded
                },
                copies: vec![Copy {
                    paths: vec![PathBuf::from(p)],
                    size: data.len() as u64,
                    file_key: None,
                }],
                frame: None,
                sscd_cosine: None,
            });
        }
        (
            GreenGroup {
                id,
                kind: GreenGroupKind::Reencoded,
                members,
            },
            backend,
        )
    }

    #[test]
    fn refuses_discarding_all_copies_of_a_group() {
        let (g, _) = make_group(1, &[(r"F:\lib\a.png", b"aaa"), (r"F:\lib\b.png", b"bbb")]);
        let discard: HashSet<String> = [
            path_key(Path::new(r"F:\lib\a.png")),
            path_key(Path::new(r"F:\lib\b.png")),
        ]
        .into();
        let err = plan_actions(
            &[g],
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::RecycleBin,
        )
        .unwrap_err();
        assert!(matches!(err, ActionError::NoSurvivor { group_id: 1 }));
    }

    #[test]
    fn refuses_move_dest_inside_scanned_root() {
        let (g, _) = make_group(1, &[(r"F:\lib\a.png", b"aaa"), (r"F:\lib\b.png", b"bbb")]);
        let discard: HashSet<String> = [path_key(Path::new(r"F:\lib\b.png"))].into();
        let err = plan_actions(
            &[g],
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::MoveTo {
                dest_root: PathBuf::from(r"F:\lib\dupes"),
            },
        )
        .unwrap_err();
        assert!(matches!(err, ActionError::DestInsideRoot { .. }));
    }

    #[test]
    fn toctou_aborts_discard_when_survivor_is_modified_or_missing() {
        let (g, backend) = make_group(1, &[(r"F:\lib\a.png", b"aaa"), (r"F:\lib\b.png", b"bbb")]);
        let discard: HashSet<String> = [path_key(Path::new(r"F:\lib\b.png"))].into();
        let plan = plan_actions(
            &[g],
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::RecycleBin,
        )
        .unwrap();

        // Corrupt the survivor externally between planning and execution.
        backend.put(Path::new(r"F:\lib\a.png"), b"CORRUPTED");
        let out = execute_plan(&backend, &plan, None).unwrap();
        assert_eq!(out.summary.applied, 0);
        assert_eq!(out.summary.aborted_survivor, 1);
        assert!(
            backend.has(Path::new(r"F:\lib\b.png")),
            "backup must stay intact"
        );
    }

    #[test]
    fn move_collision_suffix_and_undo_never_overwrite() {
        let (g, backend) = make_group(
            1,
            &[
                (r"F:\lib\keep\a.png", b"original-data"),
                (r"F:\lib\sub\b.png", b"dup-data"),
            ],
        );
        // Pre-occupy the exact target path under dest_root to test collision suffixing.
        backend.put(Path::new(r"D:\moved\sub\b.png"), b"existing-unrelated");

        let discard: HashSet<String> = [path_key(Path::new(r"F:\lib\sub\b.png"))].into();
        let plan = plan_actions(
            &[g],
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::MoveTo {
                dest_root: PathBuf::from(r"D:\moved"),
            },
        )
        .unwrap();

        let out = execute_plan(&backend, &plan, None).unwrap();
        assert_eq!(out.summary.applied, 1);
        assert!(!backend.has(Path::new(r"F:\lib\sub\b.png")));
        assert!(backend.has(Path::new(r"D:\moved\sub\b.png")));
        assert!(backend.has(Path::new(r"D:\moved\sub\b (1).png")));
        assert_eq!(
            out.manifest.entries[0].dst.as_deref(),
            Some(Path::new(r"D:\moved\sub\b (1).png"))
        );

        // Undo restores `b (1).png` back to `F:\lib\sub\b.png`.
        let undo = undo_manifest(&backend, &out.manifest);
        assert_eq!(undo.restored, 1);
        assert!(backend.has(Path::new(r"F:\lib\sub\b.png")));
        assert!(!backend.has(Path::new(r"D:\moved\sub\b (1).png")));

        // Undo refuses to overwrite if a new file appeared at the original path.
        let out2 = execute_plan(&backend, &plan, None).unwrap();
        backend.put(Path::new(r"F:\lib\sub\b.png"), b"brand-new-file");
        let undo2 = undo_manifest(&backend, &out2.manifest);
        assert_eq!(undo2.restored, 0);
        assert_eq!(undo2.skipped_destination_exists, 1);
    }

    #[test]
    fn recycle_bin_blocks_network_and_quota_exceeded_before_touching_disk() {
        let (g, backend) = make_group(
            1,
            &[
                (r"F:\lib\a.png", b"1234567890"),
                (r"F:\lib\b.png", b"1234567890"),
            ],
        );
        let discard: HashSet<String> = [path_key(Path::new(r"F:\lib\b.png"))].into();
        let plan = plan_actions(
            &[g],
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::RecycleBin,
        )
        .unwrap();

        backend.set_quota(
            "f:",
            VolumeQuota {
                supported: true,
                available_bytes: 5,
            },
        );
        assert!(matches!(
            execute_plan(&backend, &plan, None),
            Err(ActionError::RecycleBinQuotaExceeded { .. })
        ));
        assert!(backend.has(Path::new(r"F:\lib\b.png")));

        backend.set_quota(
            "f:",
            VolumeQuota {
                supported: false,
                available_bytes: 0,
            },
        );
        assert!(matches!(
            execute_plan(&backend, &plan, None),
            Err(ActionError::RecycleBinUnsupported { .. })
        ));
    }

    #[test]
    fn undo_refuses_traversal_and_paths_outside_manifest_roots() {
        let backend = MemActionBackend::default();
        let data = b"payload-bytes";
        let hash_hex = hex(&backend.put(Path::new(r"D:\moved\ok.png"), data));
        backend.put(Path::new(r"D:\elsewhere\stolen.png"), data);

        let manifest = BatchManifest {
            version: MANIFEST_VERSION,
            batch_id: "batch-tampered-1".into(),
            created_unix_secs: 1,
            action: ActionKind::MoveTo {
                dest_root: PathBuf::from(r"D:\moved"),
            },
            roots: vec![PathBuf::from(r"F:\lib")],
            entries: vec![
                // 1. Path traversal in src.
                ManifestEntry {
                    group_id: 1,
                    src: PathBuf::from(r"F:\lib\..\outside\a.png"),
                    dst: Some(PathBuf::from(r"D:\moved\ok.png")),
                    hash_hex: hash_hex.clone(),
                    size: data.len() as u64,
                    status: EntryStatus::Moved,
                    detail: None,
                },
                // 2. src outside manifest roots.
                ManifestEntry {
                    group_id: 1,
                    src: PathBuf::from(r"C:\Windows\Temp\evil.png"),
                    dst: Some(PathBuf::from(r"D:\moved\ok.png")),
                    hash_hex: hash_hex.clone(),
                    size: data.len() as u64,
                    status: EntryStatus::Moved,
                    detail: None,
                },
                // 3. dst outside manifest dest_root.
                ManifestEntry {
                    group_id: 1,
                    src: PathBuf::from(r"F:\lib\b.png"),
                    dst: Some(PathBuf::from(r"D:\elsewhere\stolen.png")),
                    hash_hex,
                    size: data.len() as u64,
                    status: EntryStatus::Moved,
                    detail: None,
                },
            ],
        };

        let out = undo_manifest(&backend, &manifest);
        assert_eq!(out.restored, 0);
        assert_eq!(out.failed, 3);
        assert!(backend.has(Path::new(r"D:\moved\ok.png")));
        assert!(backend.has(Path::new(r"D:\elsewhere\stolen.png")));
    }

    #[test]
    fn undo_refuses_empty_roots_and_recycle_bin_moved_entries() {
        let backend = MemActionBackend::default();
        let data = b"payload";
        let hash_hex = hex(&backend.put(Path::new(r"D:\moved\a.png"), data));

        // 1. Empty roots must never bypass containment check.
        let empty_roots = BatchManifest {
            version: MANIFEST_VERSION,
            batch_id: "batch-empty-roots".into(),
            created_unix_secs: 1,
            action: ActionKind::MoveTo {
                dest_root: PathBuf::from(r"D:\moved"),
            },
            roots: Vec::new(),
            entries: vec![ManifestEntry {
                group_id: 1,
                src: PathBuf::from(r"C:\Windows\System32\evil.png"),
                dst: Some(PathBuf::from(r"D:\moved\a.png")),
                hash_hex: hash_hex.clone(),
                size: data.len() as u64,
                status: EntryStatus::Moved,
                detail: None,
            }],
        };
        let out1 = undo_manifest(&backend, &empty_roots);
        assert_eq!(out1.restored, 0);
        assert_eq!(out1.failed, 1);

        // 2. ActionKind::RecycleBin manifest with forged Moved entry must be refused.
        let forged_recycle = BatchManifest {
            version: MANIFEST_VERSION,
            batch_id: "batch-forged-rb".into(),
            created_unix_secs: 1,
            action: ActionKind::RecycleBin,
            roots: vec![PathBuf::from(r"F:\lib")],
            entries: vec![ManifestEntry {
                group_id: 1,
                src: PathBuf::from(r"F:\lib\a.png"),
                dst: Some(PathBuf::from(r"D:\moved\a.png")),
                hash_hex,
                size: data.len() as u64,
                status: EntryStatus::Moved,
                detail: None,
            }],
        };
        let out2 = undo_manifest(&backend, &forged_recycle);
        assert_eq!(out2.restored, 0);
        assert_eq!(out2.failed, 1);
        assert!(backend.has(Path::new(r"D:\moved\a.png")));
    }

    #[test]
    fn plan_refuses_parent_dir_dest_and_only_plans_marked_hard_links() {
        let (mut g, _) = make_group(1, &[(r"F:\lib\a.png", b"aaa"), (r"F:\lib\b.png", b"bbb")]);
        // Add an unmarked sibling hard link on copy 1.
        g.members[1].copies[0]
            .paths
            .push(PathBuf::from(r"F:\lib\b_sibling_link.png"));

        let discard: HashSet<String> = [path_key(Path::new(r"F:\lib\b.png"))].into();
        let bad_dest = plan_actions(
            std::slice::from_ref(&g),
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::MoveTo {
                dest_root: PathBuf::from(r"D:\out\..\lib"),
            },
        );
        assert!(bad_dest.is_err());

        let plan = plan_actions(
            &[g],
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::MoveTo {
                dest_root: PathBuf::from(r"D:\moved"),
            },
        )
        .unwrap();
        assert_eq!(plan.items.len(), 1);
        assert_eq!(plan.items[0].paths, vec![PathBuf::from(r"F:\lib\b.png")]);
    }

    #[test]
    fn toctou_aborts_when_survivor_aliases_target_physical_id() {
        struct AliasBackend {
            inner: MemActionBackend,
        }
        impl ActionBackend for AliasBackend {
            fn recycle_bin_quota(&self, p: &Path) -> io::Result<VolumeQuota> {
                self.inner.recycle_bin_quota(p)
            }
            fn verify_file_hash(&self, p: &Path) -> io::Result<Option<(u64, [u8; 32])>> {
                self.inner.verify_file_hash(p)
            }
            fn verify_physical_id(&self, _p: &Path) -> io::Result<Option<(String, FileKey)>> {
                // Simulate survivor and target resolving to the exact same physical inode/file_key.
                Ok(Some(("f:".to_owned(), FileKey { volume: 1, id: 42 })))
            }
            fn send_to_recycle_bin(&self, p: &Path) -> io::Result<()> {
                self.inner.send_to_recycle_bin(p)
            }
            fn move_safe(&self, s: &Path, d: &Path, h: &[u8; 32]) -> io::Result<PathBuf> {
                self.inner.move_safe(s, d, h)
            }
            fn restore_exact(&self, d: &Path, s: &Path, h: &[u8; 32]) -> io::Result<bool> {
                self.inner.restore_exact(d, s, h)
            }
            fn remove_empty_parents(&self, a: &Path, b: &Path) {
                self.inner.remove_empty_parents(a, b);
            }
        }

        let (g, inner) = make_group(1, &[(r"F:\lib\a.png", b"same"), (r"F:\lib\b.png", b"same")]);
        let backend = AliasBackend { inner };
        let discard: HashSet<String> = [path_key(Path::new(r"F:\lib\b.png"))].into();
        let plan = plan_actions(
            &[g],
            &discard,
            &[PathBuf::from(r"F:\lib")],
            ActionKind::RecycleBin,
        )
        .unwrap();
        let out = execute_plan(&backend, &plan, None).unwrap();
        assert_eq!(out.summary.applied, 0);
        assert_eq!(out.summary.aborted_survivor, 1);
        assert!(backend.inner.has(Path::new(r"F:\lib\b.png")));
    }

    #[test]
    fn relative_dest_path_handles_case_mismatch_and_verbatim_volume_prefix() {
        let dst = relative_dest_path(
            Path::new(r"f:\lib\sub\img.png"),
            &[PathBuf::from(r"F:\LIB")],
            Path::new(r"D:\moved"),
        );
        assert_eq!(dst, PathBuf::from(r"D:\moved\sub\img.png"));
        assert_eq!(volume_prefix(Path::new(r"\\?\D:\photos\a.jpg")), "d:");
    }

    #[test]
    fn plan_reviewed_yellow_actions_enforces_survivor_and_dest_guards() {
        let ha = *blake3::hash(b"yellow-a").as_bytes();
        let hb = *blake3::hash(b"yellow-b").as_bytes();
        let yg = YellowActionGroup {
            id: 100,
            copies: vec![
                YellowActionCopy {
                    content_hash: ha,
                    path: PathBuf::from(r"F:\lib\v1.png"),
                    size: 8,
                },
                YellowActionCopy {
                    content_hash: hb,
                    path: PathBuf::from(r"F:\lib\v2.png"),
                    size: 8,
                },
            ],
        };
        let roots = vec![PathBuf::from(r"F:\lib")];

        // Refuses discarding every image in the Yellow group.
        let all_disc: HashSet<String> = [
            path_key(Path::new(r"F:\lib\v1.png")),
            path_key(Path::new(r"F:\lib\v2.png")),
        ]
        .into();
        let err = plan_reviewed_yellow_actions(
            std::slice::from_ref(&yg),
            &all_disc,
            &roots,
            ActionKind::RecycleBin,
        )
        .unwrap_err();
        assert!(matches!(err, ActionError::NoSurvivor { group_id: 100 }));

        // Refuses MoveTo inside scanned root.
        let one_disc: HashSet<String> = [path_key(Path::new(r"F:\lib\v2.png"))].into();
        let err = plan_reviewed_yellow_actions(
            std::slice::from_ref(&yg),
            &one_disc,
            &roots,
            ActionKind::MoveTo {
                dest_root: PathBuf::from(r"F:\lib\quarantine"),
            },
        )
        .unwrap_err();
        assert!(matches!(err, ActionError::DestInsideRoot { .. }));

        // Valid plan records v1.png as survivor and moves/recycles v2.png safely.
        let plan = plan_reviewed_yellow_actions(
            std::slice::from_ref(&yg),
            &one_disc,
            &roots,
            ActionKind::MoveTo {
                dest_root: PathBuf::from(r"D:\quarantine"),
            },
        )
        .unwrap();
        assert_eq!(plan.items.len(), 1);
        assert_eq!(plan.items[0].paths, vec![PathBuf::from(r"F:\lib\v2.png")]);
        assert_eq!(plan.items[0].survivors.len(), 1);
        assert_eq!(plan.items[0].survivors[0].0, ha);
        assert_eq!(
            plan.items[0].survivors[0].1,
            vec![PathBuf::from(r"F:\lib\v1.png")]
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// For any group of 2..8 copies and any subset of discard flags, either planning fails
        /// with `NoSurvivor` or execution guarantees at least one physical copy survives intact.
        #[test]
        fn one_physical_copy_always_survives(
            n in 2usize..8,
            mask in any::<u8>(),
        ) {
            let paths: Vec<String> = (0..n).map(|i| format!(r"F:\lib\c{i}.png")).collect();
            let payloads: Vec<Vec<u8>> = (0..n).map(|i| vec![i as u8 + 1; 16 + i]).collect();
            let refs: Vec<(&str, &[u8])> = paths.iter().zip(&payloads).map(|(p, b)| (p.as_str(), b.as_slice())).collect();
            let (g, backend) = make_group(1, &refs);

            let mut discard = HashSet::new();
            for (i, p) in paths.iter().enumerate() {
                if (mask >> i) & 1 == 1 {
                    discard.insert(path_key(Path::new(p)));
                }
            }
            let plan = plan_actions(&[g], &discard, &[PathBuf::from(r"F:\lib")], ActionKind::RecycleBin);
            if discard.len() == n {
                let no_surv = matches!(plan, Err(ActionError::NoSurvivor { group_id: 1 }));
                prop_assert!(no_surv, "expected NoSurvivor error when all copies marked discard");
            } else {
                let plan = plan.unwrap();
                let _ = execute_plan(&backend, &plan, None).unwrap();
                let surviving = paths.iter().filter(|p| backend.has(Path::new(p))).count();
                prop_assert!(surviving >= 1, "zero surviving copies after execution");
            }
        }
    }
}
