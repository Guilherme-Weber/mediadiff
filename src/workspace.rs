//! UI-agnostic review workspace state machine and session/cache helpers.
//!
//! Owns all review state, live survivor guards (`disposed_keys`), Folder A x Folder B downgrade
//! confirmation, action execution and undo, preview caching, and scan-job configuration behind a
//! framework-free interface so CLI, unit tests, Miri, and fuzz targets remain independent of GPUI.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::actions::{
    self, ActionBackend, ActionKind, ActionPlan, BatchManifest, EntryStatus, ExecutionOutcome,
    UndoOutcome, YellowActionCopy, YellowActionGroup,
};
use crate::cache::Cache;
use crate::comparer::{CompareMode, ImageLru, ZoomState};
use crate::decode::RgbaImage;
use crate::embed::{self, EMBED_MIN_SIDE, EpPreference};
use crate::engine::{Phase, Progress, ScanJobConfig};
use crate::groups::{self, GreenGroup, GreenGroupKind, GreenRelation};
use crate::header::CopyMetadata;
use crate::i18n::{self, Lang};
use crate::knn::{KnnEpPreference, KnnOptions};
use crate::paths::path_key;
use crate::read::ReadOptions;
use crate::report::parse_hex;
use crate::session::{
    self, AutoSelectRule, Decision, FolderPairSummary, FolderRulePreview, ReviewSession,
    SessionBatch, StoredGreenGroup, StoredYellowAlert, YELLOW_DECISION_TAG, YellowCategory,
};
use crate::sets;
use crate::verify::{self, CropMatch, CropMode, VerifyOptions};

/// Launch options for the GPUI desktop review UI.
#[derive(Debug, Clone)]
pub struct UiOptions {
    pub initial_session: Option<PathBuf>,
    pub cache_path: PathBuf,
    pub model_path: Option<PathBuf>,
    pub lang: Lang,
}

/// Repository URL opened from the Settings / About page.
pub const GITHUB_REPO_URL: &str = "https://github.com/Guilherme-Weber/mediadiff";

/// Releases page URL opened from the Settings / Updates card.
pub const GITHUB_RELEASES_URL: &str = "https://github.com/Guilherme-Weber/mediadiff/releases";

/// Opens an allowlisted HTTPS URL in the user's default browser via Windows `explorer.exe`
/// resolved by its absolute `%SystemRoot%` path.
///
/// # Errors
/// Returns an error if the URL is not allowlisted, if launching `explorer.exe` fails, or on
/// non-Windows platforms.
pub fn open_external_url(url: &str) -> Result<(), String> {
    if !url.starts_with(GITHUB_REPO_URL) {
        return Err("refused non-allowlisted URL".into());
    }
    #[cfg(windows)]
    {
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        let explorer = PathBuf::from(root).join("explorer.exe");
        std::process::Command::new(explorer)
            .arg(url)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = url;
        Err("opening URLs is only supported on Windows".into())
    }
}

/// Initial configuration for a [`ReviewWorkspace`].
#[derive(Debug, Clone)]
pub struct WorkspaceConfig {
    pub cache_path: PathBuf,
    pub model_path: Option<PathBuf>,
    pub session_path: Option<PathBuf>,
    pub lang: Lang,
}

/// Snapshot loaded from a SQLite [`ReviewSession`] on a background thread.
#[derive(Debug)]
pub struct LoadedSessionData {
    pub path: PathBuf,
    pub roots: Vec<PathBuf>,
    pub stored_greens: Vec<StoredGreenGroup>,
    pub green_groups: Vec<GreenGroup>,
    pub yellow_alerts: Vec<StoredYellowAlert>,
    pub yellow_groups: YellowGroups,
    pub decisions: HashMap<(u64, String), Decision>,
    pub disposed_keys: HashSet<String>,
    pub folder_pairs: Vec<FolderPairSummary>,
    pub batches: Vec<SessionBatch>,
    /// See [`ReviewWorkspace::old_green_rules`].
    pub old_green_rules: bool,
}

/// Flattened physical copy entry for displaying a [`GreenGroup`]'s members.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatCopySlot {
    pub path: PathBuf,
    pub meta: String,
    pub relation: String,
    pub is_reference: bool,
    pub reason: String,
}

/// Summary of the on-disk SQLite scan cache for the Settings page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheStats {
    pub path: PathBuf,
    pub exists: bool,
    pub size_bytes: u64,
    pub file_rows: u64,
    pub feature_rows: u64,
}

/// One image member inside a multi-image [`YellowGroup`].
#[derive(Debug, Clone, PartialEq)]
pub struct YellowGroupMember {
    pub content_hash_hex: String,
    pub path: PathBuf,
    /// Underlying `StoredYellowAlert::id` linking this member to the anchor (`None` for anchor).
    pub alert_id: Option<u64>,
    pub category: YellowCategory,
    pub orient: u8,
    pub reasons: Vec<String>,
    pub sscd_cosine: Option<f32>,
    pub cell_err: Option<f32>,
    pub cell_bias: Option<f32>,
}

/// Non-chaining star group of related Yellow alerts sharing a common anchor image.
///
/// Gives the Yellow tab the same multi-image review ergonomics as Green without ever letting
/// Yellow images enter Green bulk rules (`Auto: keep best` or `Folder A x Folder B`).
#[derive(Debug, Clone, PartialEq)]
pub struct YellowGroup {
    pub id: u64,
    pub category: YellowCategory,
    pub alert_ids: Vec<u64>,
    /// `members[0]` is the star anchor `[A]`; `members[1..]` are directly related images `[B]`.
    pub members: Vec<YellowGroupMember>,
    pub reviewed: bool,
}

/// The review groups of [`build_yellow_groups`], with an index of the groups each file is in: on a
/// large library they are too many to search on every click.
#[derive(Debug, Default)]
pub struct YellowGroups {
    list: Vec<YellowGroup>,
    by_path: HashMap<String, Vec<u32>>,
}

impl YellowGroups {
    #[must_use]
    pub fn new(alerts: &[StoredYellowAlert]) -> Self {
        let list = build_yellow_groups(alerts);
        let mut by_path: HashMap<String, Vec<u32>> = HashMap::new();
        for (gi, g) in list.iter().enumerate() {
            for m in &g.members {
                let groups = by_path.entry(path_key(&m.path)).or_default();
                if groups.last() != Some(&(gi as u32)) {
                    groups.push(gi as u32);
                }
            }
        }
        Self { list, by_path }
    }

    /// The groups with the file `pk` (a [`path_key`]).
    fn with(&self, pk: &str) -> impl Iterator<Item = &YellowGroup> {
        self.by_path
            .get(pk)
            .into_iter()
            .flatten()
            .map(|&gi| &self.list[gi as usize])
    }
}

impl std::ops::Deref for YellowGroups {
    type Target = [YellowGroup];

    fn deref(&self) -> &[YellowGroup] {
        &self.list
    }
}

/// Active comparison pair metadata for either the Green Groups or Yellow Alerts tab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActivePairInfo {
    pub left_path: PathBuf,
    pub right_path: PathBuf,
    pub left_caption: String,
    pub right_caption: String,
    pub reason: String,
    pub orient: u8,
}

/// UI-agnostic state machine backing the desktop review experience.
pub struct ReviewWorkspace {
    pub lang: Lang,
    pub cache_path: PathBuf,
    pub model_path: Option<PathBuf>,
    pub session_path: Option<PathBuf>,
    pub session: Option<ReviewSession>,
    pub roots: Vec<PathBuf>,

    pub stored_greens: Vec<StoredGreenGroup>,
    pub green_groups: Vec<GreenGroup>,
    pub yellow_alerts: Vec<StoredYellowAlert>,
    pub yellow_groups: YellowGroups,
    pub yellow_filter: Option<YellowCategory>,
    pub filtered_yellow_indices: Vec<usize>,
    /// Green group Keep/Discard decisions keyed by `(green_group_id, path_key)`.
    pub decisions: HashMap<(u64, String), Decision>,
    /// Yellow group manual Keep/Discard decisions keyed by `(yellow_group_id, path_key)`.
    /// Kept strictly separate from `decisions` so Yellow items never enter Green bulk actions.
    pub yellow_decisions: HashMap<(u64, String), Decision>,
    /// `path_key`s already moved or recycled in non-undone batches so survivor guards never count
    /// already-disposed files as surviving copies, and Undo cleanly re-enables them.
    pub disposed_keys: HashSet<String>,
    pub folder_pairs: Vec<FolderPairSummary>,
    pub batches: Vec<SessionBatch>,
    /// The session has re-encoded groups that may come from a version before 1.4.2: bulk commands
    /// skip them until a new scan.
    pub old_green_rules: bool,

    pub selected_green: Option<usize>,
    /// Index into `filtered_yellow_indices` for the currently active Yellow group.
    pub selected_yellow: Option<usize>,
    pub selected_left_member: usize,
    pub selected_member: usize,
    pub selected_yellow_left_member: usize,
    pub selected_yellow_member: usize,
    pub selected_folder_pair: Option<usize>,
    pub folder_keep_a: bool,
    pub folder_preview: Option<FolderRulePreview>,
    pub folder_downgrade_confirmed: bool,

    pub compare_mode: CompareMode,
    pub zoom: ZoomState,
    pub active_crop: Option<CropMatch>,
    pub lru: ImageLru,
    pub mtime_cache: HashMap<String, Option<u64>>,
    pub file_size_cache: HashMap<String, Option<u64>>,
    pub metadata_cache: HashMap<String, Option<CopyMetadata>>,
    pub diff_cache: Option<((String, String, u8), Arc<RgbaImage>)>,

    pub scan_cancel: Option<Arc<AtomicBool>>,
    pub loading_session: bool,
    pub pending_scan_warnings: Vec<String>,
}

impl ReviewWorkspace {
    #[must_use]
    pub fn new(cfg: &WorkspaceConfig) -> Self {
        Self {
            lang: cfg.lang,
            cache_path: cfg.cache_path.clone(),
            model_path: cfg.model_path.clone(),
            session_path: cfg.session_path.clone(),
            session: None,
            roots: Vec::new(),
            stored_greens: Vec::new(),
            green_groups: Vec::new(),
            yellow_alerts: Vec::new(),
            yellow_groups: YellowGroups::default(),
            yellow_filter: None,
            filtered_yellow_indices: Vec::new(),
            decisions: HashMap::new(),
            yellow_decisions: HashMap::new(),
            disposed_keys: HashSet::new(),
            folder_pairs: Vec::new(),
            batches: Vec::new(),
            old_green_rules: false,
            selected_green: None,
            selected_yellow: None,
            selected_left_member: 0,
            selected_member: 1,
            selected_yellow_left_member: 0,
            selected_yellow_member: 1,
            selected_folder_pair: None,
            folder_keep_a: true,
            folder_preview: None,
            folder_downgrade_confirmed: false,
            compare_mode: CompareMode::SideBySide,
            zoom: ZoomState::default(),
            active_crop: None,
            lru: ImageLru::default(),
            mtime_cache: HashMap::new(),
            file_size_cache: HashMap::new(),
            metadata_cache: HashMap::new(),
            diff_cache: None,
            scan_cancel: None,
            loading_session: false,
            pending_scan_warnings: Vec::new(),
        }
    }

    #[must_use]
    pub fn manifests_dir(&self) -> PathBuf {
        self.session_path
            .as_deref()
            .and_then(Path::parent)
            .or_else(|| self.cache_path.parent())
            .unwrap_or_else(|| Path::new("."))
            .join("manifests")
    }

    #[must_use]
    pub fn default_session_path(&self) -> PathBuf {
        if let Some(p) = &self.session_path {
            return p.clone();
        }
        self.cache_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("session.sqlite")
    }

    /// Reads current disk size and row counts of the SQLite scan cache without modifying it.
    #[must_use]
    pub fn inspect_cache_stats(&self) -> CacheStats {
        inspect_cache_stats_at(&self.cache_path)
    }

    /// Resets in-memory preview, mtime, metadata, and diff caches.
    pub fn reset_memory_caches(&mut self) {
        self.lru = ImageLru::default();
        self.mtime_cache.clear();
        self.file_size_cache.clear();
        self.metadata_cache.clear();
        self.diff_cache = None;
    }

    /// Clears all rows from the SQLite scan cache (vacuums to reclaim disk space without deleting
    /// the database file) and resets in-memory preview/metadata caches.
    ///
    /// # Errors
    /// Returns an error if a scan or session load is running, or if SQLite fails.
    pub fn clear_cache(&mut self) -> Result<(u64, u64), String> {
        if self.scan_cancel.is_some() || self.loading_session {
            return Err(if self.lang == Lang::PtBr {
                "Aguarde o fim da varredura ou carregamento antes de limpar o cache.".into()
            } else {
                "Wait for the active scan or session load to finish before clearing the cache."
                    .into()
            });
        }
        self.reset_memory_caches();
        clear_cache_at(&self.cache_path)
    }

    /// Human-readable SSCD ONNX model status for the Settings page.
    #[must_use]
    pub fn model_status_text(&self) -> String {
        match embed::discover_model(self.model_path.as_deref()) {
            Ok(Some(p)) => p.display().to_string(),
            Ok(None) => {
                if self.lang == Lang::PtBr {
                    "Não encontrado (usando apenas pHash8 + Oklab)".to_owned()
                } else {
                    "Not found (using pHash8 + Oklab only)".to_owned()
                }
            }
            Err(e) => e.to_string(),
        }
    }

    /// Builds a unified [`ScanJobConfig`] for scanning `folder` from the desktop UI, sharing the
    /// exact same safety validation (`is_drive_root`, output isolation, fallback warnings) as CLI.
    #[must_use]
    pub fn build_scan_job_config(&self, folder: PathBuf) -> ScanJobConfig {
        ScanJobConfig {
            roots: vec![folder],
            exclude: Vec::new(),
            cache_path: self.cache_path.clone(),
            session_path: Some(self.default_session_path()),
            report_outputs: Vec::new(),
            read: ReadOptions::default(),
            decode: true,
            decode_threads: 0,
            run_stage3: true,
            run_stage4: true,
            model_path: self.model_path.clone(),
            embed_ep: EpPreference::Auto,
            embed_min_side: EMBED_MIN_SIDE,
            knn: KnnOptions {
                ep: KnnEpPreference::Auto,
                ..KnnOptions::default()
            },
            verify: VerifyOptions {
                crop_mode: CropMode::Off,
                ..VerifyOptions::default()
            },
            all_alerts: false,
            allow_drive_root: false,
        }
    }

    /// Installs a background-loaded session snapshot and opens its writable SQLite handle.
    ///
    /// # Errors
    /// If opening the writable `ReviewSession` fails.
    pub fn apply_loaded_session(&mut self, data: LoadedSessionData) -> Result<(), String> {
        let sess = ReviewSession::open(&data.path).map_err(|e| e.to_string())?;
        self.session = Some(sess);
        self.apply_snapshot_fields(data);
        Ok(())
    }

    /// Installs a session snapshot without touching disk (for headless unit tests).
    pub fn apply_loaded_session_in_memory(&mut self, data: LoadedSessionData) {
        self.session = ReviewSession::in_memory().ok();
        self.apply_snapshot_fields(data);
    }

    fn apply_snapshot_fields(&mut self, data: LoadedSessionData) {
        self.session_path = Some(data.path);
        self.roots = data.roots;
        self.old_green_rules = data.old_green_rules;
        self.stored_greens = data.stored_greens;
        self.green_groups = data.green_groups;
        self.yellow_alerts = data.yellow_alerts;
        self.yellow_groups = data.yellow_groups;
        // Before the sync below, which must not count a disposed copy as a survivor.
        self.disposed_keys = data.disposed_keys;
        self.decisions.clear();
        self.yellow_decisions.clear();
        let mut yellow_saved = Vec::new();
        let mut moved = Vec::new();
        for ((gid, pk), dec) in data.decisions {
            if gid >= YELLOW_DECISION_TAG {
                yellow_saved.push((gid & !YELLOW_DECISION_TAG, pk, dec));
            } else {
                self.decisions.insert((gid, pk), dec);
            }
        }
        // Group numbers change with the AI verdicts and with the grouping of another version: a mark
        // whose group no longer has the file goes to the groups that do.
        for (gid, pk, dec) in yellow_saved {
            let ids: Vec<u64> = self.yellow_groups.with(&pk).map(|g| g.id).collect();
            if ids.contains(&gid) {
                self.yellow_decisions.insert((gid, pk), dec);
            } else {
                moved.extend(ids.into_iter().map(|id| ((id, pk.clone()), dec)));
            }
        }
        for (key, dec) in moved {
            self.yellow_decisions.entry(key).or_insert(dec);
        }
        // Sync any persisted Yellow `Discard` across all Yellow groups sharing the same file path
        // so cross-group marks stay consistent when reopening a saved session.
        let persisted_discards: HashSet<String> = self
            .yellow_decisions
            .iter()
            .filter(|&(_, &d)| d == Decision::Discard)
            .map(|((_, pk), _)| pk.clone())
            .collect();
        for pk in persisted_discards {
            for g in self.yellow_groups.with(&pk) {
                let has_other_survivor = g.members.iter().any(|m| {
                    let sk = path_key(&m.path);
                    sk != pk
                        && !self.disposed_keys.contains(&sk)
                        && self.yellow_decisions.get(&(g.id, sk)).copied()
                            != Some(Decision::Discard)
                });
                if has_other_survivor {
                    self.yellow_decisions
                        .insert((g.id, pk.clone()), Decision::Discard);
                }
            }
        }
        self.folder_pairs = data.folder_pairs;
        self.batches = data.batches;
        self.selected_green = (!self.green_groups.is_empty()).then_some(0);
        self.rebuild_filtered_yellow_indices();
        self.selected_left_member = 0;
        self.selected_member = 1;
        self.selected_yellow_left_member = 0;
        self.selected_yellow_member = 1;
        self.selected_folder_pair = (!self.folder_pairs.is_empty()).then_some(0);
        self.folder_preview = None;
        self.folder_downgrade_confirmed = false;
        self.active_crop = None;
        self.file_size_cache.clear();
        self.metadata_cache.clear();
        self.diff_cache = None;
        self.zoom.reset();
    }

    fn in_open_queue(&self, g: &YellowGroup) -> bool {
        match self.yellow_filter {
            None => g.category != YellowCategory::Unrelated,
            Some(f) => g.category == f,
        }
    }

    pub fn rebuild_filtered_yellow_indices(&mut self) {
        self.filtered_yellow_indices = self
            .yellow_groups
            .iter()
            .enumerate()
            .filter(|(_, g)| self.in_open_queue(g))
            .map(|(i, _)| i)
            .collect();
        self.selected_yellow = (!self.filtered_yellow_indices.is_empty()).then_some(0);
        self.selected_yellow_left_member = 0;
        self.selected_yellow_member = 1;
        if let Some(yg) = self.active_yellow_group() {
            let max_idx = yg.members.len().saturating_sub(1);
            self.selected_yellow_member = 1usize.min(max_idx);
        }
    }

    pub fn set_yellow_filter(&mut self, filter: Option<YellowCategory>) {
        self.yellow_filter = filter;
        self.active_crop = None;
        self.zoom.reset();
        self.rebuild_filtered_yellow_indices();
    }

    /// Returns `[NearIdentical, Variant, Similar, Unrelated]` counts across `yellow_groups`.
    #[must_use]
    pub fn yellow_category_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for g in self.yellow_groups.iter() {
            match g.category {
                YellowCategory::NearIdentical => counts[0] += 1,
                YellowCategory::Variant => counts[1] += 1,
                YellowCategory::Similar => counts[2] += 1,
                YellowCategory::Unrelated => counts[3] += 1,
            }
        }
        counts
    }

    /// Returns the currently selected [`YellowGroup`] (resolving through `filtered_yellow_indices`).
    #[must_use]
    pub fn active_yellow_group(&self) -> Option<&YellowGroup> {
        let fi = self.selected_yellow?;
        let gi = *self.filtered_yellow_indices.get(fi)?;
        self.yellow_groups.get(gi)
    }

    /// Returns live `path_key`s marked `Discard` inside Yellow groups only.
    #[must_use]
    pub fn yellow_discard_keys(&self) -> HashSet<String> {
        self.yellow_decisions
            .iter()
            .filter(|&((_, pk), &d)| d == Decision::Discard && !self.disposed_keys.contains(pk))
            .map(|((_, pk), _)| pk.clone())
            .collect()
    }

    /// Like [`Self::yellow_discard_keys`], only for the open queue (`yellow_filter`): an action
    /// never disposes of a file that the queue on screen does not show as marked.
    fn open_queue_discard_keys(&self) -> HashSet<String> {
        let open: HashSet<u64> = self
            .yellow_groups
            .iter()
            .filter(|g| self.in_open_queue(g))
            .map(|g| g.id)
            .collect();
        self.yellow_decisions
            .iter()
            .filter(|&((gid, pk), &d)| {
                d == Decision::Discard && open.contains(gid) && !self.disposed_keys.contains(pk)
            })
            .map(|((_, pk), _)| pk.clone())
            .collect()
    }

    /// Returns `(discard_file_count, discard_bytes)` of the live copies marked in the open queue.
    #[must_use]
    pub fn pending_yellow_discard_counts(&self) -> (u64, u64) {
        let mut files = 0u64;
        let mut bytes = 0u64;
        for pk in self.open_queue_discard_keys() {
            if self.yellow_groups.by_path.contains_key(&pk) {
                files += 1;
                let sz = self.file_size_cache.get(&pk).copied().flatten();
                bytes = bytes.saturating_add(sz.unwrap_or(0));
            }
        }
        (files, bytes)
    }

    #[must_use]
    pub fn discard_keys(&self) -> HashSet<String> {
        self.decisions
            .iter()
            .filter(|&((_, pk), &d)| d == Decision::Discard && !self.disposed_keys.contains(pk))
            .map(|((_, pk), _)| pk.clone())
            .collect()
    }

    /// True if `pk` is currently marked `Discard` in any live Green group.
    #[must_use]
    pub fn is_discarded_in_green(&self, pk: &str) -> bool {
        !self.disposed_keys.contains(pk)
            && self
                .decisions
                .iter()
                .any(|((_, k), &d)| d == Decision::Discard && k == pk)
    }

    /// True if `pk` is currently marked `Discard` in any live Yellow group.
    #[must_use]
    pub fn is_discarded_in_yellow(&self, pk: &str) -> bool {
        !self.disposed_keys.contains(pk)
            && self
                .yellow_decisions
                .iter()
                .any(|((_, k), &d)| d == Decision::Discard && k == pk)
    }

    /// Returns green groups pruned of copies already moved/recycled in non-undone batches so
    /// `actions::plan_actions` never treats an already-disposed file as a surviving copy.
    #[must_use]
    pub fn live_green_groups(&self) -> Vec<GreenGroup> {
        if self.disposed_keys.is_empty() {
            return self.green_groups.clone();
        }
        self.green_groups
            .iter()
            .map(|g| {
                let members = g
                    .members
                    .iter()
                    .filter_map(|m| {
                        let copies: Vec<_> = m
                            .copies
                            .iter()
                            .filter(|c| {
                                !c.paths
                                    .iter()
                                    .all(|p| self.disposed_keys.contains(&path_key(p)))
                            })
                            .cloned()
                            .collect();
                        if copies.is_empty() {
                            None
                        } else {
                            let mut cloned = m.clone();
                            cloned.copies = copies;
                            Some(cloned)
                        }
                    })
                    .collect();
                GreenGroup {
                    id: g.id,
                    kind: g.kind,
                    members,
                }
            })
            .collect()
    }

    /// Returns `(discard_file_count, discard_bytes)` across currently live green copies.
    #[must_use]
    pub fn pending_discard_counts(&self) -> (u64, u64) {
        let discards = self.discard_keys();
        let mut files = 0u64;
        let mut bytes = 0u64;
        for g in &self.green_groups {
            for m in &g.members {
                for c in &m.copies {
                    if c.paths.iter().any(|p| discards.contains(&path_key(p))) {
                        files += 1;
                        bytes = bytes.saturating_add(c.size);
                    }
                }
            }
        }
        (files, bytes)
    }

    pub fn select_green(&mut self, idx: usize) -> bool {
        if idx >= self.green_groups.len() {
            return false;
        }
        self.selected_green = Some(idx);
        let max_idx = self.green_groups[idx]
            .members
            .iter()
            .flat_map(|m| &m.copies)
            .filter(|c| !c.paths.is_empty())
            .count()
            .saturating_sub(1);
        self.selected_left_member = 0;
        self.selected_member = 1usize.min(max_idx);
        self.active_crop = None;
        self.zoom.reset();
        true
    }

    pub fn select_yellow(&mut self, idx: usize) -> bool {
        let Some(&gi) = self.filtered_yellow_indices.get(idx) else {
            return false;
        };
        let Some(g) = self.yellow_groups.get(gi) else {
            return false;
        };
        self.selected_yellow = Some(idx);
        let max_idx = g.members.len().saturating_sub(1);
        self.selected_yellow_left_member = 0;
        self.selected_yellow_member = 1usize.min(max_idx);
        self.active_crop = None;
        self.zoom.reset();
        true
    }

    pub fn step_green(&mut self, delta: isize) -> Option<usize> {
        let len = self.green_groups.len();
        if len == 0 {
            return None;
        }
        let cur = self.selected_green.unwrap_or(0) as isize;
        let next = (cur + delta).clamp(0, len as isize - 1) as usize;
        self.select_green(next);
        Some(next)
    }

    pub fn step_yellow(&mut self, delta: isize) -> Option<usize> {
        let len = self.filtered_yellow_indices.len();
        if len == 0 {
            return None;
        }
        let cur = self.selected_yellow.unwrap_or(0) as isize;
        let next = (cur + delta).clamp(0, len as isize - 1) as usize;
        self.select_yellow(next);
        Some(next)
    }

    /// Sets `Keep` / `Discard` / `Undecided` on member `member_idx` of the active green group.
    ///
    /// Enforces both the disposed-file guard and the *"at least 1 live physical copy survives"*
    /// invariant before persisting to SQLite.
    ///
    /// # Errors
    /// Returns a localized message if the file was already disposed, if discarding it would leave
    /// zero surviving physical copies, or on SQLite persistence failure.
    pub fn set_member_decision(&mut self, member_idx: usize, dec: Decision) -> Result<(), String> {
        let Some(gi) = self.selected_green else {
            return Ok(());
        };
        let Some(g) = self.green_groups.get(gi) else {
            return Ok(());
        };
        let flat = flatten_group_copies(g, self.lang, &self.mtime_cache, &self.metadata_cache);
        let Some(target) = flat.get(member_idx) else {
            return Ok(());
        };
        let gid = g.id;
        let target_key = path_key(&target.path);
        if self.disposed_keys.contains(&target_key) {
            return Err(if self.lang == Lang::PtBr {
                "Arquivo já foi movido/enviado à Lixeira em um lote anterior.".into()
            } else {
                "File was already moved or recycled in an earlier batch.".into()
            });
        }
        if dec == Decision::Discard {
            let would_survive = flat.iter().enumerate().any(|(idx, slot)| {
                if idx == member_idx {
                    false
                } else {
                    let sk = path_key(&slot.path);
                    if self.disposed_keys.contains(&sk) {
                        return false;
                    }
                    let cur = self
                        .decisions
                        .get(&(gid, sk))
                        .copied()
                        .unwrap_or(Decision::Undecided);
                    cur != Decision::Discard
                }
            });
            if !would_survive {
                return Err(if self.lang == Lang::PtBr {
                    "Bloqueado: ao menos 1 cópia física deve sobreviver no grupo.".into()
                } else {
                    "Blocked: at least 1 physical copy must survive in the group.".into()
                });
            }
        }
        let path = target.path.clone();
        if let Some(sess) = &mut self.session {
            sess.set_decision(gid, &path, dec)
                .map_err(|e| e.to_string())?;
        }
        if dec == Decision::Undecided {
            self.decisions.remove(&(gid, target_key));
        } else {
            self.decisions.insert((gid, target_key), dec);
        }
        Ok(())
    }

    pub fn toggle_active_green_reviewed(&mut self) -> Result<bool, String> {
        if let Some(gi) = self.selected_green
            && let Some(sg) = self.stored_greens.get_mut(gi)
        {
            let next = !sg.reviewed;
            let gid = sg.id;
            if let Some(sess) = &mut self.session {
                sess.set_group_reviewed(gid, next)
                    .map_err(|e| e.to_string())?;
            }
            sg.reviewed = next;
            return Ok(true);
        }
        Ok(false)
    }

    /// Sets `Keep` / `Discard` / `Undecided` on member `member_idx` of the active Yellow group.
    ///
    /// Enforces both the disposed-file guard and the *"at least 1 live physical copy survives"*
    /// invariant, and persists under `gid | YELLOW_DECISION_TAG` so Yellow selections never mix
    /// with Green bulk actions.
    ///
    /// # Errors
    /// Returns a localized message if the file was already disposed, if discarding it would leave
    /// zero surviving physical copies, or on SQLite persistence failure.
    pub fn set_yellow_member_decision(
        &mut self,
        member_idx: usize,
        dec: Decision,
    ) -> Result<(), String> {
        let Some(yg) = self.active_yellow_group().cloned() else {
            return Ok(());
        };
        let Some(target) = yg.members.get(member_idx) else {
            return Ok(());
        };
        let gid = yg.id;
        let target_key = path_key(&target.path);
        if self.disposed_keys.contains(&target_key) {
            return Err(if self.lang == Lang::PtBr {
                "Arquivo já foi movido/enviado à Lixeira em um lote anterior.".into()
            } else {
                "File was already moved or recycled in an earlier batch.".into()
            });
        }
        let green_discards = self.discard_keys();
        if dec == Decision::Discard {
            // Check survivor invariant across EVERY Yellow group containing `target_key` (counting
            // both Yellow and Green pending discards) so marking a file for removal in one category
            // can never silently wipe out the last surviving copy in another group.
            for g in self.yellow_groups.with(&target_key) {
                let would_survive = g.members.iter().any(|m| {
                    let sk = path_key(&m.path);
                    if sk == target_key
                        || self.disposed_keys.contains(&sk)
                        || green_discards.contains(&sk)
                    {
                        return false;
                    }
                    let cur = self
                        .yellow_decisions
                        .get(&(g.id, sk))
                        .copied()
                        .unwrap_or(Decision::Undecided);
                    cur != Decision::Discard
                });
                if !would_survive {
                    return Err(if g.id == gid {
                        if self.lang == Lang::PtBr {
                            "Bloqueado: ao menos 1 imagem deve sobreviver no grupo.".into()
                        } else {
                            "Blocked: at least 1 image must survive in the group.".into()
                        }
                    } else if self.lang == Lang::PtBr {
                        format!(
                            "Bloqueado: descartar este arquivo deixaria o grupo #{} sem nenhuma cópia sobrevivente.",
                            g.id
                        )
                    } else {
                        format!(
                            "Blocked: discarding this file would leave group #{} with no surviving copy.",
                            g.id
                        )
                    });
                }
            }
        }

        let prev = self
            .yellow_decisions
            .get(&(gid, target_key.clone()))
            .copied()
            .unwrap_or(Decision::Undecided);
        let mut rows: Vec<(u64, PathBuf, Decision)> = Vec::new();
        match dec {
            Decision::Discard => {
                // Propagate `Discard` to every Yellow group containing this physical path so the
                // user immediately sees it marked for removal in all categories.
                for g in self.yellow_groups.with(&target_key) {
                    if let Some(m) = g.members.iter().find(|m| path_key(&m.path) == target_key) {
                        rows.push((
                            g.id | YELLOW_DECISION_TAG,
                            m.path.clone(),
                            Decision::Discard,
                        ));
                    }
                }
            }
            Decision::Keep => {
                rows.push((
                    gid | YELLOW_DECISION_TAG,
                    target.path.clone(),
                    Decision::Keep,
                ));
                // Clear conflicting `Discard` marks on the same path in other Yellow groups.
                for g in self.yellow_groups.with(&target_key) {
                    if g.id != gid
                        && self
                            .yellow_decisions
                            .get(&(g.id, target_key.clone()))
                            .copied()
                            == Some(Decision::Discard)
                        && let Some(m) = g.members.iter().find(|m| path_key(&m.path) == target_key)
                    {
                        rows.push((
                            g.id | YELLOW_DECISION_TAG,
                            m.path.clone(),
                            Decision::Undecided,
                        ));
                    }
                }
            }
            Decision::Undecided => {
                if prev == Decision::Discard {
                    for g in self.yellow_groups.with(&target_key) {
                        if self
                            .yellow_decisions
                            .get(&(g.id, target_key.clone()))
                            .copied()
                            == Some(Decision::Discard)
                            && let Some(m) =
                                g.members.iter().find(|m| path_key(&m.path) == target_key)
                        {
                            rows.push((
                                g.id | YELLOW_DECISION_TAG,
                                m.path.clone(),
                                Decision::Undecided,
                            ));
                        }
                    }
                } else {
                    rows.push((
                        gid | YELLOW_DECISION_TAG,
                        target.path.clone(),
                        Decision::Undecided,
                    ));
                }
            }
        }

        if let Some(sess) = &mut self.session
            && !rows.is_empty()
        {
            sess.set_decisions_batch(&rows).map_err(|e| e.to_string())?;
        }
        for (tagged_gid, path, d) in rows {
            let g_id = tagged_gid & !YELLOW_DECISION_TAG;
            let pk = path_key(&path);
            if d == Decision::Undecided {
                self.yellow_decisions.remove(&(g_id, pk));
            } else {
                self.yellow_decisions.insert((g_id, pk), d);
            }
        }
        Ok(())
    }

    pub fn toggle_active_yellow_reviewed(&mut self) -> Result<bool, String> {
        let Some(fi) = self.selected_yellow else {
            return Ok(false);
        };
        let Some(&gi) = self.filtered_yellow_indices.get(fi) else {
            return Ok(false);
        };
        let Some(yg) = self.yellow_groups.list.get_mut(gi) else {
            return Ok(false);
        };
        let next = !yg.reviewed;
        let alert_ids: HashSet<u64> = yg.alert_ids.iter().copied().collect();
        if let Some(sess) = &mut self.session {
            for &aid in &alert_ids {
                sess.set_alert_reviewed(aid, next)
                    .map_err(|e| e.to_string())?;
            }
        }
        yg.reviewed = next;
        for al in &mut self.yellow_alerts {
            if alert_ids.contains(&al.id) {
                al.reviewed = next;
            }
        }
        Ok(true)
    }

    /// The live green groups that a bulk command may mark.
    fn bulk_green_groups(&self) -> Vec<GreenGroup> {
        let mut live = self.live_green_groups();
        if self.old_green_rules {
            live.retain(|g| g.kind != GreenGroupKind::Reencoded);
        }
        live
    }

    /// Files already marked `Discard` in the groups that bulk commands skip.
    #[must_use]
    pub fn old_group_discards(&self) -> usize {
        if !self.old_green_rules {
            return 0;
        }
        let old: HashSet<u64> = self
            .green_groups
            .iter()
            .filter(|g| g.kind == GreenGroupKind::Reencoded)
            .map(|g| g.id)
            .collect();
        self.decisions
            .iter()
            .filter(|&((gid, pk), &d)| {
                d == Decision::Discard && old.contains(gid) && !self.disposed_keys.contains(pk)
            })
            .count()
    }

    /// Marks the highest-quality live copy as `Keep` and remaining live copies as `Discard`
    /// across the green groups that a bulk command may mark.
    ///
    /// # Errors
    /// Returns an error if persisting the batch decisions to SQLite fails.
    pub fn auto_select_best(&mut self) -> Result<usize, String> {
        let live = self.bulk_green_groups();
        let rows = session::auto_select(&live, &AutoSelectRule::KeepBestQuality);
        if let Some(sess) = &mut self.session {
            sess.set_decisions_batch(&rows).map_err(|e| e.to_string())?;
        }
        let mut discarded = 0usize;
        for (gid, path, dec) in rows {
            if dec == Decision::Discard {
                discarded += 1;
            }
            self.decisions.insert((gid, path_key(&path)), dec);
        }
        Ok(discarded)
    }

    /// Returns unique live member paths in `yellow_groups` matching `category` that still lack
    /// cached metadata, file size, or mtime (intended to be inspected off the UI thread before
    /// [`Self::apply_yellow_auto_select_best`]).
    #[must_use]
    pub fn uncached_yellow_category_paths(&self, category: YellowCategory) -> Vec<PathBuf> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for g in self.yellow_groups.iter() {
            if g.category != category {
                continue;
            }
            for m in &g.members {
                let pk = path_key(&m.path);
                if self.disposed_keys.contains(&pk) || !seen.insert(pk.clone()) {
                    continue;
                }
                if !self.mtime_cache.contains_key(&pk)
                    || !self.file_size_cache.contains_key(&pk)
                    || !self.metadata_cache.contains_key(&pk)
                {
                    out.push(m.path.clone());
                }
            }
        }
        out
    }

    /// Marks the highest-resolution / lossless / largest live image as `Keep` and remaining live
    /// copies as `Discard` across all Yellow groups in `category` (strictly isolated from Green
    /// decisions under `YELLOW_DECISION_TAG`).
    ///
    /// # Errors
    /// Returns an error if persisting the batch decisions to SQLite fails.
    pub fn apply_yellow_auto_select_best(
        &mut self,
        category: YellowCategory,
    ) -> Result<(usize, usize), String> {
        let mut rows: Vec<(u64, PathBuf, Decision)> = Vec::new();
        let mut kept_keys: HashSet<String> = HashSet::new();
        let mut planned_discards: HashSet<String> = self.yellow_discard_keys();
        let green_discards = self.discard_keys();
        let mut affected_groups = 0usize;
        let mut discarded = 0usize;

        for g in self.yellow_groups.iter() {
            if g.category != category {
                continue;
            }
            let live: Vec<&YellowGroupMember> = g
                .members
                .iter()
                .filter(|m| !self.disposed_keys.contains(&path_key(&m.path)))
                .collect();
            if live.len() < 2 {
                continue;
            }
            let best_idx = live
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let ka = path_key(&a.path);
                    let kb = path_key(&b.path);
                    // Prefer files not already marked Discard in Green/other Yellow groups.
                    let a_alive = !planned_discards.contains(&ka) && !green_discards.contains(&ka);
                    let b_alive = !planned_discards.contains(&kb) && !green_discards.contains(&kb);
                    let ra = yellow_quality_rank(
                        self.metadata_cache.get(&ka).and_then(|o| o.as_ref()),
                        self.file_size_cache
                            .get(&ka)
                            .copied()
                            .flatten()
                            .unwrap_or(0),
                        self.mtime_cache.get(&ka).copied().flatten(),
                    );
                    let rb = yellow_quality_rank(
                        self.metadata_cache.get(&kb).and_then(|o| o.as_ref()),
                        self.file_size_cache
                            .get(&kb)
                            .copied()
                            .flatten()
                            .unwrap_or(0),
                        self.mtime_cache.get(&kb).copied().flatten(),
                    );
                    a_alive
                        .cmp(&b_alive)
                        .then_with(|| ra.cmp(&rb))
                        .then_with(|| kb.cmp(&ka))
                })
                .map_or(0, |(i, _)| i);

            let best_pk = path_key(&live[best_idx].path);
            kept_keys.insert(best_pk.clone());
            planned_discards.remove(&best_pk);
            let tagged_gid = g.id | YELLOW_DECISION_TAG;
            let mut group_disc = 0usize;
            for (i, m) in live.iter().enumerate() {
                let pk = path_key(&m.path);
                let safe_to_discard = i != best_idx
                    && !kept_keys.contains(&pk)
                    && self.yellow_groups.with(&pk).all(|og| {
                        og.members.iter().any(|om| {
                            let sk = path_key(&om.path);
                            sk != pk
                                && !self.disposed_keys.contains(&sk)
                                && !planned_discards.contains(&sk)
                                && !green_discards.contains(&sk)
                        })
                    });
                let dec = if safe_to_discard {
                    group_disc += 1;
                    planned_discards.insert(pk.clone());
                    Decision::Discard
                } else {
                    kept_keys.insert(pk.clone());
                    Decision::Keep
                };
                rows.push((tagged_gid, m.path.clone(), dec));
                if dec == Decision::Discard {
                    // Propagate `Discard` to any other Yellow group sharing `pk` so the user
                    // sees it marked consistently everywhere.
                    for og in self.yellow_groups.with(&pk) {
                        if og.id != g.id
                            && let Some(om) = og.members.iter().find(|om| path_key(&om.path) == pk)
                        {
                            rows.push((
                                og.id | YELLOW_DECISION_TAG,
                                om.path.clone(),
                                Decision::Discard,
                            ));
                        }
                    }
                }
            }
            if group_disc > 0 {
                affected_groups += 1;
                discarded += group_disc;
            }
        }
        // Clear an older `Discard` of a kept file in other groups, as a manual `Keep` does. These
        // rows come first, so the choices above win.
        let mut all_rows: Vec<(u64, PathBuf, Decision)> = Vec::new();
        for g in self.yellow_groups.iter() {
            for m in &g.members {
                let pk = path_key(&m.path);
                if kept_keys.contains(&pk)
                    && self.yellow_decisions.get(&(g.id, pk)) == Some(&Decision::Discard)
                {
                    all_rows.push((
                        g.id | YELLOW_DECISION_TAG,
                        m.path.clone(),
                        Decision::Undecided,
                    ));
                }
            }
        }
        all_rows.append(&mut rows);

        if let Some(sess) = &mut self.session {
            sess.set_decisions_batch(&all_rows)
                .map_err(|e| e.to_string())?;
        }
        for (tagged_gid, path, dec) in all_rows {
            let key = (tagged_gid & !YELLOW_DECISION_TAG, path_key(&path));
            if dec == Decision::Undecided {
                self.yellow_decisions.remove(&key);
            } else {
                self.yellow_decisions.insert(key, dec);
            }
        }
        Ok((affected_groups, discarded))
    }

    /// Clears all pending Green `Keep`/`Discard` decisions in memory and SQLite.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
    pub fn clear_green_decisions(&mut self) -> Result<usize, String> {
        let mut rows: Vec<(u64, PathBuf, Decision)> = Vec::new();
        for g in &self.green_groups {
            for m in &g.members {
                for c in &m.copies {
                    for p in &c.paths {
                        let pk = path_key(p);
                        if self.decisions.contains_key(&(g.id, pk)) {
                            rows.push((g.id, p.clone(), Decision::Undecided));
                        }
                    }
                }
            }
        }
        let cleared = self.decisions.len();
        if let Some(sess) = &mut self.session
            && !rows.is_empty()
        {
            sess.set_decisions_batch(&rows).map_err(|e| e.to_string())?;
        }
        self.decisions.clear();
        Ok(cleared)
    }

    /// Clears pending Yellow `Keep`/`Discard` decisions (scoped to `category` when `Some`, or all
    /// Yellow decisions when `None`) without touching Green decisions.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
    pub fn clear_yellow_decisions(
        &mut self,
        category: Option<YellowCategory>,
    ) -> Result<usize, String> {
        let target_gids: HashSet<u64> = self
            .yellow_groups
            .iter()
            .filter(|g| category.is_none_or(|c| g.category == c))
            .map(|g| g.id)
            .collect();
        let mut rows: Vec<(u64, PathBuf, Decision)> = Vec::new();
        let mut cleared_discards: HashSet<String> = HashSet::new();
        for g in self.yellow_groups.iter() {
            if !target_gids.contains(&g.id) {
                continue;
            }
            for m in &g.members {
                let pk = path_key(&m.path);
                if let Some(&prev) = self.yellow_decisions.get(&(g.id, pk.clone())) {
                    if prev == Decision::Discard {
                        cleared_discards.insert(pk);
                    }
                    rows.push((
                        g.id | YELLOW_DECISION_TAG,
                        m.path.clone(),
                        Decision::Undecided,
                    ));
                }
            }
        }
        // Also clear synced `Discard` marks for those paths in other Yellow groups.
        if !cleared_discards.is_empty() {
            for g in self.yellow_groups.iter() {
                if target_gids.contains(&g.id) {
                    continue;
                }
                for m in &g.members {
                    let pk = path_key(&m.path);
                    if cleared_discards.contains(&pk)
                        && self.yellow_decisions.get(&(g.id, pk)).copied()
                            == Some(Decision::Discard)
                    {
                        rows.push((
                            g.id | YELLOW_DECISION_TAG,
                            m.path.clone(),
                            Decision::Undecided,
                        ));
                    }
                }
            }
        }
        let before = self.yellow_decisions.len();
        if let Some(sess) = &mut self.session
            && !rows.is_empty()
        {
            sess.set_decisions_batch(&rows).map_err(|e| e.to_string())?;
        }
        for (tagged_gid, path, _) in rows {
            let gid = tagged_gid & !YELLOW_DECISION_TAG;
            self.yellow_decisions.remove(&(gid, path_key(&path)));
        }
        Ok(before.saturating_sub(self.yellow_decisions.len()))
    }

    pub fn select_folder_pair(&mut self, idx: usize) -> bool {
        if idx >= self.folder_pairs.len() {
            return false;
        }
        self.selected_folder_pair = Some(idx);
        self.recompute_folder_preview();
        true
    }

    pub fn set_folder_keep_a(&mut self, keep_a: bool) {
        self.folder_keep_a = keep_a;
        self.recompute_folder_preview();
    }

    pub fn recompute_folder_preview(&mut self) -> Option<&FolderRulePreview> {
        self.folder_downgrade_confirmed = false;
        let idx = self.selected_folder_pair?;
        let fp = self.folder_pairs.get(idx)?.clone();
        let (keep, disc) = if self.folder_keep_a {
            (&fp.folder_a, &fp.folder_b)
        } else {
            (&fp.folder_b, &fp.folder_a)
        };
        let live = self.bulk_green_groups();
        let prev = session::preview_folder_rule(&live, keep, disc);
        self.folder_preview = Some(prev);
        self.folder_preview.as_ref()
    }

    pub fn confirm_folder_downgrade(&mut self) {
        self.folder_downgrade_confirmed = true;
    }

    /// Applies the active Folder A x Folder B rule into review decisions.
    ///
    /// # Errors
    /// Returns an error if no preview is active or if quality downgrades were not confirmed.
    pub fn apply_folder_rule(&mut self) -> Result<usize, String> {
        let Some(prev) = self.folder_preview.clone() else {
            return Err("No folder rule preview active.".into());
        };
        if !prev.downgrades.is_empty() && !self.folder_downgrade_confirmed {
            return Err(if self.lang == Lang::PtBr {
                "Confirme o rebaixamento de qualidade antes de aplicar.".into()
            } else {
                "Confirm quality downgrade before applying.".into()
            });
        }
        let mut batch = Vec::new();
        for item in &prev.items {
            batch.push((item.group_id, item.kept_path.clone(), Decision::Keep));
            for dp in &item.discard_paths {
                batch.push((item.group_id, dp.clone(), Decision::Discard));
            }
        }
        if let Some(sess) = &mut self.session {
            sess.set_decisions_batch(&batch)
                .map_err(|e| e.to_string())?;
        }
        let mut n = 0usize;
        for (gid, path, dec) in batch {
            if dec == Decision::Discard {
                n += 1;
            }
            self.decisions.insert((gid, path_key(&path)), dec);
        }
        self.folder_downgrade_confirmed = false;
        Ok(n)
    }

    /// Validates and builds an [`ActionPlan`] from current live decisions without touching disk.
    ///
    /// # Errors
    /// Returns an error when no files are marked for disposal or planning violates invariants.
    pub fn prepare_action_plan(&self, action: ActionKind) -> Result<ActionPlan, String> {
        let discards = self.discard_keys();
        if discards.is_empty() {
            return Err(if self.lang == Lang::PtBr {
                "Nenhum arquivo marcado para descarte.".into()
            } else {
                "No files marked for disposal.".into()
            });
        }
        let live_groups = self.live_green_groups();
        actions::plan_actions(&live_groups, &discards, &self.roots, action)
            .map_err(|e| format!("Refused: {e}"))
    }

    /// Validates and builds an [`ActionPlan`] from the decisions marked in the open Yellow queue
    /// (completely isolated from Green bulk actions).
    ///
    /// # Errors
    /// Returns an error when no Yellow files are marked for disposal or planning violates invariants.
    pub fn prepare_yellow_action_plan(&self, action: ActionKind) -> Result<ActionPlan, String> {
        let discards = self.open_queue_discard_keys();
        if discards.is_empty() {
            return Err(if self.lang == Lang::PtBr {
                "Nenhum arquivo marcado para descarte nesta fila.".into()
            } else {
                "No files marked for disposal in this queue.".into()
            });
        }
        // The other groups lose nothing, and on a large library reading their file sizes takes long.
        let affected: BTreeSet<u32> = discards
            .iter()
            .filter_map(|pk| self.yellow_groups.by_path.get(pk))
            .flatten()
            .copied()
            .collect();
        let mut live_groups = Vec::new();
        for gi in affected {
            let g = &self.yellow_groups[gi as usize];
            let mut copies = Vec::new();
            for m in &g.members {
                let pk = path_key(&m.path);
                if self.disposed_keys.contains(&pk) {
                    continue;
                }
                let hash = parse_hex::<32>(&m.content_hash_hex).unwrap_or([0; 32]);
                let size = self
                    .file_size_cache
                    .get(&pk)
                    .copied()
                    .flatten()
                    .or_else(|| std::fs::metadata(&m.path).ok().map(|md| md.len()))
                    .unwrap_or(0);
                copies.push(YellowActionCopy {
                    content_hash: hash,
                    path: m.path.clone(),
                    size,
                });
            }
            // Also with one live copy left: planning then refuses to dispose of the last one.
            if !copies.is_empty() {
                live_groups.push(YellowActionGroup {
                    id: g.id | YELLOW_DECISION_TAG,
                    copies,
                });
            }
        }
        actions::plan_reviewed_yellow_actions(&live_groups, &discards, &self.roots, action)
            .map_err(|e| format!("Refused: {e}"))
    }

    /// Applies an [`ExecutionOutcome`] produced by [`actions::execute_plan`] to workspace state,
    /// SQLite history, and preview caches.
    ///
    /// # Errors
    /// Returns a persistence warning if SQLite failed to record the batch or decision updates
    /// (in-memory state is still updated so survivor guards stay accurate).
    pub fn apply_action_outcome(&mut self, outcome: &ExecutionOutcome) -> Result<(), String> {
        let mut persist_err: Option<String> = None;
        if let Some(sess) = &mut self.session {
            if let Err(e) = sess.record_batch(outcome) {
                persist_err = Some(format!("SQLite batch record error: {e}"));
            }
            if let Ok(bs) = sess.batches() {
                self.batches = bs;
            }
        } else {
            self.batches.insert(
                0,
                SessionBatch {
                    batch_id: outcome.manifest.batch_id.clone(),
                    created_at: outcome.manifest.created_unix_secs,
                    action: outcome.manifest.action.clone(),
                    manifest_path: outcome.manifest_path.clone(),
                    applied_count: outcome.summary.applied,
                    bytes_freed: outcome.summary.bytes_freed,
                    undone: false,
                },
            );
        }
        for entry in &outcome.manifest.entries {
            if matches!(entry.status, EntryStatus::Moved | EntryStatus::Recycled) {
                let pk = path_key(&entry.src);
                self.disposed_keys.insert(pk.clone());
                // A Yellow mark is repeated in every group with the file: one left behind would
                // come back with the file on undo.
                let mut rows = vec![(entry.group_id, entry.src.clone(), Decision::Undecided)];
                self.yellow_decisions.retain(|(gid, k), _| {
                    if *k == pk {
                        rows.push((
                            gid | YELLOW_DECISION_TAG,
                            entry.src.clone(),
                            Decision::Undecided,
                        ));
                    }
                    *k != pk
                });
                self.decisions.remove(&(entry.group_id, pk));
                self.lru.remove(&entry.src);
                if let Some(sess) = &mut self.session
                    && let Err(e) = sess.set_decisions_batch(&rows)
                    && persist_err.is_none()
                {
                    persist_err = Some(format!("SQLite decision update error: {e}"));
                }
            }
        }
        self.diff_cache = None;
        self.folder_downgrade_confirmed = false;
        if let Some(err) = persist_err {
            return Err(err);
        }
        Ok(())
    }

    /// Plans and executes a safe green-only batch action through `backend`, updating `disposed_keys`,
    /// clearing applied decisions, and recording the batch in SQLite.
    ///
    /// # Errors
    /// Returns an error when no files are marked for disposal, planning violates safety invariants,
    /// or pre-flight checks fail.
    pub fn execute_action<B: ActionBackend>(
        &mut self,
        backend: &B,
        action: ActionKind,
        write_manifest: bool,
    ) -> Result<ExecutionOutcome, String> {
        let plan = self.prepare_action_plan(action)?;
        let manifest_dir = write_manifest.then(|| self.manifests_dir());
        let outcome = actions::execute_plan(backend, &plan, manifest_dir.as_deref())
            .map_err(|e| format!("Pre-flight failed: {e}"))?;
        let _ = self.apply_action_outcome(&outcome);
        Ok(outcome)
    }

    /// Resolves the on-disk manifest path for `batch_id`.
    ///
    /// # Errors
    /// If the batch or its manifest path cannot be found.
    pub fn batch_manifest_path(&self, batch_id: &str) -> Result<PathBuf, String> {
        let batch = self
            .batches
            .iter()
            .find(|b| b.batch_id == batch_id)
            .ok_or_else(|| format!("batch {batch_id} not found"))?;
        batch
            .manifest_path
            .clone()
            .ok_or_else(|| format!("batch {batch_id} has no manifest path"))
    }

    /// Applies an already-executed [`UndoOutcome`] and restored path keys to workspace state and
    /// SQLite history.
    ///
    /// # Errors
    /// Returns an error if SQLite fails to mark the batch undone.
    pub fn apply_undo_outcome(
        &mut self,
        batch_id: &str,
        undo: &UndoOutcome,
        restored_keys: &[String],
    ) -> Result<(), String> {
        for pk in restored_keys {
            self.disposed_keys.remove(pk);
        }
        self.folder_downgrade_confirmed = false;
        if undo.failed == 0 {
            if let Some(sess) = &mut self.session {
                sess.mark_batch_undone(batch_id)
                    .map_err(|e| format!("SQLite undo update error: {e}"))?;
                if let Ok(bs) = sess.batches() {
                    self.batches = bs;
                }
            } else if let Some(b) = self.batches.iter_mut().find(|b| b.batch_id == batch_id) {
                b.undone = true;
            }
        }
        Ok(())
    }

    /// Undoes a previously applied batch from an already-loaded [`BatchManifest`], removing
    /// restored paths from `disposed_keys` and marking the batch undone when `failed == 0`.
    pub fn undo_batch_from_manifest<B: ActionBackend>(
        &mut self,
        backend: &B,
        batch_id: &str,
        manifest: &BatchManifest,
    ) -> UndoOutcome {
        let undo = actions::undo_manifest(backend, manifest);
        let mut restored_keys = Vec::new();
        if undo.restored > 0 {
            for e in &manifest.entries {
                if e.status == EntryStatus::Moved
                    && backend.verify_file_hash(&e.src).ok().flatten().is_some()
                {
                    restored_keys.push(path_key(&e.src));
                }
            }
        }
        let _ = self.apply_undo_outcome(batch_id, &undo, &restored_keys);
        undo
    }

    /// Reads the manifest for `batch_id` from disk and runs [`Self::undo_batch_from_manifest`].
    ///
    /// # Errors
    /// If the batch or its manifest cannot be found or parsed.
    pub fn undo_batch<B: ActionBackend>(
        &mut self,
        backend: &B,
        batch_id: &str,
    ) -> Result<UndoOutcome, String> {
        let mpath = self.batch_manifest_path(batch_id)?;
        let manifest = actions::read_manifest(&mpath).map_err(|e| e.to_string())?;
        Ok(self.undo_batch_from_manifest(backend, batch_id, &manifest))
    }

    /// Records an on-demand [`CropMatch`] for `alert_id` in workspace state and SQLite.
    ///
    /// # Errors
    /// Returns an error if persisting the crop to SQLite fails.
    pub fn record_alert_crop(&mut self, alert_id: u64, crop: CropMatch) -> Result<(), String> {
        self.active_crop = Some(crop);
        if let Some(sess) = &mut self.session {
            sess.update_alert_crop(alert_id, &crop)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Counts live unreviewed borderline `Variant` alerts (no pixel
    /// alignment) eligible for one-click AI refinement alongside `Similar`.
    #[must_use]
    pub fn borderline_variant_count(&self) -> usize {
        self.yellow_alerts
            .iter()
            .filter(|al| {
                al.is_borderline_geom_variant()
                    && !self.disposed_keys.contains(&path_key(&al.rep_a))
                    && !self.disposed_keys.contains(&path_key(&al.rep_b))
            })
            .count()
    }

    /// Collects unreviewed live Yellow alerts in `category` ready for off-thread local VLM review.
    ///
    /// When `category == YellowCategory::Similar`, also includes borderline `Variant`
    /// alerts (no pixel alignment, e.g. shared frames, watermarks or static room backgrounds) so
    /// one click cleans both queues. Strong geometric matches come last: they are the most likely
    /// to be right already, so a run stopped early has done the more useful part.
    ///
    /// Returns `(alert_id, hash_a_hex, hash_b_hex, rep_a, rep_b, mode)` tuples, skipping alerts
    /// that already carry a persisted `ai_reason` so cancelled runs resume cleanly.
    #[must_use]
    pub fn collect_ai_review_targets(
        &self,
        category: YellowCategory,
    ) -> Vec<(u64, String, String, PathBuf, PathBuf, crate::ai::AiPairMode)> {
        let mut out = Vec::new();
        let (last, first): (Vec<_>, Vec<_>) = self
            .yellow_alerts
            .iter()
            .partition(|al| al.is_strong_geom_only_variant());
        for al in first.into_iter().chain(last) {
            let matches_cat = al.category() == category
                || (category == YellowCategory::Similar && al.is_borderline_geom_variant());
            if !matches_cat || al.ai_reason.is_some() {
                continue;
            }
            if self.disposed_keys.contains(&path_key(&al.rep_a))
                || self.disposed_keys.contains(&path_key(&al.rep_b))
            {
                continue;
            }
            let mode = if al.base_category() == YellowCategory::Similar {
                crate::ai::AiPairMode::SimilarSemantic
            } else if al.is_borderline_geom_variant() {
                crate::ai::AiPairMode::BorderlineVariant
            } else {
                crate::ai::AiPairMode::AlignedExplain
            };
            out.push((
                al.id,
                al.hash_a_hex.clone(),
                al.hash_b_hex.clone(),
                al.rep_a.clone(),
                al.rep_b.clone(),
                mode,
            ));
        }
        out
    }

    /// Applies one local-VLM [`crate::ai::AiVerdict`] to `alert_id` in memory and SQLite.
    ///
    /// Returns `Ok(true)` if the alert's effective [`YellowCategory`] changed.
    ///
    /// # Errors
    /// Returns an error if persisting the verdict to SQLite fails.
    pub fn apply_ai_verdict(
        &mut self,
        alert_id: u64,
        verdict: &crate::ai::AiVerdict,
    ) -> Result<bool, String> {
        let Some(al) = self.yellow_alerts.iter_mut().find(|a| a.id == alert_id) else {
            return Ok(false);
        };
        let prev_cat = al.category();
        al.ai_class = Some(verdict.class.label().to_owned());
        al.ai_confidence = Some(verdict.confidence);
        al.ai_reason = Some(verdict.reason.clone());
        al.ai_model = Some(verdict.model.clone());
        let changed = al.category() != prev_cat;
        if let Some(sess) = &mut self.session {
            sess.update_alert_ai_verdict(alert_id, verdict)
                .map_err(|e| e.to_string())?;
        }
        Ok(changed)
    }

    /// Where the VLM-reviewed alerts among `ids` ended up: `[Unrelated, Variant, Similar]`. Counts the
    /// effective category, as the tabs do, because the app does not follow every VLM answer.
    #[must_use]
    pub fn ai_outcome_counts(&self, ids: &HashSet<u64>) -> [usize; 3] {
        let mut counts = [0; 3];
        for al in &self.yellow_alerts {
            if al.ai_reason.is_some() && ids.contains(&al.id) {
                match al.category() {
                    YellowCategory::Unrelated => counts[0] += 1,
                    YellowCategory::Variant => counts[1] += 1,
                    YellowCategory::Similar => counts[2] += 1,
                    YellowCategory::NearIdentical => {}
                }
            }
        }
        counts
    }

    /// Rebuilds [`Self::yellow_groups`] after AI re-classification while preserving every
    /// pending `Keep`/`Discard` decision mapped by physical `path_key`.
    pub fn rebuild_yellow_groups_preserving_decisions(&mut self) {
        let discard_pks = self.yellow_discard_keys();
        let keep_pks: HashSet<String> = self
            .yellow_decisions
            .iter()
            .filter(|&(_, &d)| d == Decision::Keep)
            .map(|((_, pk), _)| pk.clone())
            .collect();
        self.yellow_groups = YellowGroups::new(&self.yellow_alerts);
        let mut rebuilt = HashMap::new();
        for g in self.yellow_groups.iter() {
            for m in &g.members {
                let pk = path_key(&m.path);
                if discard_pks.contains(&pk) {
                    rebuilt.insert((g.id, pk), Decision::Discard);
                } else if keep_pks.contains(&pk) {
                    rebuilt.insert((g.id, pk), Decision::Keep);
                }
            }
        }
        self.yellow_decisions = rebuilt;
        self.rebuild_filtered_yellow_indices();
    }

    /// Returns `(alert_id, left_path, right_path, orient)` for the currently selected Yellow pair.
    #[must_use]
    pub fn active_yellow_crop_pair(&self) -> Option<(u64, PathBuf, PathBuf, u8)> {
        let g = self.active_yellow_group()?;
        let max_idx = g.members.len().saturating_sub(1);
        let lidx = self.selected_yellow_left_member.min(max_idx);
        let ridx = self.selected_yellow_member.min(max_idx);
        let left = g.members.get(lidx)?;
        let right = g.members.get(ridx).or_else(|| g.members.get(1))?;
        let alert_id = right
            .alert_id
            .or(left.alert_id)
            .or_else(|| g.alert_ids.first().copied())
            .unwrap_or(0);
        let orient =
            if lidx == 0 && right.orient != 0 && right.cell_err.is_some_and(|ce| ce <= 0.08) {
                right.orient
            } else {
                0
            };
        Some((alert_id, left.path.clone(), right.path.clone(), orient))
    }

    /// Runs on-demand FFT/NCC crop registration on the currently selected yellow alert pair.
    ///
    /// # Errors
    /// If no yellow alert is selected or its preview images cannot be loaded.
    pub fn check_crop_active_alert(&mut self) -> Result<Option<CropMatch>, String> {
        let (alert_id, rep_a, rep_b, orient) =
            self.active_yellow_crop_pair().ok_or("no alert selected")?;
        let (Some(img_a), Some(img_b)) =
            (self.lru.get_or_load(&rep_a), self.lru.get_or_load(&rep_b))
        else {
            return Err("could not load alert images".into());
        };
        let b_rot = verify::orient_rgba(&img_b, orient);
        let a_larger = u64::from(img_a.width) * u64::from(img_a.height)
            >= u64::from(b_rot.width) * u64::from(b_rot.height);
        let crop = verify::register_crop(&img_a, &b_rot, true, a_larger);
        if let Some(c) = crop
            && alert_id > 0
        {
            self.record_alert_crop(alert_id, c)?;
        }
        Ok(crop)
    }

    /// Returns flattened copy slots for the currently selected green group.
    #[must_use]
    pub fn flatten_active_group_copies(&self) -> Vec<FlatCopySlot> {
        let Some(gi) = self.selected_green else {
            return Vec::new();
        };
        let Some(g) = self.green_groups.get(gi) else {
            return Vec::new();
        };
        flatten_group_copies(g, self.lang, &self.mtime_cache, &self.metadata_cache)
    }

    /// Returns flattened copy slots for the currently selected Yellow group (matching Green's
    /// member-list layout with file sizes, mtime, EXIF capture dates, and `[EXIF·ICC·XMP]` tags).
    #[must_use]
    pub fn flatten_active_yellow_copies(&self) -> Vec<FlatCopySlot> {
        let Some(g) = self.active_yellow_group() else {
            return Vec::new();
        };
        flatten_yellow_group_copies(
            g,
            self.lang,
            &self.mtime_cache,
            &self.file_size_cache,
            &self.metadata_cache,
        )
    }

    /// Computes active pair metadata plus any paths whose `mtime`, file size, or copy metadata
    /// (`EXIF`/`ICC`/`XMP`) is not yet cached.
    #[must_use]
    pub fn active_pair_info(&self, is_green_tab: bool) -> Option<(ActivePairInfo, Vec<PathBuf>)> {
        if is_green_tab {
            let g = self.green_groups.get(self.selected_green?)?;
            let flat = flatten_group_copies(g, self.lang, &self.mtime_cache, &self.metadata_cache);
            let uncached_mtimes: Vec<PathBuf> = flat
                .iter()
                .filter(|slot| {
                    let k = path_key(&slot.path);
                    !self.mtime_cache.contains_key(&k) || !self.metadata_cache.contains_key(&k)
                })
                .map(|slot| slot.path.clone())
                .collect();
            let max_idx = flat.len().saturating_sub(1);
            let lidx = self.selected_left_member.min(max_idx);
            let ridx = self.selected_member.min(max_idx);
            let left = flat.get(lidx)?;
            let right = flat.get(ridx).or_else(|| flat.get(1)).unwrap_or(left);
            Some((
                ActivePairInfo {
                    left_path: left.path.clone(),
                    right_path: right.path.clone(),
                    left_caption: format!("{} — {}", left.path.display(), left.meta),
                    right_caption: format!("{} — {}", right.path.display(), right.meta),
                    reason: if right.reason.is_empty() {
                        left.reason.clone()
                    } else {
                        right.reason.clone()
                    },
                    orient: 0,
                },
                uncached_mtimes,
            ))
        } else {
            let g = self.active_yellow_group()?;
            let flat = flatten_yellow_group_copies(
                g,
                self.lang,
                &self.mtime_cache,
                &self.file_size_cache,
                &self.metadata_cache,
            );
            let uncached_paths: Vec<PathBuf> = flat
                .iter()
                .filter(|slot| {
                    let k = path_key(&slot.path);
                    !self.mtime_cache.contains_key(&k)
                        || !self.file_size_cache.contains_key(&k)
                        || !self.metadata_cache.contains_key(&k)
                })
                .map(|slot| slot.path.clone())
                .collect();
            let max_idx = flat.len().saturating_sub(1);
            let lidx = self.selected_yellow_left_member.min(max_idx);
            let ridx = self.selected_yellow_member.min(max_idx);
            let left = flat.get(lidx)?;
            let right = flat.get(ridx).or_else(|| flat.get(1)).unwrap_or(left);
            let orient = if lidx == 0 {
                g.members.get(ridx).map_or(0, |m| {
                    if m.orient != 0 && m.cell_err.is_some_and(|ce| ce <= 0.08) {
                        m.orient
                    } else {
                        0
                    }
                })
            } else {
                0
            };
            let left_cap = if left.meta.is_empty() {
                left.path.display().to_string()
            } else {
                format!("{} — {}", left.path.display(), left.meta)
            };
            let right_cap = if right.meta.is_empty() {
                right.path.display().to_string()
            } else {
                format!("{} — {}", right.path.display(), right.meta)
            };
            Some((
                ActivePairInfo {
                    left_path: left.path.clone(),
                    right_path: right.path.clone(),
                    left_caption: left_cap,
                    right_caption: right_cap,
                    reason: if right.reason.is_empty() {
                        left.reason.clone()
                    } else {
                        right.reason.clone()
                    },
                    orient,
                },
                uncached_paths,
            ))
        }
    }

    /// Collects neighbor preview paths (`+1`, `-1`) for silent background prefetching.
    #[must_use]
    pub fn collect_neighbor_prefetch(&self, is_green_tab: bool) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if is_green_tab {
            if let Some(gi) = self.selected_green {
                for offset in [1isize, -1] {
                    let Some(ni) = gi.checked_add_signed(offset) else {
                        continue;
                    };
                    if let Some(g) = self.green_groups.get(ni) {
                        let mut paths = g
                            .members
                            .iter()
                            .flat_map(|m| &m.copies)
                            .filter_map(|c| c.paths.first());
                        if let Some(p0) = paths.next() {
                            out.push(p0.clone());
                        }
                        if let Some(p1) = paths.next() {
                            out.push(p1.clone());
                        }
                    }
                }
            }
        } else if let Some(fi) = self.selected_yellow {
            for offset in [1isize, -1] {
                let Some(ni) = fi.checked_add_signed(offset) else {
                    continue;
                };
                if let Some(&gi) = self.filtered_yellow_indices.get(ni)
                    && let Some(g) = self.yellow_groups.get(gi)
                {
                    if let Some(m0) = g.members.first() {
                        out.push(m0.path.clone());
                    }
                    if let Some(m1) = g.members.get(1) {
                        out.push(m1.path.clone());
                    }
                }
            }
        }
        out
    }
}

/// Groups pairwise [`StoredYellowAlert`]s into deterministic, non-chaining multi-image star groups
/// per [`YellowCategory`] so artwork variant families (e.g. `v1`, `v2`, `v3`, `v4`) appear as one
/// multi-copy group while guaranteeing zero alerts are lost. An image can be in more than one group.
#[must_use]
pub fn build_yellow_groups(alerts: &[StoredYellowAlert]) -> Vec<YellowGroup> {
    let mut groups: Vec<YellowGroup> = Vec::new();

    // Cluster within each YellowCategory so NearIdentical, Variant, Similar, and AI-filtered
    // Unrelated stay cleanly separated for filtering and review.
    let mut queues: [Vec<&StoredYellowAlert>; 4] = Default::default();
    for al in alerts {
        if al.hash_a_hex != al.hash_b_hex {
            queues[al.category() as usize].push(al);
        }
    }
    // Strongest first: the order of the members of a group.
    for queue in &mut queues {
        let cos = |al: &StoredYellowAlert| al.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
        queue.sort_by(|a, b| cos(b).total_cmp(&cos(a)));
    }
    for (cat, queue) in [
        YellowCategory::NearIdentical,
        YellowCategory::Variant,
        YellowCategory::Similar,
        YellowCategory::Unrelated,
    ]
    .into_iter()
    .zip(&queues)
    {
        let ids = sets::number(queue.iter().flat_map(|al| {
            [
                (al.hash_a_hex.as_str(), al.rep_a.as_path()),
                (al.hash_b_hex.as_str(), al.rep_b.as_path()),
            ]
        }));
        let pairs: Vec<(u32, u32)> = queue
            .iter()
            .map(|al| (ids[al.hash_a_hex.as_str()], ids[al.hash_b_hex.as_str()]))
            .collect();
        for star in sets::stars(ids.len(), &pairs, true) {
            let ends = |e: u32| {
                let al = queue[e as usize];
                let a = (&al.hash_a_hex, &al.rep_a);
                let b = (&al.hash_b_hex, &al.rep_b);
                if pairs[e as usize].0 == star.anchor {
                    (a, b, al)
                } else {
                    (b, a, al)
                }
            };
            let (anchor, _, _) = ends(star.edges[0]);
            let mut members = vec![YellowGroupMember {
                content_hash_hex: anchor.0.clone(),
                path: anchor.1.clone(),
                alert_id: None,
                category: cat,
                orient: 0,
                reasons: Vec::new(),
                sscd_cosine: None,
                cell_err: None,
                cell_bias: None,
            }];
            for &e in &star.edges {
                let (_, (hash, path), al) = ends(e);
                let mut reasons = Vec::with_capacity(al.reasons.len() + 1);
                if let Some(ai_r) = &al.ai_reason
                    && !ai_r.is_empty()
                {
                    let pct = (al.ai_confidence.unwrap_or(0.0) * 100.0).round() as u32;
                    reasons.push(format!("[AI {pct}%] {ai_r}"));
                }
                reasons.extend(al.reasons.iter().cloned());
                members.push(YellowGroupMember {
                    content_hash_hex: hash.clone(),
                    path: path.clone(),
                    alert_id: Some(al.id),
                    category: cat,
                    orient: al.orient,
                    reasons,
                    sscd_cosine: al.sscd_cosine,
                    cell_err: al.cell_err,
                    cell_bias: al.cell_bias,
                });
            }
            let shown: Vec<&StoredYellowAlert> = star
                .edges
                .iter()
                .chain(&star.inner)
                .map(|&e| queue[e as usize])
                .collect();
            groups.push(YellowGroup {
                id: 0,
                category: cat,
                alert_ids: shown.iter().map(|al| al.id).collect(),
                members,
                reviewed: shown.iter().all(|al| al.reviewed),
            });
        }
    }

    groups.sort_by(|a, b| {
        let best_cos = |g: &YellowGroup| {
            g.members
                .iter()
                .filter_map(|m| m.sscd_cosine)
                .fold(f32::NEG_INFINITY, f32::max)
        };
        let best_err = |g: &YellowGroup| {
            g.members
                .iter()
                .filter_map(|m| m.cell_err)
                .fold(f32::INFINITY, f32::min)
        };
        a.category
            .cmp(&b.category)
            .then_with(|| {
                if a.category == YellowCategory::NearIdentical {
                    best_err(a).total_cmp(&best_err(b))
                } else {
                    best_cos(b).total_cmp(&best_cos(a))
                }
            })
            .then_with(|| b.members.len().cmp(&a.members.len()))
            .then_with(|| {
                let pa = a
                    .members
                    .first()
                    .map_or_else(String::new, |m| path_key(&m.path));
                let pb = b
                    .members
                    .first()
                    .map_or_else(String::new, |m| path_key(&m.path));
                pa.cmp(&pb)
            })
    });
    for (i, g) in groups.iter_mut().enumerate() {
        g.id = (i + 1) as u64;
    }
    groups
}

/// Quality ranking tuple for Yellow `Auto: keep best` (higher is better):
/// 1. Pixel area (`width * height`) — keeps higher resolution.
/// 2. Lossless container tier (`PNG`/`BMP`/`TIFF` > `WebP`/`AVIF`/`HEIF`/`GIF` > `JPEG`).
/// 3. File size in bytes — keeps larger / less compressed copy.
/// 4. Oldest modification time (`u64::MAX - mtime`) — keeps original on equal quality.
#[must_use]
pub fn yellow_quality_rank(
    meta: Option<&CopyMetadata>,
    size: u64,
    mtime: Option<u64>,
) -> (u64, u8, u64, u64) {
    let pixels = meta.map_or(0, |cm| u64::from(cm.width) * u64::from(cm.height));
    let fmt_tier = match meta.and_then(|cm| cm.format_label) {
        Some("png" | "bmp" | "tiff") => 2,
        Some("webp" | "avif" | "heif" | "gif") => 1,
        _ => 0,
    };
    let oldest = mtime.map_or(0, |t| u64::MAX - t);
    (pixels, fmt_tier, size, oldest)
}

/// Flattens a [`YellowGroup`]'s members into [`FlatCopySlot`]s with cached file size, mtime,
/// EXIF capture date, `[EXIF·ICC·XMP]` tags, and localized category labels.
#[must_use]
pub fn flatten_yellow_group_copies(
    g: &YellowGroup,
    lang: Lang,
    mtime_cache: &HashMap<String, Option<u64>>,
    file_size_cache: &HashMap<String, Option<u64>>,
    metadata_cache: &HashMap<String, Option<CopyMetadata>>,
) -> Vec<FlatCopySlot> {
    let labels = i18n::labels(lang);
    let cat_lbl = match g.category {
        YellowCategory::NearIdentical => labels.badge_near_identical,
        YellowCategory::Variant => labels.badge_variant,
        YellowCategory::Similar => labels.badge_similar,
        YellowCategory::Unrelated => labels.badge_unrelated,
    };
    let oldest_tag = if lang == Lang::PtBr {
        " ★ mais antiga"
    } else {
        " ★ oldest"
    };
    let mtimes: Vec<Option<u64>> = g
        .members
        .iter()
        .map(|m| mtime_cache.get(&path_key(&m.path)).copied().flatten())
        .collect();
    let min_mtime = mtimes.iter().copied().flatten().min();
    let max_mtime = mtimes.iter().copied().flatten().max();
    let mtimes_differ = matches!((min_mtime, max_mtime), (Some(a), Some(b)) if a < b);

    g.members
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let pk = path_key(&m.path);
            let mut parts: Vec<String> = Vec::new();
            let cm_opt = metadata_cache.get(&pk).and_then(|o| o.as_ref());
            if let Some(cm) = cm_opt
                && cm.width > 0
                && cm.height > 0
            {
                if let Some(fmt) = cm.format_label {
                    parts.push(format!(
                        "{} {}x{}",
                        fmt.to_ascii_uppercase(),
                        cm.width,
                        cm.height
                    ));
                } else {
                    parts.push(format!("{}x{}", cm.width, cm.height));
                }
            }
            if let Some(sz) = file_size_cache.get(&pk).copied().flatten() {
                parts.push(i18n::format_bytes(sz));
            }
            if let Some(t) = mtimes[idx] {
                let tag = if mtimes_differ && Some(t) == min_mtime {
                    oldest_tag
                } else {
                    ""
                };
                parts.push(format!("{}{tag}", format_unix_date(t)));
            }
            if let Some(cm) = cm_opt {
                if let Some(d) = cm.exif_date.as_deref() {
                    parts.push(format!("EXIF {d}"));
                }
                let tags = cm.tags_label();
                if !tags.is_empty() {
                    parts.push(format!("[{tags}]"));
                }
            }
            let reason = if m.reasons.is_empty() {
                cat_lbl.to_owned()
            } else {
                m.reasons.join(" • ")
            };
            FlatCopySlot {
                path: m.path.clone(),
                meta: parts.join(" • "),
                relation: if idx == 0 {
                    labels.badge_reference.to_owned()
                } else {
                    cat_lbl.to_owned()
                },
                is_reference: idx == 0,
                reason,
            }
        })
        .collect()
}

/// Loads a [`ReviewSession`] snapshot off the UI thread, canonically sorting green groups
/// (`Exact` -> `SamePixels` -> `Reencoded`) while preserving original `group_id`s so existing
/// saved decisions stay intact even for pre-0.1.0 sessions.
///
/// # Errors
/// Returns an error string on SQLite or JSON failure.
pub fn load_session_snapshot(
    path: &Path,
    mut on_progress: impl FnMut(f32, &'static str, &'static str),
) -> Result<LoadedSessionData, String> {
    on_progress(
        0.15,
        "Abrindo banco SQLite da sessão...",
        "Opening SQLite session database...",
    );
    let sess = ReviewSession::open(path).map_err(|e| e.to_string())?;
    let roots = sess.roots().map_err(|e| e.to_string())?;

    on_progress(
        0.38,
        "Carregando imagens iguais...",
        "Loading identical images...",
    );
    let raw_stored = sess.green_groups().map_err(|e| e.to_string())?;
    let mut green_groups: Vec<GreenGroup> = raw_stored
        .iter()
        .map(StoredGreenGroup::to_green_group)
        .collect();
    groups::sort_green_groups(&mut green_groups);
    let mut stored_by_id: HashMap<u64, StoredGreenGroup> =
        raw_stored.into_iter().map(|sg| (sg.id, sg)).collect();
    let stored_greens: Vec<StoredGreenGroup> = green_groups
        .iter()
        .filter_map(|g| stored_by_id.remove(&g.id))
        .collect();

    on_progress(
        0.62,
        "Carregando pares para revisar...",
        "Loading pairs to review...",
    );
    let yellow_alerts = sess.yellow_alerts().map_err(|e| e.to_string())?;
    let yellow_groups = YellowGroups::new(&yellow_alerts);

    on_progress(
        0.82,
        "Carregando decisões e histórico de lotes...",
        "Loading decisions and batch history...",
    );
    let decisions = sess.decisions().map_err(|e| e.to_string())?;
    let batches = sess.batches().map_err(|e| e.to_string())?;
    let disposed_keys = session::disposed_keys_from_batches(&batches);

    on_progress(
        0.94,
        "Indexando visão Pasta A × Pasta B...",
        "Indexing Folder A × Folder B overview...",
    );
    let old_green_rules = green_groups
        .iter()
        .any(|g| g.kind == GreenGroupKind::Reencoded)
        && sess
            .has_old_green_rules(&yellow_alerts)
            .map_err(|e| e.to_string())?;
    let folder_pairs = if old_green_rules {
        // Sorted by kind: the groups that a folder rule skips are at the end.
        let end = green_groups.partition_point(|g| g.kind != GreenGroupKind::Reencoded);
        session::folder_pair_summaries(&green_groups[..end])
    } else {
        session::folder_pair_summaries(&green_groups)
    };

    Ok(LoadedSessionData {
        path: path.to_path_buf(),
        roots,
        stored_greens,
        green_groups,
        yellow_alerts,
        yellow_groups,
        decisions,
        disposed_keys,
        folder_pairs,
        batches,
        old_green_rules,
    })
}

/// Reads disk size and row counts of the SQLite scan cache at `cache_path` (safe to call off the
/// UI thread).
#[must_use]
pub fn inspect_cache_stats_at(cache_path: &Path) -> CacheStats {
    let mut size_bytes = 0u64;
    let exists = std::fs::metadata(cache_path).is_ok_and(|m| {
        size_bytes = m.len();
        m.is_file()
    });
    if exists {
        let mut wal = cache_path.as_os_str().to_os_string();
        wal.push("-wal");
        if let Ok(m) = std::fs::metadata(Path::new(&wal)) {
            size_bytes = size_bytes.saturating_add(m.len());
        }
    }
    let (file_rows, feature_rows) = if exists && let Ok(cache) = Cache::open(cache_path) {
        (
            cache.file_count().unwrap_or(0),
            cache.feature_count().unwrap_or(0),
        )
    } else {
        (0, 0)
    };
    CacheStats {
        path: cache_path.to_path_buf(),
        exists,
        size_bytes,
        file_rows,
        feature_rows,
    }
}

/// Clears and vacuums the SQLite scan cache at `cache_path` (safe to call off the UI thread).
///
/// # Errors
/// Returns an error on filesystem or SQLite failure.
pub fn clear_cache_at(cache_path: &Path) -> Result<(u64, u64), String> {
    let exists = cache_path.try_exists().map_err(|e| e.to_string())?;
    if !exists {
        return Ok((0, 0));
    }
    let mut cache = Cache::open(cache_path).map_err(|e| e.to_string())?;
    cache.clear().map_err(|e| e.to_string())
}

/// Formats UTC `YYYY-MM-DD HH:MM` from a Unix timestamp using Howard Hinnant's civil-from-days.
#[must_use]
pub fn format_unix_date(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

/// Reads file modification time as Unix seconds (returns `None` on error).
#[must_use]
pub fn file_mtime_secs(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}

/// Flattens a [`GreenGroup`]'s physical copies with localized size, exact bytes on tie,
/// oldest-date tags, EXIF capture date (`DateTimeOriginal`), metadata presence tags
/// (`EXIF·ICC·XMP`), and a native-resolution-only difference indicator when `cell_err == 0.0000`
/// on a `Reencoded` member.
#[must_use]
pub fn flatten_group_copies(
    g: &GreenGroup,
    lang: Lang,
    mtime_cache: &HashMap<String, Option<u64>>,
    metadata_cache: &HashMap<String, Option<CopyMetadata>>,
) -> Vec<FlatCopySlot> {
    struct RawSlot {
        path: PathBuf,
        kind_lbl: String,
        width: u32,
        height: u32,
        size: u64,
        mtime: Option<u64>,
        meta: Option<CopyMetadata>,
        relation: String,
        is_reference: bool,
        reason: String,
    }
    let native_only_note = if lang == Lang::PtBr {
        " • diff só na resolução nativa"
    } else {
        " • native-only diff"
    };
    let labels = i18n::labels(lang);
    let mut raw = Vec::new();
    for (mi, m) in g.members.iter().enumerate() {
        let rel_lbl = match m.relation {
            GreenRelation::Reference => labels.badge_reference,
            GreenRelation::Exact => labels.badge_exact,
            GreenRelation::SamePixels => labels.badge_same_pixels,
            GreenRelation::Reencoded => labels.badge_reencoded,
        };
        let native_only_suffix = if m.relation == GreenRelation::Reencoded
            && m.frame.is_some_and(|f| f.cell_err == 0.0)
        {
            native_only_note
        } else {
            ""
        };
        let reason = match (m.frame, m.sscd_cosine) {
            (Some(f), Some(c)) => format!(
                "{rel_lbl} • cell_err={:.4}, bias={:.4}, sscd={:.3}{native_only_suffix}",
                f.cell_err, f.cell_bias, c
            ),
            (Some(f), None) => format!(
                "{rel_lbl} • cell_err={:.4}, bias={:.4}{native_only_suffix}",
                f.cell_err, f.cell_bias
            ),
            (None, _) => rel_lbl.to_owned(),
        };
        for (ci, c) in m.copies.iter().enumerate() {
            if let Some(p) = c.paths.first() {
                let is_ref = mi == 0 && ci == 0;
                let pk = path_key(p);
                let mtime = mtime_cache.get(&pk).copied().flatten();
                let meta = metadata_cache.get(&pk).cloned().flatten();
                raw.push(RawSlot {
                    path: p.clone(),
                    kind_lbl: m.kind.label().to_ascii_uppercase(),
                    width: m.width,
                    height: m.height,
                    size: c.size,
                    mtime,
                    meta,
                    relation: if is_ref {
                        labels.badge_reference.to_owned()
                    } else {
                        rel_lbl.to_owned()
                    },
                    is_reference: is_ref,
                    reason: reason.clone(),
                });
            }
        }
    }
    let min_mtime = raw.iter().filter_map(|r| r.mtime).min();
    let max_mtime = raw.iter().filter_map(|r| r.mtime).max();
    let mtimes_differ = matches!((min_mtime, max_mtime), (Some(a), Some(b)) if a < b);

    let mut size_labels: HashMap<String, u64> = HashMap::new();
    let mut need_exact_bytes = false;
    for r in &raw {
        let lbl = i18n::format_bytes(r.size);
        if let Some(&prev) = size_labels.get(&lbl) {
            if prev != r.size {
                need_exact_bytes = true;
            }
        } else {
            size_labels.insert(lbl, r.size);
        }
    }

    let oldest_tag = if lang == Lang::PtBr {
        " ★ mais antiga"
    } else {
        " ★ oldest"
    };

    raw.into_iter()
        .map(|r| {
            let size_str = if need_exact_bytes {
                format!("{} ({} B)", i18n::format_bytes(r.size), r.size)
            } else {
                i18n::format_bytes(r.size)
            };
            let date_str = match r.mtime {
                Some(t) => {
                    let tag = if mtimes_differ && Some(t) == min_mtime {
                        oldest_tag
                    } else {
                        ""
                    };
                    format!(" • {}{tag}", format_unix_date(t))
                }
                None => String::new(),
            };
            let exif_date_str = r
                .meta
                .as_ref()
                .and_then(|m| m.exif_date.as_deref())
                .map_or_else(String::new, |d| format!(" • EXIF {d}"));
            let tags_str = r
                .meta
                .as_ref()
                .map(CopyMetadata::tags_label)
                .filter(|s| !s.is_empty())
                .map_or_else(String::new, |t| format!(" • [{t}]"));
            FlatCopySlot {
                path: r.path,
                meta: format!(
                    "{} {}x{} • {size_str}{date_str}{exif_date_str}{tags_str}",
                    r.kind_lbl, r.width, r.height
                ),
                relation: r.relation,
                is_reference: r.is_reference,
                reason: r.reason,
            }
        })
        .collect()
}

/// Formats scan progress for the UI progress bar: `(label, fraction, indeterminate, pct_label)`.
#[must_use]
pub fn format_progress_bar(p: &Progress, lang: Lang) -> (String, f32, bool, String) {
    let r = |a: &AtomicU64| a.load(Ordering::Relaxed);
    match p.phase() {
        Phase::Listing => {
            let msg = if lang == Lang::PtBr {
                format!(
                    "Listando arquivos: {} pastas, {} arquivos...",
                    r(&p.scan.folders),
                    r(&p.scan.files)
                )
            } else {
                format!(
                    "Listing files: {} folders, {} files...",
                    r(&p.scan.folders),
                    r(&p.scan.files)
                )
            };
            (msg, 0.0, true, "...".to_owned())
        }
        Phase::Cache => {
            let msg = if lang == Lang::PtBr {
                format!("Consultando cache para {} arquivos...", r(&p.scan.files))
            } else {
                format!("Checking cache for {} files...", r(&p.scan.files))
            };
            (msg, 0.0, true, "...".to_owned())
        }
        Phase::Reading => {
            let done = r(&p.read);
            let total = r(&p.to_read);
            let frac = if total > 0 {
                (done as f64 / total as f64).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let msg = if lang == Lang::PtBr {
                format!(
                    "Lendo/decodificando arquivos: {done}/{total} ({} decod., {} emb.)",
                    r(&p.decoded),
                    r(&p.embedded)
                )
            } else {
                format!(
                    "Reading/decoding files: {done}/{total} ({} dec, {} emb)",
                    r(&p.decoded),
                    r(&p.embedded)
                )
            };
            let pct = if total > 0 {
                format!("{:.0}%", frac * 100.0)
            } else {
                "...".to_owned()
            };
            (msg, frac, total == 0, pct)
        }
        Phase::Saving => {
            let msg = if lang == Lang::PtBr {
                "Salvando cache SQLite...".to_owned()
            } else {
                "Saving SQLite cache...".to_owned()
            };
            (msg, 0.0, true, "...".to_owned())
        }
        Phase::Searching => {
            let msg = if lang == Lang::PtBr {
                "Buscando vizinhos SSCD + pHash8...".to_owned()
            } else {
                "Searching SSCD + pHash8 neighbors...".to_owned()
            };
            (msg, 0.0, true, "...".to_owned())
        }
        Phase::Verifying => {
            let done = r(&p.verified);
            let total = r(&p.to_verify);
            let frac = if total > 0 {
                (done as f64 / total as f64).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let msg = if lang == Lang::PtBr {
                format!("Verificando candidatos Oklab: {done}/{total}...")
            } else {
                format!("Verifying Oklab candidates: {done}/{total}...")
            };
            let pct = if total > 0 {
                format!("{:.0}%", frac * 100.0)
            } else {
                "...".to_owned()
            };
            (msg, frac, total == 0, pct)
        }
        Phase::Done => {
            let msg = if lang == Lang::PtBr {
                "Concluído.".to_owned()
            } else {
                "Done.".to_owned()
            };
            (msg, 1.0, false, "100%".to_owned())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::VolumeQuota;
    use crate::exact::Copy;
    use crate::features::GreenAttrs;
    use crate::format::Kind;
    use crate::groups::{GreenGroupKind, GreenMember, GreenRelation};
    use std::io;
    use std::sync::Mutex;

    #[derive(Default)]
    struct TestBackend {
        files: Mutex<HashMap<String, Vec<u8>>>,
    }

    impl TestBackend {
        fn put(&self, p: &str, data: &[u8]) -> [u8; 32] {
            self.files
                .lock()
                .unwrap()
                .insert(path_key(Path::new(p)), data.to_vec());
            *blake3::hash(data).as_bytes()
        }

        fn has(&self, p: &str) -> bool {
            self.files
                .lock()
                .unwrap()
                .contains_key(&path_key(Path::new(p)))
        }
    }

    impl ActionBackend for TestBackend {
        fn recycle_bin_quota(&self, _path: &Path) -> io::Result<VolumeQuota> {
            Ok(VolumeQuota {
                supported: true,
                available_bytes: u64::MAX,
            })
        }

        fn verify_file_hash(&self, path: &Path) -> io::Result<Option<(u64, [u8; 32])>> {
            let guard = self.files.lock().unwrap();
            Ok(guard
                .get(&path_key(path))
                .map(|b| (b.len() as u64, *blake3::hash(b).as_bytes())))
        }

        fn send_to_recycle_bin(&self, path: &Path) -> io::Result<()> {
            let mut guard = self.files.lock().unwrap();
            guard
                .remove(&path_key(path))
                .map(|_| ())
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing"))
        }

        fn move_safe(
            &self,
            src: &Path,
            desired_dst: &Path,
            expected_hash: &[u8; 32],
        ) -> io::Result<PathBuf> {
            let mut guard = self.files.lock().unwrap();
            let sk = path_key(src);
            let data = guard
                .get(&sk)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing"))?
                .clone();
            if *blake3::hash(&data).as_bytes() != *expected_hash {
                return Err(io::Error::other("hash mismatch"));
            }
            let dk = path_key(desired_dst);
            guard.insert(dk, data);
            guard.remove(&sk);
            Ok(desired_dst.to_path_buf())
        }

        fn restore_exact(
            &self,
            dst: &Path,
            src: &Path,
            expected_hash: &[u8; 32],
        ) -> io::Result<bool> {
            let mut guard = self.files.lock().unwrap();
            let sk = path_key(src);
            if guard.contains_key(&sk) {
                return Ok(false);
            }
            let dk = path_key(dst);
            let data = guard
                .get(&dk)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing"))?
                .clone();
            if *blake3::hash(&data).as_bytes() != *expected_hash {
                return Err(io::Error::other("hash mismatch"));
            }
            guard.insert(sk, data);
            guard.remove(&dk);
            Ok(true)
        }

        fn remove_empty_parents(&self, _start_dir: &Path, _stop_at: &Path) {}
    }

    fn make_workspace_with_group() -> (ReviewWorkspace, TestBackend) {
        let backend = TestBackend::default();
        let h1 = backend.put(r"F:\lib\A\hero.png", b"png-master-4k");
        let h2 = backend.put(r"F:\lib\B\hero.jpg", b"jpg-copy-1080p");
        let h3 = backend.put(r"F:\lib\B\hero_small.jpg", b"jpg-copy-720p");

        let g = GreenGroup {
            id: 1,
            kind: GreenGroupKind::Reencoded,
            members: vec![
                GreenMember {
                    content_hash: h1,
                    kind: Kind::Png,
                    width: 3840,
                    height: 2160,
                    attrs: GreenAttrs::default(),
                    relation: GreenRelation::Reference,
                    copies: vec![Copy {
                        paths: vec![PathBuf::from(r"F:\lib\A\hero.png")],
                        size: 13,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: None,
                },
                GreenMember {
                    content_hash: h2,
                    kind: Kind::Jpeg,
                    width: 1920,
                    height: 1080,
                    attrs: GreenAttrs::default(),
                    relation: GreenRelation::Reencoded,
                    copies: vec![Copy {
                        paths: vec![PathBuf::from(r"F:\lib\B\hero.jpg")],
                        size: 14,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: Some(0.98),
                },
                GreenMember {
                    content_hash: h3,
                    kind: Kind::Jpeg,
                    width: 1280,
                    height: 720,
                    attrs: GreenAttrs::default(),
                    relation: GreenRelation::Reencoded,
                    copies: vec![Copy {
                        paths: vec![PathBuf::from(r"F:\lib\B\hero_small.jpg")],
                        size: 13,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: Some(0.95),
                },
            ],
        };

        let mut ws = ReviewWorkspace::new(&WorkspaceConfig {
            cache_path: PathBuf::from(r"D:\cache.sqlite"),
            model_path: None,
            session_path: None,
            lang: Lang::En,
        });
        let folder_pairs = session::folder_pair_summaries(std::slice::from_ref(&g));
        ws.apply_loaded_session_in_memory(LoadedSessionData {
            path: PathBuf::from(r"D:\session.sqlite"),
            roots: vec![PathBuf::from(r"F:\lib")],
            stored_greens: vec![StoredGreenGroup {
                id: 1,
                kind: "reencoded".into(),
                extra_copies: 2,
                extra_bytes: 27,
                reviewed: false,
                members: Vec::new(),
            }],
            green_groups: vec![g],
            yellow_alerts: Vec::new(),
            yellow_groups: YellowGroups::default(),
            decisions: HashMap::new(),
            disposed_keys: HashSet::new(),
            folder_pairs,
            batches: Vec::new(),
            old_green_rules: false,
        });
        (ws, backend)
    }

    #[test]
    fn bulk_commands_skip_reencoded_groups_of_an_old_session() {
        let (mut ws, _) = make_workspace_with_group();
        let sess = ReviewSession::in_memory().unwrap();
        assert!(sess.has_old_green_rules(&[]).unwrap());

        ws.old_green_rules = true;
        assert_eq!(ws.auto_select_best().unwrap(), 0);
        assert!(ws.select_folder_pair(0));
        assert!(ws.folder_preview.as_ref().unwrap().items.is_empty());
        // One file at a time still works, and the note counts it.
        ws.select_green(0);
        ws.set_member_decision(1, Decision::Discard).unwrap();
        assert_eq!(ws.old_group_discards(), 1);

        ws.old_green_rules = false;
        assert_eq!(ws.old_group_discards(), 0);
        assert_eq!(ws.auto_select_best().unwrap(), 2);
    }

    #[test]
    fn workspace_enforces_live_survivor_across_apply_and_undo() {
        let (mut ws, backend) = make_workspace_with_group();

        // Mark 2nd and 3rd copies for disposal; trying to also discard the 1st must be refused.
        ws.set_member_decision(1, Decision::Discard).unwrap();
        ws.set_member_decision(2, Decision::Discard).unwrap();
        assert!(ws.set_member_decision(0, Decision::Discard).is_err());

        // Execute MoveTo on copies 1 and 2.
        let outcome = ws
            .execute_action(
                &backend,
                ActionKind::MoveTo {
                    dest_root: PathBuf::from(r"D:\moved"),
                },
                false,
            )
            .unwrap();
        assert_eq!(outcome.summary.applied, 2);
        assert!(!backend.has(r"F:\lib\B\hero.jpg"));
        assert!(!backend.has(r"F:\lib\B\hero_small.jpg"));
        assert!(backend.has(r"F:\lib\A\hero.png"));

        // Now copy 0 is the ONLY live survivor: trying to mark it Discard must still be blocked
        // even though copies 1 and 2 are no longer in `decisions`.
        assert!(ws.set_member_decision(0, Decision::Discard).is_err());
        // Already-disposed copy 1 cannot be toggled either.
        assert!(ws.set_member_decision(1, Decision::Keep).is_err());

        // Undo restores both copies and clears `disposed_keys`.
        let undo =
            ws.undo_batch_from_manifest(&backend, &outcome.manifest.batch_id, &outcome.manifest);
        assert_eq!(undo.restored, 2);
        assert!(backend.has(r"F:\lib\B\hero.jpg"));
        assert!(ws.disposed_keys.is_empty());
        // Now copy 0 can be marked Discard again because copies 1 and 2 are back alive.
        ws.set_member_decision(0, Decision::Discard).unwrap();
    }

    #[test]
    fn workspace_folder_rule_blocks_until_downgrade_confirmed() {
        let (mut ws, _backend) = make_workspace_with_group();
        assert!(ws.select_folder_pair(0));
        // folder_a = F:\lib\A (4K PNG), folder_b = F:\lib\B (1080p/720p JPEG).
        // Keeping B and discarding A triggers a quality downgrade.
        ws.set_folder_keep_a(false);
        assert!(!ws.folder_preview.as_ref().unwrap().downgrades.is_empty());
        assert!(ws.apply_folder_rule().is_err());

        ws.confirm_folder_downgrade();
        let discarded = ws.apply_folder_rule().unwrap();
        assert_eq!(discarded, 1);
    }

    #[test]
    fn flatten_shows_oldest_tag_and_exact_bytes_on_rounded_tie() {
        let (mut ws, _backend) = make_workspace_with_group();
        ws.mtime_cache.insert(
            path_key(Path::new(r"F:\lib\A\hero.png")),
            Some(1_700_000_000),
        );
        ws.mtime_cache.insert(
            path_key(Path::new(r"F:\lib\B\hero.jpg")),
            Some(1_750_000_000),
        );
        // Put two distinct sizes that both round to "1.5 MiB".
        ws.green_groups[0].members[0].copies[0].size = 1_572_864;
        ws.green_groups[0].members[1].copies[0].size = 1_573_000;

        let flat = ws.flatten_active_group_copies();
        assert!(flat[0].meta.contains("★ oldest"));
        assert!(flat[0].meta.contains("1572864 B"));
        assert!(flat[1].meta.contains("1573000 B"));
        assert!(!flat[1].meta.contains("★ oldest"));
    }

    #[test]
    fn flatten_shows_exif_date_metadata_tags_and_native_only_diff_indicator() {
        let (mut ws, _backend) = make_workspace_with_group();
        ws.metadata_cache.insert(
            path_key(Path::new(r"F:\lib\A\hero.png")),
            Some(CopyMetadata {
                format_label: Some("png"),
                width: 3840,
                height: 2160,
                exif_date: Some("2024-08-13".into()),
                has_exif: true,
                has_icc: true,
                has_xmp: false,
            }),
        );
        ws.green_groups[0].members[1].frame = Some(crate::verify::FrameMetrics {
            mean: 0.0,
            p99: 0.0,
            max: 0.0,
            cell_err: 0.0,
            cell_bias: 0.0,
            glob_bias: 0.0,
            shift: (0, 0),
            tone_mean: 0.0,
            tone_p99: 0.0,
            tone_max: 0.0,
            tone_cell_err: 0.0,
            grad_cos: 1.0,
        });

        let flat = ws.flatten_active_group_copies();
        assert!(flat[0].meta.contains("EXIF 2024-08-13"));
        assert!(flat[0].meta.contains("[EXIF·ICC]"));
        assert!(flat[1].reason.contains("native-only diff"));
        assert!(!flat[0].reason.contains("native-only diff"));

        ws.lang = Lang::PtBr;
        let flat_pt = ws.flatten_active_group_copies();
        assert!(flat_pt[1].reason.contains("diff só na resolução nativa"));
    }

    #[test]
    fn workspace_clear_cache_vacuums_sqlite_and_resets_memory_caches() {
        let dir = crate::testdir::TestDir::new("ws-clear-cache");
        let cache_path = dir.join("cache.sqlite");
        {
            let mut c = Cache::open(&cache_path).unwrap();
            let rec = crate::cache::FileRecord {
                file_key: None,
                size: 1024,
                mtime: 42,
                kind: Kind::Png,
                hash: Some([7u8; 32]),
            };
            c.put_batch(&[(r"f:\lib\a.png".to_owned(), rec)]).unwrap();
            c.put_features(&[7u8; 32], 1, "m", b"blob").unwrap();
            c.checkpoint().unwrap();
        }

        let mut ws = ReviewWorkspace::new(&WorkspaceConfig {
            cache_path,
            model_path: None,
            session_path: None,
            lang: Lang::En,
        });
        ws.mtime_cache.insert("k".into(), Some(123));
        let before = ws.inspect_cache_stats();
        assert!(before.exists);
        assert_eq!(before.file_rows, 1);
        assert_eq!(before.feature_rows, 1);

        let (df, dfeat) = ws.clear_cache().unwrap();
        assert_eq!((df, dfeat), (1, 1));
        assert!(ws.mtime_cache.is_empty());
        let after = ws.inspect_cache_stats();
        assert!(after.exists);
        assert_eq!(after.file_rows, 0);
        assert_eq!(after.feature_rows, 0);
    }

    fn yellow_alert(id: u64, a: u8, b: u8, cos: f32) -> StoredYellowAlert {
        serde_json::from_value(serde_json::json!({
            "id": id, "class": "variant",
            "hash_a_hex": format!("{a:02x}").repeat(32), "hash_b_hex": format!("{b:02x}").repeat(32),
            "rep_a": format!(r"F:\lib\{a:02}.png"), "rep_b": format!(r"F:\lib\{b:02}.png"),
            "orient": 0, "blocking_attrs": [], "sscd_cosine": cos, "phash_best8": 4,
            "cell_err": 0.29, "cell_bias": 0.03, "frame_grad_cos": 0.9, "frame_mean": 0.02,
            "frame_glob_bias": 0.0, "crop_ncc": null, "crop_cover": null, "reasons": [],
            "from_unmerged_green": false, "reviewed": false,
        }))
        .unwrap()
    }

    #[test]
    fn saved_yellow_marks_follow_the_file_when_group_numbers_change() {
        let (mut ws, _backend) = make_workspace_with_group();
        let saved = |gid: u64, file: &str| (gid | YELLOW_DECISION_TAG, path_key(Path::new(file)));
        // 1 is paired with 2, 3 and 4; 5 only with 6.
        let alerts = vec![
            yellow_alert(1, 1, 2, 0.99),
            yellow_alert(2, 1, 3, 0.98),
            yellow_alert(3, 1, 4, 0.97),
            yellow_alert(4, 5, 6, 0.96),
        ];
        ws.apply_loaded_session_in_memory(LoadedSessionData {
            path: PathBuf::from(r"D:\session.sqlite"),
            roots: vec![PathBuf::from(r"F:\lib")],
            stored_greens: Vec::new(),
            green_groups: Vec::new(),
            yellow_groups: YellowGroups::new(&alerts),
            yellow_alerts: alerts,
            decisions: HashMap::from([
                (saved(77, r"F:\lib\03.png"), Decision::Discard),
                (saved(1, r"F:\lib\06.png"), Decision::Keep),
                (saved(2, r"F:\lib\gone.png"), Decision::Discard),
            ]),
            disposed_keys: HashSet::new(),
            folder_pairs: Vec::new(),
            batches: Vec::new(),
            old_green_rules: false,
        });
        assert_eq!(ws.yellow_groups.len(), 2);
        assert_eq!(
            ws.yellow_decisions,
            HashMap::from([
                (
                    (1, path_key(Path::new(r"F:\lib\03.png"))),
                    Decision::Discard
                ),
                ((2, path_key(Path::new(r"F:\lib\06.png"))), Decision::Keep),
            ])
        );
        assert_eq!(ws.pending_yellow_discard_counts().0, 1);
    }

    #[test]
    fn yellow_groups_cluster_multi_image_variants_and_isolate_decisions_from_green() {
        let (mut ws, _backend) = make_workspace_with_group();
        ws.yellow_alerts = vec![
            StoredYellowAlert {
                id: 1,
                class: "edited".into(),
                hash_a_hex: "aa".repeat(32),
                hash_b_hex: "bb".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\193 v1.jpg"),
                rep_b: PathBuf::from(r"F:\lib\193 v2.jpg"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.95),
                phash_best8: 4,
                cell_err: Some(0.2923),
                cell_bias: Some(0.0334),
                frame_mean: None,
                frame_p99: None,
                frame_max: None,
                frame_glob_bias: None,
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: None,
                geom_inliers: None,
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["visual_diff(cell_err=0.2923,bias=0.0334)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
            StoredYellowAlert {
                id: 2,
                class: "edited".into(),
                hash_a_hex: "aa".repeat(32),
                hash_b_hex: "cc".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\193 v1.jpg"),
                rep_b: PathBuf::from(r"F:\lib\193 v4.jpg"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.94),
                phash_best8: 5,
                cell_err: Some(0.2500),
                cell_bias: Some(0.0300),
                frame_mean: None,
                frame_p99: None,
                frame_max: None,
                frame_glob_bias: None,
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: None,
                geom_inliers: None,
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["visual_diff(cell_err=0.2500,bias=0.0300)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
            StoredYellowAlert {
                id: 3,
                class: "edited".into(),
                hash_a_hex: "dd".repeat(32),
                hash_b_hex: "ee".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\near_a.jpg"),
                rep_b: PathBuf::from(r"F:\lib\near_b.png"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.98),
                phash_best8: 1,
                cell_err: Some(0.0050),
                cell_bias: Some(0.0048),
                frame_mean: None,
                frame_p99: None,
                frame_max: None,
                frame_glob_bias: None,
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: None,
                geom_inliers: None,
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["visual_diff(cell_err=0.0050,bias=0.0048)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
        ];
        ws.yellow_groups = YellowGroups::new(&ws.yellow_alerts);
        ws.rebuild_filtered_yellow_indices();

        // Legacy sessions classify `#3` (`0.0050/0.0048`) as NearIdentical and `#1,#2` (`0.2923/0.0334`)
        // as Variant, clustering `193 v1`, `193 v2`, `193 v4` into one 3-member Yellow group!
        assert_eq!(ws.yellow_groups.len(), 2);
        assert_eq!(ws.yellow_category_counts(), [1, 1, 0, 0]);
        assert_eq!(ws.yellow_groups[0].category, YellowCategory::NearIdentical);
        assert_eq!(ws.yellow_groups[1].category, YellowCategory::Variant);
        assert_eq!(ws.yellow_groups[1].members.len(), 3);

        // Selecting Yellow decisions must stay isolated from Green `auto_select_best` and `prepare_action_plan`.
        ws.set_yellow_filter(Some(YellowCategory::Variant));
        ws.set_yellow_member_decision(1, Decision::Discard).unwrap();
        ws.set_yellow_member_decision(2, Decision::Discard).unwrap();
        assert!(ws.set_yellow_member_decision(0, Decision::Discard).is_err());
        assert_eq!(ws.pending_yellow_discard_counts().0, 2);
        assert_eq!(ws.pending_discard_counts().0, 0);

        // Green auto_select_best never touches Yellow decisions.
        let green_auto = ws.auto_select_best().unwrap();
        assert_eq!(green_auto, 2);
        let green_plan = ws.prepare_action_plan(ActionKind::RecycleBin).unwrap();
        assert_eq!(green_plan.items.len(), 2);
        let yellow_plan = ws
            .prepare_yellow_action_plan(ActionKind::RecycleBin)
            .unwrap();
        assert_eq!(yellow_plan.items.len(), 2);

        // Verify Yellow metadata shows format and pixel resolution (WxH) once cached.
        ws.metadata_cache.insert(
            path_key(Path::new(r"F:\lib\193 v1.jpg")),
            Some(CopyMetadata {
                format_label: Some("jpeg"),
                width: 1200,
                height: 1600,
                ..CopyMetadata::default()
            }),
        );
        let flat_y = ws.flatten_active_yellow_copies();
        assert!(flat_y[0].meta.contains("JPEG 1200x1600"));

        // Verify legacy/saved `Edited` false positives (unconfirmed orient != 0 with huge
        // cell_err, or blocking_attr on unrelated sscd=0.53) demote to `Similar`, while
        // uniform compression diff (`cell_err=0.0376, mean=0.018`) promotes to `NearIdentical`.
        let fp_orient = StoredYellowAlert {
            id: 20,
            class: "edited".into(),
            hash_a_hex: "aa".repeat(32),
            hash_b_hex: "ff".repeat(32),
            rep_a: PathBuf::from(r"F:\lib\a.jpg"),
            rep_b: PathBuf::from(r"F:\lib\b.jpg"),
            orient: 2,
            blocking_attrs: Vec::new(),
            sscd_cosine: Some(0.55),
            phash_best8: 36,
            cell_err: Some(0.7453),
            cell_bias: Some(0.7453),
            frame_mean: Some(0.32),
            frame_p99: Some(0.75),
            frame_max: Some(0.95),
            frame_glob_bias: Some(0.12),
            tone_mean: None,
            tone_p99: None,
            tone_max: None,
            tone_cell_err: None,
            frame_grad_cos: None,
            geom_inliers: None,
            geom_same: None,
            ai_class: None,
            ai_confidence: None,
            ai_reason: None,
            ai_model: None,
            crop_ncc: None,
            crop_cover: None,
            reasons: vec!["visual_diff(cell_err=0.7453,bias=0.7453)".into()],
            from_unmerged_green: false,
            reviewed: false,
        };
        assert_eq!(fp_orient.category(), YellowCategory::Similar);

        let fp_block = StoredYellowAlert {
            id: 21,
            class: "edited".into(),
            hash_a_hex: "aa".repeat(32),
            hash_b_hex: "11".repeat(32),
            rep_a: PathBuf::from(r"F:\lib\a.png"),
            rep_b: PathBuf::from(r"F:\lib\c.jpg"),
            orient: 0,
            blocking_attrs: vec!["alpha".into()],
            sscd_cosine: Some(0.532),
            phash_best8: 44,
            cell_err: None,
            cell_bias: None,
            frame_mean: None,
            frame_p99: None,
            frame_max: None,
            frame_glob_bias: None,
            tone_mean: None,
            tone_p99: None,
            tone_max: None,
            tone_cell_err: None,
            frame_grad_cos: None,
            geom_inliers: None,
            geom_same: None,
            ai_class: None,
            ai_confidence: None,
            ai_reason: None,
            ai_model: None,
            crop_ncc: None,
            crop_cover: None,
            reasons: vec!["blocking_attr:alpha".into(), "sscd=0.532".into()],
            from_unmerged_green: false,
            reviewed: false,
        };
        assert_eq!(fp_block.category(), YellowCategory::Similar);

        // Cropped/zoomed artwork variant with high SSCD (0.87) promotes from `similar` -> `Variant`,
        // while same character in a different pose (0.52) stays `Similar`.
        let high_sscd_crop = StoredYellowAlert {
            sscd_cosine: Some(0.874),
            class: "similar".into(),
            ..fp_block.clone()
        };
        assert_eq!(high_sscd_crop.category(), YellowCategory::Variant);
        let diff_pose = StoredYellowAlert {
            sscd_cosine: Some(0.519),
            class: "similar".into(),
            ..fp_block
        };
        assert_eq!(diff_pose.category(), YellowCategory::Similar);

        let uniform_reenc = StoredYellowAlert {
            id: 22,
            class: "edited".into(),
            hash_a_hex: "aa".repeat(32),
            hash_b_hex: "22".repeat(32),
            rep_a: PathBuf::from(r"F:\lib\poster.png"),
            rep_b: PathBuf::from(r"F:\lib\poster.jpg"),
            orient: 0,
            blocking_attrs: Vec::new(),
            sscd_cosine: Some(0.96),
            phash_best8: 3,
            cell_err: Some(0.0376),
            cell_bias: Some(0.0372),
            frame_mean: Some(0.018),
            frame_p99: Some(0.11),
            frame_max: Some(0.14),
            frame_glob_bias: Some(0.008),
            tone_mean: None,
            tone_p99: None,
            tone_max: None,
            tone_cell_err: None,
            frame_grad_cos: None,
            geom_inliers: None,
            geom_same: None,
            ai_class: None,
            ai_confidence: None,
            ai_reason: None,
            ai_model: None,
            crop_ncc: None,
            crop_cover: None,
            reasons: vec!["visual_diff(cell_err=0.0376,bias=0.0372)".into()],
            from_unmerged_green: false,
            reviewed: false,
        };
        assert_eq!(uniform_reenc.category(), YellowCategory::NearIdentical);

        // Micro facial/accessory edit (glasses on/off or mouth open/closed: cell_err=0.0216,
        // max=0.45, p99=0.03, mean=0.002) previously saved as `near_identical` must re-evaluate
        // straight to `Variant` so it never enters bulk Near-identical auto-selection.
        let micro_glasses = StoredYellowAlert {
            id: 23,
            class: "near_identical".into(),
            hash_a_hex: "aa".repeat(32),
            hash_b_hex: "33".repeat(32),
            rep_a: PathBuf::from(r"F:\lib\face_plain.png"),
            rep_b: PathBuf::from(r"F:\lib\face_glasses.png"),
            orient: 0,
            blocking_attrs: Vec::new(),
            sscd_cosine: Some(0.99),
            phash_best8: 1,
            cell_err: Some(0.0216),
            cell_bias: Some(0.0165),
            frame_mean: Some(0.002),
            frame_p99: Some(0.03),
            frame_max: Some(0.45),
            frame_glob_bias: Some(0.002),
            tone_mean: None,
            tone_p99: None,
            tone_max: None,
            tone_cell_err: None,
            frame_grad_cos: None,
            geom_inliers: None,
            geom_same: None,
            ai_class: None,
            ai_confidence: None,
            ai_reason: None,
            ai_model: None,
            crop_ncc: None,
            crop_cover: None,
            reasons: vec!["near_identical(cell_err=0.0216,bias=0.0165)".into()],
            from_unmerged_green: false,
            reviewed: false,
        };
        assert_eq!(micro_glasses.category(), YellowCategory::Variant);

        // Saved `variant` alerts from an earlier session with dark-background compression (#174)
        // or smooth dark-background contrast (#206) or tone-fit optimizer shift (#201) promote to
        // `NearIdentical`, while a real outfit variant stays `Variant`.
        let dark_bg_dither = StoredYellowAlert {
            id: 24,
            class: "variant".into(),
            cell_err: Some(0.0113),
            cell_bias: Some(0.0072),
            frame_mean: Some(0.0012),
            frame_p99: Some(0.0118),
            frame_max: Some(0.0697),
            frame_glob_bias: Some(0.0005),
            ..micro_glasses.clone()
        };
        assert_eq!(dark_bg_dither.category(), YellowCategory::NearIdentical);

        let dark_bg_contrast = StoredYellowAlert {
            id: 25,
            class: "variant".into(),
            cell_err: Some(0.0336),
            cell_bias: Some(0.0320),
            frame_mean: Some(0.0045),
            frame_p99: Some(0.0672),
            frame_max: Some(0.1059),
            frame_glob_bias: Some(0.0040),
            ..micro_glasses.clone()
        };
        assert_eq!(dark_bg_contrast.category(), YellowCategory::NearIdentical);

        let optimizer_tone = StoredYellowAlert {
            id: 26,
            class: "variant".into(),
            cell_err: Some(0.0672),
            cell_bias: Some(0.0550),
            frame_mean: Some(0.0239),
            frame_p99: Some(0.0924),
            frame_max: Some(0.2188),
            frame_glob_bias: Some(0.0150),
            tone_mean: Some(0.0134),
            tone_p99: Some(0.0626),
            tone_max: Some(0.1892),
            tone_cell_err: Some(0.0372),
            ..micro_glasses.clone()
        };
        assert_eq!(optimizer_tone.category(), YellowCategory::NearIdentical);

        let outfit_variant = StoredYellowAlert {
            id: 27,
            class: "variant".into(),
            cell_err: Some(0.0950),
            cell_bias: Some(0.0600),
            frame_mean: Some(0.0298),
            frame_p99: Some(0.1434),
            frame_max: Some(0.5179),
            frame_glob_bias: Some(0.0100),
            tone_mean: Some(0.0133),
            tone_p99: Some(0.1455),
            tone_max: Some(0.4933),
            tone_cell_err: Some(0.1034),
            ..micro_glasses
        };
        assert_eq!(outfit_variant.category(), YellowCategory::Variant);

        // Verify Yellow bulk `apply_yellow_auto_select_best` keeps higher resolution / larger file
        // strictly inside the requested Yellow category and `clear_yellow_decisions` respects scope.
        ws.clear_yellow_decisions(None).unwrap();
        ws.set_yellow_filter(Some(YellowCategory::NearIdentical));
        assert_eq!(ws.pending_yellow_discard_counts().0, 0);
        ws.metadata_cache.insert(
            path_key(Path::new(r"F:\lib\near_a.jpg")),
            Some(CopyMetadata {
                format_label: Some("jpeg"),
                width: 1200,
                height: 1600,
                ..CopyMetadata::default()
            }),
        );
        ws.metadata_cache.insert(
            path_key(Path::new(r"F:\lib\near_b.png")),
            Some(CopyMetadata {
                format_label: Some("png"),
                width: 2400,
                height: 3200,
                ..CopyMetadata::default()
            }),
        );
        ws.file_size_cache
            .insert(path_key(Path::new(r"F:\lib\near_a.jpg")), Some(300_000));
        ws.file_size_cache
            .insert(path_key(Path::new(r"F:\lib\near_b.png")), Some(2_400_000));
        let (grps, disc) = ws
            .apply_yellow_auto_select_best(YellowCategory::NearIdentical)
            .unwrap();
        assert_eq!((grps, disc), (1, 1));
        let near_gid = ws.yellow_groups[0].id;
        assert_eq!(
            ws.yellow_decisions
                .get(&(near_gid, path_key(Path::new(r"F:\lib\near_b.png")))),
            Some(&Decision::Keep)
        );
        assert_eq!(
            ws.yellow_decisions
                .get(&(near_gid, path_key(Path::new(r"F:\lib\near_a.jpg")))),
            Some(&Decision::Discard)
        );
        assert_eq!(ws.pending_yellow_discard_counts(), (1, 300_000));
        // Variant group must remain completely untouched by NearIdentical bulk selection.
        let var_gid = ws.yellow_groups[1].id;
        assert!(ws.yellow_decisions.keys().all(|&(gid, _)| gid != var_gid));
        let cleared = ws
            .clear_yellow_decisions(Some(YellowCategory::NearIdentical))
            .unwrap();
        assert_eq!(cleared, 2);
        assert_eq!(ws.pending_yellow_discard_counts().0, 0);

        // Cross-group Discard sync: when file `img_c.jpg` appears in BOTH `NearIdentical`
        // ({img_b, img_c}) and `Variant` ({img_a, img_b, img_c}), marking `img_c` as `Discard`
        // in `NearIdentical` immediately marks `img_c` as `Discard` in `Variant`, counts as 1
        // unique file, and blocks discarding `img_b` in `Variant` (which would leave
        // `NearIdentical` with zero survivors).
        ws.yellow_alerts = vec![
            StoredYellowAlert {
                id: 30,
                class: "near_identical".into(),
                hash_a_hex: "bb".repeat(32),
                hash_b_hex: "cc".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\img_b.jpg"),
                rep_b: PathBuf::from(r"F:\lib\img_c.jpg"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.999),
                phash_best8: 0,
                cell_err: Some(0.008),
                cell_bias: Some(0.004),
                frame_mean: Some(0.002),
                frame_p99: Some(0.02),
                frame_max: Some(0.04),
                frame_glob_bias: Some(0.001),
                tone_mean: Some(0.002),
                tone_p99: Some(0.02),
                tone_max: Some(0.04),
                tone_cell_err: Some(0.008),
                frame_grad_cos: Some(0.999),
                geom_inliers: None,
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["near_identical(cell_err=0.0080,bias=0.0040)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
            StoredYellowAlert {
                id: 31,
                class: "variant".into(),
                hash_a_hex: "aa".repeat(32),
                hash_b_hex: "bb".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\img_a.jpg"),
                rep_b: PathBuf::from(r"F:\lib\img_b.jpg"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.82),
                phash_best8: 10,
                cell_err: Some(0.32),
                cell_bias: Some(0.10),
                frame_mean: Some(0.08),
                frame_p99: Some(0.40),
                frame_max: Some(0.70),
                frame_glob_bias: Some(0.02),
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: Some(0.75),
                geom_inliers: Some(180),
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["variant(geom=180,scale=1.00)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
            StoredYellowAlert {
                id: 32,
                class: "variant".into(),
                hash_a_hex: "aa".repeat(32),
                hash_b_hex: "cc".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\img_a.jpg"),
                rep_b: PathBuf::from(r"F:\lib\img_c.jpg"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.82),
                phash_best8: 10,
                cell_err: Some(0.32),
                cell_bias: Some(0.10),
                frame_mean: Some(0.08),
                frame_p99: Some(0.40),
                frame_max: Some(0.70),
                frame_glob_bias: Some(0.02),
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: Some(0.75),
                geom_inliers: Some(180),
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["variant(geom=180,scale=1.00)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
        ];
        ws.yellow_groups = YellowGroups::new(&ws.yellow_alerts);
        ws.rebuild_filtered_yellow_indices();
        assert_eq!(ws.yellow_groups.len(), 2);
        let near_gid2 = ws.yellow_groups[0].id;
        let var_gid2 = ws.yellow_groups[1].id;
        ws.set_yellow_filter(Some(YellowCategory::NearIdentical));
        ws.set_yellow_member_decision(1, Decision::Discard).unwrap();
        let c_key = path_key(Path::new(r"F:\lib\img_c.jpg"));
        assert_eq!(
            ws.yellow_decisions
                .get(&(near_gid2, c_key.clone()))
                .copied(),
            Some(Decision::Discard)
        );
        assert_eq!(
            ws.yellow_decisions.get(&(var_gid2, c_key)).copied(),
            Some(Decision::Discard)
        );
        assert_eq!(ws.pending_yellow_discard_counts().0, 1);
        ws.set_yellow_filter(Some(YellowCategory::Variant));
        let b_idx = ws
            .active_yellow_group()
            .unwrap()
            .members
            .iter()
            .position(|m| m.path == Path::new(r"F:\lib\img_b.jpg"))
            .unwrap();
        assert!(
            ws.set_yellow_member_decision(b_idx, Decision::Discard)
                .is_err()
        );

        // Moving `img_c` from one queue and undoing it leaves no `Discard` behind in the other.
        let backend = TestBackend::default();
        for g in &mut ws.yellow_groups.list {
            for m in &mut g.members {
                let p = m.path.to_string_lossy().into_owned();
                m.content_hash_hex = crate::report::hex(&backend.put(&p, p.as_bytes()));
                ws.file_size_cache
                    .insert(path_key(&m.path), Some(p.len() as u64));
            }
        }
        let c_key = path_key(Path::new(r"F:\lib\img_c.jpg"));
        ws.set_yellow_filter(Some(YellowCategory::NearIdentical));
        let plan = ws
            .prepare_yellow_action_plan(ActionKind::MoveTo {
                dest_root: PathBuf::from(r"F:\moved"),
            })
            .unwrap();
        let outcome = actions::execute_plan(&backend, &plan, None).unwrap();
        ws.apply_action_outcome(&outcome).unwrap();
        assert!(ws.disposed_keys.contains(&c_key));
        ws.undo_batch_from_manifest(&backend, &outcome.manifest.batch_id, &outcome.manifest);
        assert!(!ws.disposed_keys.contains(&c_key));
        assert!(ws.yellow_decisions.is_empty());

        // Even with a stale mark, the last live copy of a group in another queue is never disposed
        // of: `img_c` is all that is left of `NearIdentical`.
        ws.disposed_keys
            .insert(path_key(Path::new(r"F:\lib\img_b.jpg")));
        ws.yellow_decisions
            .insert((var_gid2, c_key), Decision::Discard);
        ws.set_yellow_filter(Some(YellowCategory::Variant));
        assert!(
            ws.prepare_yellow_action_plan(ActionKind::RecycleBin)
                .is_err()
        );
    }

    #[test]
    fn ai_verdict_refines_similar_without_downgrading_near_or_variant() {
        let mk = |id: u64,
                  class: &str,
                  a: &str,
                  b: &str,
                  geom: Option<u32>,
                  cell_err: Option<f32>,
                  frame_mean: Option<f32>| StoredYellowAlert {
            id,
            class: class.into(),
            hash_a_hex: format!("{id:064x}"),
            hash_b_hex: format!("{:064x}", id + 1000),
            rep_a: PathBuf::from(a),
            rep_b: PathBuf::from(b),
            orient: 0,
            blocking_attrs: Vec::new(),
            sscd_cosine: Some(0.75),
            phash_best8: 16,
            cell_err,
            cell_bias: None,
            frame_mean,
            frame_p99: None,
            frame_max: None,
            frame_glob_bias: None,
            tone_mean: None,
            tone_p99: None,
            tone_max: None,
            tone_cell_err: None,
            frame_grad_cos: None,
            geom_inliers: geom,
            geom_same: None,
            ai_class: None,
            ai_confidence: None,
            ai_reason: None,
            ai_model: None,
            crop_ncc: None,
            crop_cover: None,
            reasons: vec![format!("{class}(sscd=0.750)")],
            from_unmerged_green: false,
            reviewed: false,
        };

        let mut ws = ReviewWorkspace::new(&WorkspaceConfig {
            cache_path: PathBuf::from("test-cache.sqlite"),
            model_path: None,
            session_path: None,
            lang: Lang::En,
        });
        ws.yellow_alerts = vec![
            mk(
                1,
                "similar",
                r"F:\lib\u1.jpg",
                r"F:\lib\u2.jpg",
                None,
                None,
                None,
            ),
            mk(
                2,
                "similar",
                r"F:\lib\c1.jpg",
                r"F:\lib\c2.jpg",
                None,
                None,
                None,
            ),
            mk(
                3,
                "similar",
                r"F:\lib\p1.jpg",
                r"F:\lib\p2.jpg",
                None,
                None,
                None,
            ),
            mk(
                4,
                "similar",
                r"F:\lib\l1.jpg",
                r"F:\lib\l2.jpg",
                None,
                None,
                None,
            ),
            mk(
                5,
                "near_identical",
                r"F:\lib\n1.jpg",
                r"F:\lib\n2.jpg",
                None,
                Some(0.01),
                Some(0.004),
            ),
            mk(
                6,
                "variant",
                r"F:\lib\v1.jpg",
                r"F:\lib\v2.jpg",
                Some(180),
                Some(0.15),
                Some(0.08),
            ),
            // 9: Strong geometry without pixel alignment (e.g. two cards in the same frame):
            // refinable, but never to `Unrelated`. Listed before 7 and 8 to check the order.
            mk(
                9,
                "variant",
                r"F:\lib\card1.jpg",
                r"F:\lib\card2.jpg",
                Some(180),
                Some(0.55),
                Some(0.20),
            ),
            // 10: As many matching points between different aspect ratios (`cell_err` not measured):
            // a crop of the same artwork, locked.
            mk(
                10,
                "variant",
                r"F:\lib\crop1.jpg",
                r"F:\lib\crop2.jpg",
                Some(180),
                None,
                None,
            ),
            // 7: Borderline low-geom Variant (e.g. shared watermark/desk, geom=24, no cell_err)
            // — eligible for AI refinement alongside Similar via `BorderlineVariant`.
            mk(
                7,
                "variant",
                r"F:\lib\wm1.jpg",
                r"F:\lib\wm2.jpg",
                Some(24),
                None,
                None,
            ),
            // 8: Borderline border-only grad Variant (e.g. comic panel border: cell_err=0.45,
            // grad=0.39, geom=None) — eligible for `BorderlineVariant` refinement.
            {
                let mut a = mk(
                    8,
                    "variant",
                    r"F:\lib\panel1.png",
                    r"F:\lib\panel2.png",
                    None,
                    Some(0.45),
                    Some(0.18),
                );
                a.frame_glob_bias = Some(0.02);
                a.frame_grad_cos = Some(0.39);
                a
            },
        ];
        ws.yellow_groups = YellowGroups::new(&ws.yellow_alerts);
        ws.rebuild_filtered_yellow_indices();
        assert_eq!(ws.yellow_category_counts(), [1, 5, 4, 0]);
        let targets = ws.collect_ai_review_targets(YellowCategory::Similar);
        assert_eq!(targets.len(), 7);
        assert!(!targets.iter().any(|t| t.0 == 6 || t.0 == 10));
        let last = targets.last().unwrap();
        assert_eq!(
            (last.0, last.5),
            (9, crate::ai::AiPairMode::BorderlineVariant)
        );
        assert!(
            targets
                .iter()
                .any(|t| t.0 == 7 && t.5 == crate::ai::AiPairMode::BorderlineVariant)
        );
        assert!(
            targets
                .iter()
                .any(|t| t.0 == 8 && t.5 == crate::ai::AiPairMode::BorderlineVariant)
        );

        // Pre-mark one member in NearIdentical so we verify decision preservation across rebuild.
        ws.set_yellow_filter(Some(YellowCategory::NearIdentical));
        ws.set_yellow_member_decision(1, Decision::Discard).unwrap();
        assert_eq!(ws.pending_yellow_discard_counts().0, 1);

        let verdict = |class, confidence, reason: &str| crate::ai::AiVerdict {
            class,
            confidence,
            reason: reason.into(),
            model: "qwen3-vl-8b".into(),
            prompt_version: 2,
        };

        // 1: Similar + Unrelated (0.95) -> Unrelated (hidden from All, shown in Unrelated filter).
        assert!(
            ws.apply_ai_verdict(
                1,
                &verdict(crate::ai::AiClass::Unrelated, 0.95, "Different characters")
            )
            .unwrap()
        );
        // 2: Similar + SameArtworkVariant (0.92) -> promoted to Variant.
        assert!(
            ws.apply_ai_verdict(
                2,
                &verdict(
                    crate::ai::AiClass::SameArtworkVariant,
                    0.92,
                    "Cropped version of same art"
                )
            )
            .unwrap()
        );
        // 3: Similar + SameCharacterDiffPose (0.95) -> stays Similar with [AI 95%] reason.
        assert!(
            !ws.apply_ai_verdict(
                3,
                &verdict(
                    crate::ai::AiClass::SameCharacterDiffPose,
                    0.95,
                    "Front vs back pose"
                )
            )
            .unwrap()
        );
        // 4: Similar + Unrelated with low confidence (0.50 < 0.70) -> stays Similar.
        assert!(
            !ws.apply_ai_verdict(
                4,
                &verdict(crate::ai::AiClass::Unrelated, 0.50, "Uncertain")
            )
            .unwrap()
        );
        // 5 & 6: ADR 0003 authority invariant — AI NEVER downgrades NearIdentical or pixel-aligned Variant.
        assert!(
            !ws.apply_ai_verdict(
                5,
                &verdict(crate::ai::AiClass::Unrelated, 0.99, "Hallucination")
            )
            .unwrap()
        );
        assert!(
            !ws.apply_ai_verdict(
                6,
                &verdict(crate::ai::AiClass::Unrelated, 0.99, "Hallucination")
            )
            .unwrap()
        );
        // 9: strong geometry only + Unrelated -> Similar, so it stays in the active review.
        assert!(
            ws.apply_ai_verdict(
                9,
                &verdict(crate::ai::AiClass::Unrelated, 0.99, "Two cards")
            )
            .unwrap()
        );
        // 7 & 8: Borderline low-geom / border-only Variants -> refine cleanly to Similar.
        assert!(
            ws.apply_ai_verdict(
                7,
                &verdict(
                    crate::ai::AiClass::SameSeriesTemplate,
                    0.94,
                    "Same card template"
                )
            )
            .unwrap()
        );
        assert!(
            ws.apply_ai_verdict(
                8,
                &verdict(
                    crate::ai::AiClass::SameSeriesTemplate,
                    0.95,
                    "Same comic panel border"
                )
            )
            .unwrap()
        );

        // Three `Unrelated` answers for alerts 1, 4 and 9, but only alert 1 left the active review.
        assert_eq!(
            ws.ai_outcome_counts(&HashSet::from([1, 2, 3, 4, 9])),
            [1, 1, 3]
        );

        ws.rebuild_yellow_groups_preserving_decisions();
        assert_eq!(ws.yellow_category_counts(), [1, 3, 5, 1]);
        // Pending Discard on NearIdentical survived the rebuild.
        assert_eq!(ws.pending_yellow_discard_counts().0, 1);
        // `All` filter excludes `Unrelated` (1 + 2 + 5 = 8 active groups).
        ws.set_yellow_filter(None);
        assert_eq!(ws.filtered_yellow_indices.len(), 9);
        // `Unrelated` filter shows the 1 demoted group with its `[AI 95%]` reason.
        ws.set_yellow_filter(Some(YellowCategory::Unrelated));
        assert_eq!(ws.filtered_yellow_indices.len(), 1);
        let unrel_group = ws.active_yellow_group().unwrap();
        assert!(unrel_group.members[1].reasons[0].starts_with("[AI 95%] Different characters"));
        // All originally eligible alerts now have `ai_reason` so re-collecting skips them.
        assert!(
            ws.collect_ai_review_targets(YellowCategory::Similar)
                .is_empty()
        );
    }
}
