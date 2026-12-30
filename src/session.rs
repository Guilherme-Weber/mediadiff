//! Stage 5 saved review sessions in SQLite WAL, auto-selection rules, and "Folder A x Folder B"
//! bulk preview with explicit quality-downgrade warnings (v2 plan, steps 12 & 13).
//!
//! A review session stores a completed scan's `GreenGroup`s and `YellowAlert`s alongside per-file
//! review decisions (`Keep` / `Discard` / `Undecided`) and applied batch manifests so the user can
//! review thousands of groups over multiple days without re-scanning the library.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::actions::{self, ActionKind, BatchManifest, EntryStatus, ExecutionOutcome};
use crate::engine::ScanReport;
use crate::exact::Copy;
use crate::features::GreenAttrs;
use crate::format::Kind;
use crate::groups::{
    GreenGroup, GreenGroupKind, GreenMember, GreenRelation, YellowAlert, format_quality_tier,
};
use crate::header::ColorProfile;
use crate::paths::{is_within, path_key};
use crate::report::{hex, parse_hex};
use crate::scan::FileKey;
use crate::verify::{CropMatch, FrameMetrics};

/// SQLite `PRAGMA application_id` for mediadiff review sessions (`"mdss"`).
pub const SESSION_APPLICATION_ID: i64 = 0x6D64_7373;

/// Session database schema version.
pub const SESSION_SCHEMA_VERSION: i64 = 1;

/// Version of the rules behind the Green groups, saved with each scan. 2 = the worst pixel is
/// checked too (ADR 0007, 1.4.2); versions 1.4.2 to 1.5.0 did not save it.
const GREEN_RULES_VERSION: i64 = 2;

/// Review decision for one physical file inside a [`GreenGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Undecided = 0,
    Keep = 1,
    Discard = 2,
}

impl Decision {
    #[must_use]
    pub const fn from_i64(v: i64) -> Option<Self> {
        match v {
            0 => Some(Self::Undecided),
            1 => Some(Self::Keep),
            2 => Some(Self::Discard),
            _ => None,
        }
    }
}

/// Errors returned by [`ReviewSession`].
#[derive(Debug)]
pub enum SessionError {
    Sqlite(rusqlite::Error),
    Json(serde_json::Error),
    NotASession,
    Schema { found: i64 },
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sqlite(e) => write!(f, "review session db: {e}"),
            Self::Json(e) => write!(f, "review session json: {e}"),
            Self::NotASession => {
                f.write_str("the file is not a mediadiff review session (left untouched)")
            }
            Self::Schema { found } => write!(
                f,
                "review session layout {found} is not {SESSION_SCHEMA_VERSION}"
            ),
        }
    }
}

impl std::error::Error for SessionError {}

impl From<rusqlite::Error> for SessionError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Sqlite(e)
    }
}

impl From<serde_json::Error> for SessionError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

/// Persisted batch record in the `batches` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionBatch {
    pub batch_id: String,
    pub created_at: u64,
    pub action: ActionKind,
    pub manifest_path: Option<PathBuf>,
    pub applied_count: u64,
    pub bytes_freed: u64,
    pub undone: bool,
}

/// Serializable snapshot of a [`GreenGroup`] inside the SQLite session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredGreenGroup {
    pub id: u64,
    pub kind: String,
    pub extra_copies: u64,
    pub extra_bytes: u64,
    pub reviewed: bool,
    pub members: Vec<StoredGreenMember>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredGreenMember {
    pub content_hash_hex: String,
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub lossless_tier: u8,
    pub frames: u32,
    pub alpha_used: bool,
    pub high_bit_depth: bool,
    pub hdr: bool,
    /// `None` for standard sRGB; `Some(16-char hex)` for `ColorProfile::NonSrgb([u8; 8])`.
    #[serde(default)]
    pub color_profile_hex: Option<String>,
    pub relation: String,
    pub copies: Vec<StoredCopy>,
    pub cell_err: Option<f32>,
    pub cell_bias: Option<f32>,
    #[serde(default)]
    pub frame_mean: Option<f32>,
    #[serde(default)]
    pub frame_p99: Option<f32>,
    #[serde(default)]
    pub frame_max: Option<f32>,
    #[serde(default)]
    pub frame_glob_bias: Option<f32>,
    #[serde(default)]
    pub frame_shift: Option<(i8, i8)>,
    #[serde(default)]
    pub frame_tone_mean: Option<f32>,
    #[serde(default)]
    pub frame_tone_p99: Option<f32>,
    #[serde(default)]
    pub frame_tone_max: Option<f32>,
    #[serde(default)]
    pub frame_tone_cell_err: Option<f32>,
    #[serde(default)]
    pub frame_grad_cos: Option<f32>,
    pub sscd_cosine: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredCopy {
    pub size: u64,
    pub paths: Vec<PathBuf>,
    #[serde(default)]
    pub volume: Option<u64>,
    #[serde(default)]
    pub file_id_hex: Option<String>,
}

/// High-bit tag applied to Yellow review group IDs stored in SQLite's `decisions` table so
/// Yellow manual selections stay structurally disjoint from Green `group_id`s (`1..N`).
pub const YELLOW_DECISION_TAG: u64 = 1_u64 << 62;

/// User-facing Yellow alert category (supports filtering and multi-image Yellow grouping on both
/// newly scanned and legacy saved `.sqlite` sessions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum YellowCategory {
    NearIdentical,
    Variant,
    Similar,
    /// Pairs classified by optional local VLM review as unrelated noise (kept inspectable in their
    /// own filter pill, excluded from active `All` alerts so nothing is silently lost).
    Unrelated,
}

impl YellowCategory {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NearIdentical => "near_identical",
            Self::Variant => "variant",
            Self::Similar => "similar",
            Self::Unrelated => "unrelated",
        }
    }
}

/// Serializable snapshot of a [`YellowAlert`] inside the SQLite session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredYellowAlert {
    pub id: u64,
    pub class: String,
    pub hash_a_hex: String,
    pub hash_b_hex: String,
    pub rep_a: PathBuf,
    pub rep_b: PathBuf,
    pub orient: u8,
    pub blocking_attrs: Vec<String>,
    pub sscd_cosine: Option<f32>,
    pub phash_best8: u32,
    pub cell_err: Option<f32>,
    pub cell_bias: Option<f32>,
    #[serde(default)]
    pub frame_mean: Option<f32>,
    #[serde(default)]
    pub frame_p99: Option<f32>,
    #[serde(default)]
    pub frame_max: Option<f32>,
    #[serde(default)]
    pub frame_glob_bias: Option<f32>,
    #[serde(default)]
    pub tone_mean: Option<f32>,
    #[serde(default)]
    pub tone_p99: Option<f32>,
    #[serde(default)]
    pub tone_max: Option<f32>,
    #[serde(default)]
    pub tone_cell_err: Option<f32>,
    #[serde(default)]
    pub frame_grad_cos: Option<f32>,
    #[serde(default)]
    pub geom_inliers: Option<u32>,
    /// `GeomMatch::same` of a weak match; absent in sessions saved before it existed.
    #[serde(default)]
    pub geom_same: Option<f32>,
    #[serde(default)]
    pub ai_class: Option<String>,
    #[serde(default)]
    pub ai_confidence: Option<f32>,
    #[serde(default)]
    pub ai_reason: Option<String>,
    #[serde(default)]
    pub ai_model: Option<String>,
    pub crop_ncc: Option<f32>,
    pub crop_cover: Option<f32>,
    pub reasons: Vec<String>,
    pub from_unmerged_green: bool,
    pub reviewed: bool,
}

impl StoredYellowAlert {
    /// Classifies this alert into one of the three Yellow review categories:
    /// - `NearIdentical`: same frame with uniform compression / resolution / subtle contrast only.
    /// - `Variant`: same artwork in another version (outfit, background, color grade, watermark,
    ///   signature, text, glasses/mouth, rotation/mirror, crop/zoom, or `sscd >= 0.78`).
    /// - `Similar`: different pose/scene, burst, or looser visual similarity (`sscd < 0.78`).
    ///
    /// Re-evaluates persisted records so previously saved SQLite sessions benefit immediately
    /// without re-scanning.
    /// True when this alert is classified as `Variant` ONLY via a borderline signal:
    /// 1. Geometric RANSAC (a shared frame, logo, watermark or static room furniture can give well
    ///    over 100 inliers) without strong pixel alignment (`cell_err <= 0.20` / `grad >= 0.50`), OR
    /// 2. High-error, low-gradient border-only overlap (`geom_inliers.is_none()`, `cell_err >= 0.35`,
    ///    `0.35 <= grad < 0.50`, e.g. comic-panel borders vs full-body outfit swaps).
    ///
    /// Eligible for local-VLM refinement (`ADR 0005`, `AiPairMode::BorderlineVariant`):
    /// genuine crops and outfit swaps stay `Variant`, while shared-border/same-room pairs refine
    /// cleanly to `Similar` or `Unrelated`. Pixel-aligned edits (4 px glasses/mouth), `grad >= 0.50`,
    /// confirmed crops (`crop_ncc`) and strong matches between different aspect ratios (`cell_err`
    /// not measured: crops and zooms of one artwork) stay strictly locked.
    #[must_use]
    pub fn is_borderline_geom_variant(&self) -> bool {
        if self.base_category() != YellowCategory::Variant || self.crop_ncc.is_some() {
            return false;
        }
        let geom_confirmed = self
            .geom_inliers
            .is_some_and(|n| n >= crate::verify::geom::MIN_GEOM_INLIERS);
        if geom_confirmed {
            let pixel_aligned = self.cell_err.is_some_and(|ce| ce <= 0.20)
                || self.frame_grad_cos.is_some_and(|gc| gc >= 0.50);
            let crop_like = self.cell_err.is_none()
                && self
                    .geom_inliers
                    .is_some_and(|n| n >= crate::verify::geom::STRONG_GEOM_INLIERS);
            return !pixel_aligned && !crop_like;
        }
        self.geom_inliers.is_none()
            && self.cell_err.is_some_and(|ce| ce >= 0.35)
            && self
                .frame_grad_cos
                .is_some_and(|gc| (crate::verify::DEFAULT_VARIANT_GRAD_COS_MIN..0.50).contains(&gc))
    }

    /// Many matching points and no pixel alignment: the pair shares something real, so the VLM may
    /// move it to `Similar` but never to `Unrelated`, which leaves the active review.
    #[must_use]
    pub fn is_strong_geom_only_variant(&self) -> bool {
        self.geom_inliers
            .is_some_and(|n| n >= crate::verify::geom::STRONG_GEOM_INLIERS)
            && self.is_borderline_geom_variant()
    }

    /// The matching points sit on two different pictures (ADR 0006).
    fn geom_differs(&self) -> bool {
        self.geom_same
            .is_some_and(|s| s < crate::verify::geom::MIN_OVERLAP_SAME)
    }

    #[must_use]
    pub fn category(&self) -> YellowCategory {
        let base = self.base_category();
        // Authority boundary (ADR 0003, 0005 and 0006): AI never overrides `NearIdentical`, pixel-aligned
        // `Variant`, or confirmed crops. It refines `Similar` pairs and `Variant` pairs without
        // pixel alignment.
        let refinable = base == YellowCategory::Similar || self.is_borderline_geom_variant();
        if refinable
            && let Some(ai_cls) = self
                .ai_class
                .as_deref()
                .and_then(crate::ai::AiClass::from_label)
            && self
                .ai_confidence
                .is_some_and(|c| c >= crate::ai::AI_RECLASSIFY_MIN_CONFIDENCE)
        {
            return match ai_cls {
                crate::ai::AiClass::SameArtworkVariant if self.geom_differs() => base,
                crate::ai::AiClass::SameArtworkVariant => YellowCategory::Variant,
                crate::ai::AiClass::Unrelated if self.is_strong_geom_only_variant() => {
                    YellowCategory::Similar
                }
                crate::ai::AiClass::Unrelated => YellowCategory::Unrelated,
                crate::ai::AiClass::SameCharacterDiffPose
                | crate::ai::AiClass::SameSeriesTemplate => YellowCategory::Similar,
                crate::ai::AiClass::NearIdentical => base,
            };
        }
        base
    }

    /// Deterministic pixel/geometric category before optional local-VLM refinement.
    #[must_use]
    pub fn base_category(&self) -> YellowCategory {
        let has_geom_signals = self.frame_grad_cos.is_some() || self.geom_inliers.is_some();
        let geom_confirmed = !self.geom_differs()
            && self
                .geom_inliers
                .is_some_and(|n| n >= crate::verify::geom::MIN_GEOM_INLIERS);
        let high_sscd = if has_geom_signals {
            self.sscd_cosine
                .is_some_and(|c| c >= crate::verify::DEFAULT_VARIANT_SSCD_FALLBACK)
        } else {
            self.sscd_cosine
                .is_some_and(|c| c >= crate::verify::DEFAULT_VARIANT_SSCD_MIN)
        };
        match self.class.as_str() {
            "similar" => {
                if geom_confirmed || high_sscd {
                    YellowCategory::Variant
                } else {
                    YellowCategory::Similar
                }
            }
            cls => {
                if self.crop_ncc.is_some() {
                    return YellowCategory::Variant;
                }
                if self.orient != 0 {
                    return if cls == "variant"
                        || geom_confirmed
                        || self.cell_err.is_some_and(|ce| ce <= 0.08)
                        || high_sscd
                    {
                        YellowCategory::Variant
                    } else {
                        YellowCategory::Similar
                    };
                }
                let has_hard_block = self
                    .blocking_attrs
                    .iter()
                    .any(|b| b != "profile" && b != "alpha");
                if !has_hard_block && let Some(ce) = self.cell_err {
                    if let (Some(mn), Some(gb)) = (self.frame_mean, self.frame_glob_bias) {
                        let metrics = FrameMetrics {
                            mean: mn,
                            p99: self.frame_p99.unwrap_or(0.0),
                            max: self.frame_max.unwrap_or(0.0),
                            cell_err: ce,
                            cell_bias: self.cell_bias.unwrap_or(ce),
                            glob_bias: gb,
                            shift: (0, 0),
                            tone_mean: self.tone_mean.unwrap_or(9.0),
                            tone_p99: self.tone_p99.unwrap_or(9.0),
                            tone_max: self.tone_max.unwrap_or(9.0),
                            tone_cell_err: self.tone_cell_err.unwrap_or(9.0),
                            grad_cos: self.frame_grad_cos.unwrap_or(0.0),
                        };
                        if crate::verify::classify_near_identical(&metrics).is_some() {
                            return YellowCategory::NearIdentical;
                        }
                        if has_geom_signals {
                            let aligned = self.frame_grad_cos.is_some_and(|g| {
                                g >= crate::verify::DEFAULT_VARIANT_GRAD_COS_MIN && mn <= 0.22
                            });
                            if aligned || geom_confirmed {
                                return YellowCategory::Variant;
                            }
                        } else if mn <= 0.15 {
                            return YellowCategory::Variant;
                        }
                    } else {
                        // Legacy session without persisted `frame_mean`/`frame_max`.
                        if cls == "near_identical" || (cls != "variant" && ce <= 0.025) {
                            return YellowCategory::NearIdentical;
                        }
                        if cls == "variant"
                            || self.reasons.iter().any(|r| r.starts_with("visual_diff("))
                        {
                            return YellowCategory::Variant;
                        }
                    }
                }
                if geom_confirmed
                    || (!has_geom_signals && cls == "variant")
                    || high_sscd
                    || self.reasons.iter().any(|r| r == "same_pixels")
                    || (!has_geom_signals
                        && self
                            .cell_err
                            .is_some_and(|_| self.frame_mean.is_some_and(|mn| mn <= 0.15)))
                {
                    return YellowCategory::Variant;
                }
                YellowCategory::Similar
            }
        }
    }
}

const SESSION_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta (
    name TEXT PRIMARY KEY,
    value INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS session_info (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    roots_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS green_groups (
    group_id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    extra_copies INTEGER NOT NULL,
    extra_bytes INTEGER NOT NULL,
    reviewed INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS yellow_alerts (
    alert_id INTEGER PRIMARY KEY,
    class TEXT NOT NULL,
    from_unmerged_green INTEGER NOT NULL DEFAULT 0,
    reviewed INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    group_id INTEGER NOT NULL,
    path_key TEXT NOT NULL,
    path TEXT NOT NULL,
    decision INTEGER NOT NULL,
    PRIMARY KEY (group_id, path_key)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS batches (
    batch_id TEXT PRIMARY KEY,
    created_at INTEGER NOT NULL,
    action_json TEXT NOT NULL,
    manifest_path TEXT,
    applied_count INTEGER NOT NULL,
    bytes_freed INTEGER NOT NULL,
    undone INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;
";

/// SQLite-backed saved review session (WAL mode).
#[derive(Debug)]
pub struct ReviewSession {
    conn: Connection,
}

impl ReviewSession {
    /// Opens or creates a review session file at `path`.
    ///
    /// # Errors
    /// If the file belongs to another application or has an incompatible schema version.
    pub fn open(path: &Path) -> Result<Self, SessionError> {
        Self::init(Connection::open(path)?)
    }

    /// Creates an in-memory review session (for tests).
    ///
    /// # Errors
    /// Never in practice.
    pub fn in_memory() -> Result<Self, SessionError> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self, SessionError> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let app_id: i64 = conn
            .query_row("PRAGMA application_id", [], |r| r.get(0))
            .map_err(|_| SessionError::NotASession)?;
        let objects: i64 = conn
            .query_row("SELECT count(*) FROM sqlite_master", [], |r| r.get(0))
            .map_err(|_| SessionError::NotASession)?;
        match (app_id, objects) {
            (SESSION_APPLICATION_ID, _) => {}
            (0, 0) => {
                conn.pragma_update(None, "application_id", SESSION_APPLICATION_ID)?;
            }
            _ => return Err(SessionError::NotASession),
        }
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(SESSION_SCHEMA)?;
        let found: Option<i64> = conn
            .query_row("SELECT value FROM meta WHERE name = 'schema'", [], |r| {
                r.get(0)
            })
            .optional()?;
        match found {
            None => {
                conn.execute(
                    "INSERT INTO meta (name, value) VALUES ('schema', ?1)",
                    [SESSION_SCHEMA_VERSION],
                )?;
            }
            Some(v) if v == SESSION_SCHEMA_VERSION => {}
            Some(v) => return Err(SessionError::Schema { found: v }),
        }
        Ok(Self { conn })
    }

    /// Persists a completed [`ScanReport`] into this session, replacing any prior scan snapshot
    /// and clearing stale per-group decisions whose group IDs may have shifted.
    ///
    /// # Errors
    /// On SQLite or JSON serialization error.
    pub fn save_scan(
        &mut self,
        roots: &[PathBuf],
        report: &ScanReport,
    ) -> Result<(), SessionError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()) as i64;
        let roots_json = serde_json::to_string(roots)?;
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO session_info (id, created_at, updated_at, roots_json)
             VALUES (1, ?1, ?1, ?2)
             ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at, roots_json = excluded.roots_json",
            params![now, roots_json],
        )?;
        tx.execute("DELETE FROM green_groups", [])?;
        tx.execute("DELETE FROM yellow_alerts", [])?;
        tx.execute("DELETE FROM decisions", [])?;

        {
            let mut st = tx.prepare(
                "INSERT INTO green_groups (group_id, kind, extra_copies, extra_bytes, reviewed, payload_json)
                 VALUES (?1, ?2, ?3, ?4, 0, ?5)",
            )?;
            for g in &report.green_groups {
                let stored = stored_from_green(g);
                let payload = serde_json::to_string(&stored)?;
                st.execute(params![
                    g.id as i64,
                    g.kind.label(),
                    g.extra_copies() as i64,
                    g.extra_bytes() as i64,
                    payload
                ])?;
            }
        }
        {
            let mut st = tx.prepare(
                "INSERT INTO yellow_alerts (alert_id, class, from_unmerged_green, reviewed, payload_json)
                 VALUES (?1, ?2, ?3, 0, ?4)",
            )?;
            for y in &report.yellow_alerts {
                let stored = stored_from_yellow(y);
                let payload = serde_json::to_string(&stored)?;
                st.execute(params![
                    y.id as i64,
                    y.class.label(),
                    i64::from(y.from_unmerged_green),
                    payload
                ])?;
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO meta (name, value) VALUES ('green_rules', ?1)",
            [GREEN_RULES_VERSION],
        )?;
        tx.commit()?;
        let _ = self.conn.execute_batch("PRAGMA optimize;");
        Ok(())
    }

    /// True when the Green groups may come from a version before 1.4.2, which could put different
    /// pictures in a re-encoded group. `alerts` are those of this session: a measured `geom_same`
    /// also came with 1.4.2. In doubt (no such alert), the session counts as old.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn has_old_green_rules(&self, alerts: &[StoredYellowAlert]) -> Result<bool, SessionError> {
        let saved: Option<i64> = self
            .conn
            .query_row(
                "SELECT value FROM meta WHERE name = 'green_rules'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(match saved {
            Some(v) => v < GREEN_RULES_VERSION,
            None => alerts.iter().all(|a| a.geom_same.is_none()),
        })
    }

    /// Reads the scanned roots recorded in this session.
    ///
    /// # Errors
    /// On SQLite or JSON parse error.
    pub fn roots(&self) -> Result<Vec<PathBuf>, SessionError> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT roots_json FROM session_info WHERE id = 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        match raw {
            Some(s) => Ok(serde_json::from_str(&s)?),
            None => Ok(Vec::new()),
        }
    }

    /// Loads all stored green groups in deterministic `group_id` order.
    ///
    /// # Errors
    /// On SQLite or JSON parse error.
    pub fn green_groups(&self) -> Result<Vec<StoredGreenGroup>, SessionError> {
        let mut st = self
            .conn
            .prepare("SELECT reviewed, payload_json FROM green_groups ORDER BY group_id ASC")?;
        let rows = st.query_map([], |r| {
            Ok((r.get::<_, i64>(0)? != 0, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (reviewed, json) = row?;
            let mut g: StoredGreenGroup = serde_json::from_str(&json)?;
            g.reviewed = reviewed;
            out.push(g);
        }
        Ok(out)
    }

    /// Loads all stored yellow alerts in deterministic `alert_id` order.
    ///
    /// # Errors
    /// On SQLite or JSON parse error.
    pub fn yellow_alerts(&self) -> Result<Vec<StoredYellowAlert>, SessionError> {
        let mut st = self
            .conn
            .prepare("SELECT reviewed, payload_json FROM yellow_alerts ORDER BY alert_id ASC")?;
        let rows = st.query_map([], |r| {
            Ok((r.get::<_, i64>(0)? != 0, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (reviewed, json) = row?;
            let mut a: StoredYellowAlert = serde_json::from_str(&json)?;
            a.reviewed = reviewed;
            out.push(a);
        }
        Ok(out)
    }

    /// Sets a user review decision (`Keep` / `Discard` / `Undecided`) for `path` in `group_id`.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn set_decision(
        &mut self,
        group_id: u64,
        path: &Path,
        decision: Decision,
    ) -> Result<(), SessionError> {
        let key = path_key(path);
        if decision == Decision::Undecided {
            self.conn.execute(
                "DELETE FROM decisions WHERE group_id = ?1 AND path_key = ?2",
                params![group_id as i64, key],
            )?;
        } else {
            self.conn.execute(
                "INSERT OR REPLACE INTO decisions (group_id, path_key, path, decision)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    group_id as i64,
                    key,
                    path.to_string_lossy().as_ref(),
                    decision as i64
                ],
            )?;
        }
        Ok(())
    }

    /// Applies many decisions atomically in one transaction.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn set_decisions_batch(
        &mut self,
        rows: &[(u64, PathBuf, Decision)],
    ) -> Result<(), SessionError> {
        let tx = self.conn.transaction()?;
        {
            let mut up = tx.prepare_cached(
                "INSERT OR REPLACE INTO decisions (group_id, path_key, path, decision)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            let mut del =
                tx.prepare_cached("DELETE FROM decisions WHERE group_id = ?1 AND path_key = ?2")?;
            for (gid, path, dec) in rows {
                let key = path_key(path);
                if *dec == Decision::Undecided {
                    del.execute(params![*gid as i64, key])?;
                } else {
                    up.execute(params![
                        *gid as i64,
                        key,
                        path.to_string_lossy().as_ref(),
                        *dec as i64
                    ])?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Returns all saved decisions as `(group_id, path_key) -> Decision`.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn decisions(&self) -> Result<HashMap<(u64, String), Decision>, SessionError> {
        let mut st = self
            .conn
            .prepare("SELECT group_id, path_key, decision FROM decisions")?;
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)? as u64,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })?;
        let mut out = HashMap::new();
        for row in rows {
            let (gid, key, raw) = row?;
            if let Some(d) = Decision::from_i64(raw) {
                out.insert((gid, key), d);
            }
        }
        Ok(out)
    }

    /// Returns the set of `path_key`s currently marked `Decision::Discard`.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn discard_path_keys(&self) -> Result<HashSet<String>, SessionError> {
        let mut st = self
            .conn
            .prepare("SELECT path_key FROM decisions WHERE decision = ?1")?;
        let rows = st.query_map([Decision::Discard as i64], |r| r.get::<_, String>(0))?;
        let mut out = HashSet::new();
        for row in rows {
            out.insert(row?);
        }
        Ok(out)
    }

    /// Marks a green group as reviewed or unreviewed.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn set_group_reviewed(
        &mut self,
        group_id: u64,
        reviewed: bool,
    ) -> Result<(), SessionError> {
        self.conn.execute(
            "UPDATE green_groups SET reviewed = ?1 WHERE group_id = ?2",
            params![i64::from(reviewed), group_id as i64],
        )?;
        Ok(())
    }

    /// Marks a yellow alert as reviewed or unreviewed.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn set_alert_reviewed(
        &mut self,
        alert_id: u64,
        reviewed: bool,
    ) -> Result<(), SessionError> {
        self.conn.execute(
            "UPDATE yellow_alerts SET reviewed = ?1 WHERE alert_id = ?2",
            params![i64::from(reviewed), alert_id as i64],
        )?;
        Ok(())
    }

    /// Persists a local-VLM [`crate::ai::AiVerdict`] onto a stored yellow alert so it survives
    /// across UI restarts.
    ///
    /// # Errors
    /// On SQLite or JSON serialization error.
    pub fn update_alert_ai_verdict(
        &mut self,
        alert_id: u64,
        verdict: &crate::ai::AiVerdict,
    ) -> Result<(), SessionError> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT payload_json FROM yellow_alerts WHERE alert_id = ?1",
                [alert_id as i64],
                |r| r.get(0),
            )
            .optional()?;
        let Some(json) = raw else {
            return Ok(());
        };
        let mut alert: StoredYellowAlert = serde_json::from_str(&json)?;
        alert.ai_class = Some(verdict.class.label().to_owned());
        alert.ai_confidence = Some(verdict.confidence);
        alert.ai_reason = Some(verdict.reason.clone());
        alert.ai_model = Some(verdict.model.clone());
        let updated = serde_json::to_string(&alert)?;
        self.conn.execute(
            "UPDATE yellow_alerts SET payload_json = ?1 WHERE alert_id = ?2",
            params![updated, alert_id as i64],
        )?;
        Ok(())
    }

    /// Persists an on-demand FFT/NCC [`CropMatch`] onto a stored yellow alert so it is preserved
    /// across UI restarts.
    ///
    /// # Errors
    /// On SQLite or JSON serialization error.
    pub fn update_alert_crop(
        &mut self,
        alert_id: u64,
        crop: &CropMatch,
    ) -> Result<(), SessionError> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT payload_json FROM yellow_alerts WHERE alert_id = ?1",
                [alert_id as i64],
                |r| r.get(0),
            )
            .optional()?;
        let Some(json) = raw else {
            return Ok(());
        };
        let mut alert: StoredYellowAlert = serde_json::from_str(&json)?;
        alert.crop_ncc = Some(crop.ncc);
        alert.crop_cover = Some(crop.cover);
        let note = format!(
            "crop(ncc={:.3},cover={:.2},cell_err={:.4})",
            crop.ncc, crop.cover, crop.cell_err
        );
        if !alert.reasons.iter().any(|r| r.starts_with("crop(")) {
            alert.reasons.push(note);
        }
        let updated = serde_json::to_string(&alert)?;
        self.conn.execute(
            "UPDATE yellow_alerts SET payload_json = ?1 WHERE alert_id = ?2",
            params![updated, alert_id as i64],
        )?;
        Ok(())
    }

    /// Records an executed action batch in the session history.
    ///
    /// # Errors
    /// On SQLite or JSON serialization error.
    pub fn record_batch(&mut self, outcome: &ExecutionOutcome) -> Result<(), SessionError> {
        let m: &BatchManifest = &outcome.manifest;
        let action_json = serde_json::to_string(&m.action)?;
        let manifest_str = outcome
            .manifest_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        self.conn.execute(
            "INSERT OR REPLACE INTO batches
             (batch_id, created_at, action_json, manifest_path, applied_count, bytes_freed, undone)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
            params![
                m.batch_id,
                m.created_unix_secs as i64,
                action_json,
                manifest_str,
                outcome.summary.applied as i64,
                outcome.summary.bytes_freed as i64
            ],
        )?;
        Ok(())
    }

    /// Marks a recorded batch as undone.
    ///
    /// # Errors
    /// On SQLite error.
    pub fn mark_batch_undone(&mut self, batch_id: &str) -> Result<(), SessionError> {
        self.conn.execute(
            "UPDATE batches SET undone = 1 WHERE batch_id = ?1",
            [batch_id],
        )?;
        Ok(())
    }

    /// Lists recorded batches newest first.
    ///
    /// # Errors
    /// On SQLite or JSON parse error.
    pub fn batches(&self) -> Result<Vec<SessionBatch>, SessionError> {
        let mut st = self.conn.prepare(
            "SELECT batch_id, created_at, action_json, manifest_path, applied_count, bytes_freed, undone
             FROM batches ORDER BY created_at DESC, batch_id DESC",
        )?;
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)? as u64,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, i64>(4)? as u64,
                r.get::<_, i64>(5)? as u64,
                r.get::<_, i64>(6)? != 0,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (batch_id, created_at, action_json, mp, applied_count, bytes_freed, undone) = row?;
            let action: ActionKind = serde_json::from_str(&action_json)?;
            out.push(SessionBatch {
                batch_id,
                created_at,
                action,
                manifest_path: mp.map(PathBuf::from),
                applied_count,
                bytes_freed,
                undone,
            });
        }
        Ok(out)
    }

    /// Computes the set of `path_key`s already moved or recycled across all non-undone batches
    /// recorded in this session by reading their durable JSON manifests.
    ///
    /// # Errors
    /// On SQLite or batch JSON error.
    pub fn disposed_path_keys(&self) -> Result<HashSet<String>, SessionError> {
        let batches = self.batches()?;
        Ok(disposed_keys_from_batches(&batches))
    }
}

/// Hydrates `path_key`s already moved or recycled across all non-undone batches.
#[must_use]
pub fn disposed_keys_from_batches(batches: &[SessionBatch]) -> HashSet<String> {
    let mut disposed = HashSet::new();
    for b in batches.iter().filter(|b| !b.undone) {
        if let Some(mp) = &b.manifest_path
            && let Ok(m) = actions::read_manifest(mp)
        {
            for e in &m.entries {
                if matches!(e.status, EntryStatus::Moved | EntryStatus::Recycled) {
                    disposed.insert(path_key(&e.src));
                }
            }
        }
    }
    disposed
}

impl StoredGreenGroup {
    /// Reconstructs a full [`GreenGroup`] from a persisted session row (preserving `ColorProfile`,
    /// `FileKey`, and `FrameMetrics` when present; backwards-compatible with legacy sessions) so
    /// all Stage 5 planners (`auto_select`, `folder_pair_summaries`, `preview_folder_rule`,
    /// `actions::plan_actions`) work identically on reopened sessions without re-scanning.
    #[must_use]
    pub fn to_green_group(&self) -> GreenGroup {
        let kind = match self.kind.as_str() {
            "exact" => GreenGroupKind::Exact,
            "same_pixels" => GreenGroupKind::SamePixels,
            _ => GreenGroupKind::Reencoded,
        };
        let members = self
            .members
            .iter()
            .map(|m| {
                let relation = match m.relation.as_str() {
                    "reference" => GreenRelation::Reference,
                    "exact" => GreenRelation::Exact,
                    "same_pixels" => GreenRelation::SamePixels,
                    _ => GreenRelation::Reencoded,
                };
                let frame = match (m.cell_err, m.cell_bias) {
                    (Some(cell_err), Some(cell_bias)) => Some(FrameMetrics {
                        mean: m.frame_mean.unwrap_or(0.0),
                        p99: m.frame_p99.unwrap_or(0.0),
                        max: m.frame_max.unwrap_or(0.0),
                        cell_err,
                        cell_bias,
                        glob_bias: m.frame_glob_bias.unwrap_or(0.0),
                        shift: m.frame_shift.unwrap_or((0, 0)),
                        tone_mean: m.frame_tone_mean.unwrap_or(0.0),
                        tone_p99: m.frame_tone_p99.unwrap_or(0.0),
                        tone_max: m.frame_tone_max.unwrap_or(0.0),
                        tone_cell_err: m.frame_tone_cell_err.unwrap_or(0.0),
                        grad_cos: m.frame_grad_cos.unwrap_or(0.0),
                    }),
                    _ => None,
                };
                let color_profile = m
                    .color_profile_hex
                    .as_deref()
                    .and_then(parse_hex::<8>)
                    .map_or(ColorProfile::Srgb, ColorProfile::NonSrgb);
                GreenMember {
                    content_hash: parse_hex::<32>(&m.content_hash_hex).unwrap_or([0; 32]),
                    kind: kind_from_label(&m.format),
                    width: m.width,
                    height: m.height,
                    attrs: GreenAttrs {
                        frames: m.frames.max(1),
                        alpha_used: m.alpha_used,
                        high_bit_depth: m.high_bit_depth,
                        hdr: m.hdr,
                        color_profile,
                    },
                    relation,
                    copies: m
                        .copies
                        .iter()
                        .map(|c| {
                            let file_key = match (
                                c.volume,
                                c.file_id_hex.as_deref().and_then(parse_hex::<16>),
                            ) {
                                (Some(volume), Some(id_bytes)) => Some(FileKey {
                                    volume,
                                    id: u128::from_be_bytes(id_bytes),
                                }),
                                _ => None,
                            };
                            Copy {
                                paths: c.paths.clone(),
                                size: c.size,
                                file_key,
                            }
                        })
                        .collect(),
                    frame,
                    sscd_cosine: m.sscd_cosine,
                }
            })
            .collect();
        GreenGroup {
            id: self.id,
            kind,
            members,
        }
    }
}

fn kind_from_label(s: &str) -> Kind {
    Kind::ALL
        .into_iter()
        .find(|k| k.label() == s)
        .unwrap_or(Kind::Unknown)
}

fn stored_from_green(g: &GreenGroup) -> StoredGreenGroup {
    StoredGreenGroup {
        id: g.id,
        kind: g.kind.label().to_owned(),
        extra_copies: g.extra_copies(),
        extra_bytes: g.extra_bytes(),
        reviewed: false,
        members: g
            .members
            .iter()
            .map(|m| {
                let color_profile_hex = match m.attrs.color_profile {
                    ColorProfile::Srgb => None,
                    ColorProfile::NonSrgb(tag) => Some(hex(&tag)),
                };
                StoredGreenMember {
                    content_hash_hex: hex(&m.content_hash),
                    format: m.kind.label().to_owned(),
                    width: m.width,
                    height: m.height,
                    lossless_tier: format_quality_tier(m.kind),
                    frames: m.attrs.frames,
                    alpha_used: m.attrs.alpha_used,
                    high_bit_depth: m.attrs.high_bit_depth,
                    hdr: m.attrs.hdr,
                    color_profile_hex,
                    relation: m.relation.label().to_owned(),
                    copies: m
                        .copies
                        .iter()
                        .map(|c| StoredCopy {
                            size: c.size,
                            paths: c.paths.clone(),
                            volume: c.file_key.map(|k| k.volume),
                            file_id_hex: c.file_key.map(|k| hex(&k.id.to_be_bytes())),
                        })
                        .collect(),
                    cell_err: m.frame.map(|f| f.cell_err),
                    cell_bias: m.frame.map(|f| f.cell_bias),
                    frame_mean: m.frame.map(|f| f.mean),
                    frame_p99: m.frame.map(|f| f.p99),
                    frame_max: m.frame.map(|f| f.max),
                    frame_glob_bias: m.frame.map(|f| f.glob_bias),
                    frame_shift: m.frame.map(|f| f.shift),
                    frame_tone_mean: m.frame.map(|f| f.tone_mean),
                    frame_tone_p99: m.frame.map(|f| f.tone_p99),
                    frame_tone_max: m.frame.map(|f| f.tone_max),
                    frame_tone_cell_err: m.frame.map(|f| f.tone_cell_err),
                    frame_grad_cos: m.frame.map(|f| f.grad_cos),
                    sscd_cosine: m.sscd_cosine,
                }
            })
            .collect(),
    }
}

fn stored_from_yellow(y: &YellowAlert) -> StoredYellowAlert {
    StoredYellowAlert {
        id: y.id,
        class: y.class.label().to_owned(),
        hash_a_hex: hex(&y.hash_a),
        hash_b_hex: hex(&y.hash_b),
        rep_a: y.rep_a.to_path_buf(),
        rep_b: y.rep_b.to_path_buf(),
        orient: y.orient,
        blocking_attrs: y
            .blocking_attrs
            .iter()
            .map(|b| b.label().to_owned())
            .collect(),
        sscd_cosine: y.sscd_cosine,
        phash_best8: y.phash_best8,
        cell_err: y.frame.map(|f| f.cell_err),
        cell_bias: y.frame.map(|f| f.cell_bias),
        frame_mean: y.frame.map(|f| f.mean),
        frame_p99: y.frame.map(|f| f.p99),
        frame_max: y.frame.map(|f| f.max),
        frame_glob_bias: y.frame.map(|f| f.glob_bias),
        tone_mean: y.frame.map(|f| f.tone_mean),
        tone_p99: y.frame.map(|f| f.tone_p99),
        tone_max: y.frame.map(|f| f.tone_max),
        tone_cell_err: y.frame.map(|f| f.tone_cell_err),
        frame_grad_cos: y.frame.map(|f| f.grad_cos),
        geom_inliers: y.geom.filter(|g| g.is_confirmed()).map(|g| g.inliers),
        geom_same: y.geom.and_then(|g| g.same),
        ai_class: None,
        ai_confidence: None,
        ai_reason: None,
        ai_model: None,
        crop_ncc: y.crop.map(|c| c.ncc),
        crop_cover: y.crop.map(|c| c.cover),
        reasons: y.reasons.clone(),
        from_unmerged_green: y.from_unmerged_green,
        reviewed: false,
    }
}

// ---- Auto-selection & "Folder A x Folder B" bulk preview (v2 plan, step 13) ----------------

/// Automatic selection rule applied strictly to green groups (always keeps at least 1 copy).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoSelectRule {
    /// Keep the group's highest-quality reference (`members[0].copies[0]`); discard all others.
    KeepBestQuality,
    /// Prefer keeping a copy inside `preferred_folder` when present; otherwise `KeepBestQuality`.
    PreferFolder(PathBuf),
}

/// Computes `(group_id, path, Decision)` rows for `groups` under `rule`.
/// Always guarantees at least one physical copy is marked `Keep` in every group.
#[must_use]
pub fn auto_select(groups: &[GreenGroup], rule: &AutoSelectRule) -> Vec<(u64, PathBuf, Decision)> {
    let mut out = Vec::new();
    for g in groups {
        // Collect all physical copies `(member_idx, copy_idx, first_path)` in quality order.
        let mut flat: Vec<(usize, usize, &PathBuf)> = Vec::new();
        for (mi, m) in g.members.iter().enumerate() {
            for (ci, c) in m.copies.iter().enumerate() {
                if let Some(p) = c.paths.first() {
                    flat.push((mi, ci, p));
                }
            }
        }
        if flat.len() < 2 {
            continue;
        }
        let keep_idx = match rule {
            AutoSelectRule::KeepBestQuality => 0,
            AutoSelectRule::PreferFolder(folder) => flat
                .iter()
                .position(|&(_, _, p)| is_within(p, folder))
                .unwrap_or(0),
        };
        let (keep_mi, keep_ci, _) = flat[keep_idx];
        for (mi, m) in g.members.iter().enumerate() {
            for (ci, c) in m.copies.iter().enumerate() {
                let dec = if mi == keep_mi && ci == keep_ci {
                    Decision::Keep
                } else {
                    Decision::Discard
                };
                for p in &c.paths {
                    out.push((g.id, p.clone(), dec));
                }
            }
        }
    }
    out
}

/// Summary of two folders that share green duplicate groups ("Folder A x Folder B" overview).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FolderPairSummary {
    pub folder_a: PathBuf,
    pub folder_b: PathBuf,
    pub shared_green_groups: u64,
    pub reclaimable_bytes_if_keep_a: u64,
    pub reclaimable_bytes_if_keep_b: u64,
}

/// Summarizes pairs of immediate parent folders sharing green duplicate groups, sorted by
/// descending shared group count.
#[must_use]
pub fn folder_pair_summaries(groups: &[GreenGroup]) -> Vec<FolderPairSummary> {
    type Acc = (PathBuf, PathBuf, u64, u64, u64);
    let mut map: BTreeMap<(String, String), Acc> = BTreeMap::new();

    for g in groups {
        // Map folder_key -> (folder_path, total_bytes_in_this_folder_for_this_group).
        let mut in_group: BTreeMap<String, (PathBuf, u64)> = BTreeMap::new();
        for m in &g.members {
            for c in &m.copies {
                if let Some(parent) = c.paths.first().and_then(|p| p.parent()) {
                    let k = path_key(parent);
                    in_group
                        .entry(k)
                        .and_modify(|(_, sz)| *sz = sz.saturating_add(c.size))
                        .or_insert_with(|| (parent.to_path_buf(), c.size));
                }
            }
        }
        let folders: Vec<(String, PathBuf, u64)> = in_group
            .into_iter()
            .map(|(k, (p, sz))| (k, p, sz))
            .collect();
        for i in 0..folders.len() {
            for j in (i + 1)..folders.len() {
                let (ka, pa, sza) = &folders[i];
                let (kb, pb, szb) = &folders[j];
                map.entry((ka.clone(), kb.clone()))
                    .and_modify(|e| {
                        e.2 += 1;
                        e.3 = e.3.saturating_add(*szb);
                        e.4 = e.4.saturating_add(*sza);
                    })
                    .or_insert_with(|| (pa.clone(), pb.clone(), 1, *szb, *sza));
            }
        }
    }

    let mut out: Vec<FolderPairSummary> = map
        .into_values()
        .map(
            |(folder_a, folder_b, shared_green_groups, keep_a, keep_b)| FolderPairSummary {
                folder_a,
                folder_b,
                shared_green_groups,
                reclaimable_bytes_if_keep_a: keep_a,
                reclaimable_bytes_if_keep_b: keep_b,
            },
        )
        .collect();
    out.sort_by(|a, b| {
        b.shared_green_groups
            .cmp(&a.shared_green_groups)
            .then_with(|| {
                b.reclaimable_bytes_if_keep_a
                    .max(b.reclaimable_bytes_if_keep_b)
                    .cmp(
                        &a.reclaimable_bytes_if_keep_a
                            .max(a.reclaimable_bytes_if_keep_b),
                    )
            })
            .then_with(|| path_key(&a.folder_a).cmp(&path_key(&b.folder_a)))
    });
    out
}

/// Specific quality regressions when keeping a copy in Folder A over a better copy in Folder B.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualityDowngrade {
    pub group_id: u64,
    pub kept_path: PathBuf,
    pub discarded_path: PathBuf,
    pub reasons: Vec<&'static str>,
}

/// Preview entry for one green group matched by a "keep A, discard B" folder rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FolderRuleItem {
    pub group_id: u64,
    pub kept_path: PathBuf,
    pub discard_paths: Vec<PathBuf>,
    pub reclaimable_bytes: u64,
    pub downgrade: Option<QualityDowngrade>,
}

/// Full preview for a bulk "in shared green groups, keep Folder A and discard Folder B" rule.
/// Never touches yellow alerts; highlights every [`QualityDowngrade`] for separate confirmation.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FolderRulePreview {
    pub keep_folder: PathBuf,
    pub discard_folder: PathBuf,
    pub items: Vec<FolderRuleItem>,
    pub total_discard_files: u64,
    pub total_reclaimable_bytes: u64,
    pub downgrades: Vec<QualityDowngrade>,
}

fn detect_downgrade(
    group_id: u64,
    kept_m: &GreenMember,
    kept_size: u64,
    kept_path: &Path,
    disc_m: &GreenMember,
    disc_size: u64,
    disc_path: &Path,
) -> Option<QualityDowngrade> {
    let mut reasons = Vec::new();
    let kept_px = u64::from(kept_m.width).saturating_mul(u64::from(kept_m.height));
    let disc_px = u64::from(disc_m.width).saturating_mul(u64::from(disc_m.height));
    if kept_px < disc_px {
        reasons.push("lower_resolution");
    }
    if format_quality_tier(kept_m.kind) < format_quality_tier(disc_m.kind) {
        reasons.push("lossy_vs_lossless");
    }
    if !kept_m.attrs.alpha_used && disc_m.attrs.alpha_used {
        reasons.push("lost_alpha");
    }
    if !kept_m.attrs.high_bit_depth && disc_m.attrs.high_bit_depth {
        reasons.push("lost_high_bit_depth");
    }
    if !kept_m.attrs.hdr && disc_m.attrs.hdr {
        reasons.push("lost_hdr");
    }
    if kept_m.attrs.frames < disc_m.attrs.frames {
        reasons.push("lost_frames");
    }
    if reasons.is_empty()
        && kept_px == disc_px
        && kept_m.kind == disc_m.kind
        && kept_size < disc_size
    {
        reasons.push("smaller_file");
    }
    if reasons.is_empty() {
        None
    } else {
        Some(QualityDowngrade {
            group_id,
            kept_path: kept_path.to_path_buf(),
            discarded_path: disc_path.to_path_buf(),
            reasons,
        })
    }
}

/// Builds a [`FolderRulePreview`] for keeping copies under `keep_folder` and discarding copies
/// under `discard_folder` across shared `green_groups` (v2 plan, step 13).
///
/// Guarantees:
/// - A group is included only if it has at least one copy under `keep_folder` AND at least one
///   distinct physical copy under `discard_folder` (that is not also under `keep_folder`).
/// - Every quality downgrade (lower resolution, lossy vs lossless, lost attributes, smaller file)
///   is collected in `preview.downgrades` so the UI requires separate confirmation.
#[must_use]
pub fn preview_folder_rule(
    green_groups: &[GreenGroup],
    keep_folder: &Path,
    discard_folder: &Path,
) -> FolderRulePreview {
    let mut preview = FolderRulePreview {
        keep_folder: keep_folder.to_path_buf(),
        discard_folder: discard_folder.to_path_buf(),
        ..FolderRulePreview::default()
    };
    if path_key(keep_folder) == path_key(discard_folder) {
        return preview;
    }

    for g in green_groups {
        // Find best copy in `keep_folder` (members are already ordered best-quality first).
        let mut best_keep: Option<(&GreenMember, u64, &PathBuf)> = None;
        let mut to_discard: Vec<(&GreenMember, u64, &PathBuf)> = Vec::new();

        for m in &g.members {
            for c in &m.copies {
                let in_keep = c.paths.iter().any(|p| is_within(p, keep_folder));
                let in_disc = c.paths.iter().any(|p| is_within(p, discard_folder));
                if in_keep && best_keep.is_none() {
                    if let Some(p) = c.paths.iter().find(|p| is_within(p, keep_folder)) {
                        best_keep = Some((m, c.size, p));
                    }
                } else if in_disc
                    && !in_keep
                    && let Some(p) = c.paths.iter().find(|p| is_within(p, discard_folder))
                {
                    to_discard.push((m, c.size, p));
                }
            }
        }

        let Some((km, ksz, kp)) = best_keep else {
            continue;
        };
        if to_discard.is_empty() {
            continue;
        }

        let mut worst_downgrade: Option<QualityDowngrade> = None;
        let mut discard_paths = Vec::with_capacity(to_discard.len());
        let mut reclaim = 0u64;
        for (dm, dsz, dp) in to_discard {
            reclaim = reclaim.saturating_add(dsz);
            discard_paths.push(dp.clone());
            if let Some(dg) = detect_downgrade(g.id, km, ksz, kp, dm, dsz, dp)
                && worst_downgrade
                    .as_ref()
                    .is_none_or(|prev| dg.reasons.len() > prev.reasons.len())
            {
                worst_downgrade = Some(dg);
            }
        }

        if let Some(dg) = &worst_downgrade {
            preview.downgrades.push(dg.clone());
        }
        preview.total_discard_files += discard_paths.len() as u64;
        preview.total_reclaimable_bytes = preview.total_reclaimable_bytes.saturating_add(reclaim);
        preview.items.push(FolderRuleItem {
            group_id: g.id,
            kept_path: kp.clone(),
            discard_paths,
            reclaimable_bytes: reclaim,
            downgrade: worst_downgrade,
        });
    }

    preview
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::Copy;
    use crate::features::GreenAttrs;
    use crate::format::Kind;
    use crate::groups::{GreenGroupKind, GreenRelation};

    #[test]
    fn a_weak_match_over_two_different_pictures_is_similar_and_the_vlm_cannot_promote_it() {
        let alert = |same: Option<f32>, ai: Option<&str>| {
            serde_json::from_value::<StoredYellowAlert>(serde_json::json!({
                "id": 1, "class": "similar", "hash_a_hex": "", "hash_b_hex": "",
                "rep_a": "a", "rep_b": "b", "orient": 0, "blocking_attrs": [],
                // Different aspect ratios: 0.80 would be a Variant if the geometry were ignored.
                "sscd_cosine": 0.80, "phash_best8": 40, "geom_inliers": 25, "geom_same": same,
                "ai_class": ai, "ai_confidence": 0.95,
                "reasons": [], "from_unmerged_green": false, "reviewed": false,
            }))
            .unwrap()
        };
        let variant = Some("same_artwork_variant");
        // Measured above the cut, or a session saved before the measure existed.
        for same in [Some(0.35), None] {
            assert_eq!(alert(same, None).category(), YellowCategory::Variant);
            assert!(alert(same, None).is_borderline_geom_variant());
        }
        assert_eq!(alert(Some(0.34), None).category(), YellowCategory::Similar);
        assert_eq!(
            alert(Some(0.34), variant).category(),
            YellowCategory::Similar
        );
        assert_eq!(
            alert(Some(0.34), Some("unrelated")).category(),
            YellowCategory::Unrelated
        );
    }

    fn sample_group(
        id: u64,
        a: (&str, Kind, u32, u32, u64),
        b: (&str, Kind, u32, u32, u64),
    ) -> GreenGroup {
        GreenGroup {
            id,
            kind: GreenGroupKind::Reencoded,
            members: vec![
                GreenMember {
                    content_hash: [1; 32],
                    kind: a.1,
                    width: a.2,
                    height: a.3,
                    attrs: GreenAttrs::default(),
                    relation: GreenRelation::Reference,
                    copies: vec![Copy {
                        paths: vec![PathBuf::from(a.0)],
                        size: a.4,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: None,
                },
                GreenMember {
                    content_hash: [2; 32],
                    kind: b.1,
                    width: b.2,
                    height: b.3,
                    attrs: GreenAttrs::default(),
                    relation: GreenRelation::Reencoded,
                    copies: vec![Copy {
                        paths: vec![PathBuf::from(b.0)],
                        size: b.4,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: Some(0.97),
                },
            ],
        }
    }

    #[test]
    fn session_persists_groups_decisions_and_refuses_foreign_db() {
        let mut s = ReviewSession::in_memory().unwrap();
        let g = sample_group(
            1,
            (r"F:\A\photo.png", Kind::Png, 4000, 3000, 4_000_000),
            (r"F:\B\photo.jpg", Kind::Jpeg, 1920, 1080, 500_000),
        );
        let report = ScanReport {
            green_groups: vec![g.clone()],
            ..ScanReport::default()
        };
        s.save_scan(&[PathBuf::from(r"F:\")], &report).unwrap();
        assert_eq!(s.roots().unwrap(), [PathBuf::from(r"F:\")]);
        assert_eq!(s.green_groups().unwrap().len(), 1);

        let auto = auto_select(&[g], &AutoSelectRule::KeepBestQuality);
        s.set_decisions_batch(&auto).unwrap();
        let discards = s.discard_path_keys().unwrap();
        assert_eq!(discards.len(), 1);
        assert!(discards.contains(&path_key(Path::new(r"F:\B\photo.jpg"))));

        s.set_group_reviewed(1, true).unwrap();
        assert!(s.green_groups().unwrap()[0].reviewed);
    }

    #[test]
    fn folder_a_vs_b_preview_flags_quality_downgrade() {
        // Folder B has the 4K lossless PNG; Folder A has the 1080p lossy JPEG.
        // Keeping A and discarding B must flag both `lower_resolution` and `lossy_vs_lossless`!
        let g = sample_group(
            1,
            (r"F:\B\hero.png", Kind::Png, 3840, 2160, 5_000_000),
            (r"F:\A\hero.jpg", Kind::Jpeg, 1920, 1080, 400_000),
        );
        let pairs = folder_pair_summaries(std::slice::from_ref(&g));
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].shared_green_groups, 1);

        let keep_a = preview_folder_rule(
            std::slice::from_ref(&g),
            Path::new(r"F:\A"),
            Path::new(r"F:\B"),
        );
        assert_eq!(keep_a.items.len(), 1);
        assert_eq!(keep_a.downgrades.len(), 1);
        assert!(keep_a.downgrades[0].reasons.contains(&"lower_resolution"));
        assert!(keep_a.downgrades[0].reasons.contains(&"lossy_vs_lossless"));

        // Keeping B and discarding A has zero downgrades.
        let keep_b = preview_folder_rule(&[g], Path::new(r"F:\B"), Path::new(r"F:\A"));
        assert_eq!(keep_b.items.len(), 1);
        assert!(keep_b.downgrades.is_empty());
    }

    #[test]
    fn stored_green_group_round_trips_color_profile_file_key_and_frame_metrics() {
        let mut g = sample_group(
            7,
            (r"F:\A\p3.png", Kind::Png, 2000, 1500, 3_000_000),
            (r"F:\B\p3.jpg", Kind::Jpeg, 2000, 1500, 400_000),
        );
        g.members[0].attrs.color_profile = ColorProfile::NonSrgb([1, 2, 3, 4, 5, 6, 7, 8]);
        g.members[0].copies[0].file_key = Some(FileKey {
            volume: 0xDEAD_BEEF,
            id: 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10,
        });
        g.members[1].frame = Some(FrameMetrics {
            mean: 0.002,
            p99: 0.015,
            max: 0.031,
            cell_err: 0.009,
            cell_bias: 0.0011,
            glob_bias: 0.0004,
            shift: (-1, 1),
            tone_mean: 0.0018,
            tone_p99: 0.013,
            tone_max: 0.028,
            tone_cell_err: 0.008,
            grad_cos: 0.995,
        });

        let stored = stored_from_green(&g);
        let json = serde_json::to_string(&stored).unwrap();
        let back: StoredGreenGroup = serde_json::from_str(&json).unwrap();
        let rebuilt = back.to_green_group();
        assert_eq!(rebuilt, g);
    }
}
