//! The scan cache (v2 plan, step 3; ADR 0001): SQLite in WAL mode.
//!
//! Two tables:
//! - `files`: path key -> volume, file id, size, time, real format and content hash. A file whose
//!   path, size and time match is not read again; a file moved or renamed on the same volume is
//!   found by its file id (with the same size and time) and is not read again either.
//! - `features`: content hash + pipeline version + model id -> features (Stage 2 on). Changing
//!   the model or the normalization invalidates cleanly: the old rows just stop matching.
//!
//! Records are written in batches, one transaction each, as the scan goes: an interrupted scan
//! keeps everything committed so far and the next one resumes from there. A cancelled scan
//! commits its last batch and stops; SQLite's journal keeps the file consistent even if the
//! process dies mid-commit. Orphans (rows of files no longer there, features of contents no
//! file has) are pruned only after a complete scan.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, params};

use crate::format::Kind;
use crate::paths::{is_within, path_key};
use crate::scan::FileKey;

/// Version of the cache layout. A file with another version is refused (never migrated in
/// place: the user deletes it, or a later version migrates it explicitly).
pub const SCHEMA_VERSION: i64 = 1;

/// `PRAGMA application_id` of a mediadiff cache ("mdif"): a file without it is never written.
pub const APPLICATION_ID: i64 = 0x6D64_6966;

/// Errors of the cache.
#[derive(Debug)]
pub enum CacheError {
    Sqlite(rusqlite::Error),
    /// The file was written by another cache layout.
    Schema {
        found: i64,
    },
    /// The file is a database of another program (or not a database): left untouched.
    NotACache,
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sqlite(e) => write!(f, "cache: {e}"),
            Self::Schema { found } => write!(
                f,
                "cache layout {found} is not {SCHEMA_VERSION}: use another cache file"
            ),
            Self::NotACache => f.write_str(
                "the file is not a mediadiff cache (left untouched): use another cache file",
            ),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<rusqlite::Error> for CacheError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Sqlite(e)
    }
}

pub type Result<T> = std::result::Result<T, CacheError>;

/// What the cache knows about one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileRecord {
    pub file_key: Option<FileKey>,
    pub size: u64,
    /// `FILETIME` ticks.
    pub mtime: i64,
    pub kind: Kind,
    /// BLAKE3 of the contents (images only).
    pub hash: Option<[u8; 32]>,
}

impl FileRecord {
    /// Whether this record still describes a file listed with `size` and `mtime` (and, when both
    /// sides know it, the same file key).
    #[must_use]
    pub fn matches(&self, size: u64, mtime: i64, key: Option<FileKey>) -> bool {
        self.size == size
            && self.mtime == mtime
            && match (self.file_key, key) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            }
    }
}

/// The cache file.
#[derive(Debug)]
pub struct Cache {
    conn: Connection,
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta (
    name TEXT PRIMARY KEY,
    value INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS files (
    key TEXT PRIMARY KEY,
    volume INTEGER,
    file_id BLOB,
    size INTEGER NOT NULL,
    mtime INTEGER NOT NULL,
    kind INTEGER NOT NULL,
    hash BLOB
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS files_by_id ON files (volume, file_id);
CREATE INDEX IF NOT EXISTS files_by_hash ON files (hash);
CREATE TABLE IF NOT EXISTS features (
    hash BLOB NOT NULL,
    pipeline INTEGER NOT NULL,
    model TEXT NOT NULL,
    data BLOB NOT NULL,
    PRIMARY KEY (hash, pipeline, model)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ai_verdicts (
    hash_a TEXT NOT NULL,
    hash_b TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_ver INTEGER NOT NULL,
    lang TEXT NOT NULL,
    class TEXT NOT NULL,
    confidence REAL NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY (hash_a, hash_b, model, prompt_ver, lang)
) WITHOUT ROWID;
";

fn i64_of(v: u64) -> i64 {
    i64::from_ne_bytes(v.to_ne_bytes())
}

fn u64_of(v: i64) -> u64 {
    u64::from_ne_bytes(v.to_ne_bytes())
}

fn record_from(row: &rusqlite::Row<'_>, at: usize) -> rusqlite::Result<Option<FileRecord>> {
    let volume: Option<i64> = row.get(at)?;
    let file_id: Option<Vec<u8>> = row.get(at + 1)?;
    let size: i64 = row.get(at + 2)?;
    let mtime: i64 = row.get(at + 3)?;
    let kind: u8 = row.get(at + 4)?;
    let hash: Option<Vec<u8>> = row.get(at + 5)?;
    let file_key = match (volume, file_id) {
        (Some(v), Some(id)) => match <[u8; 16]>::try_from(id.as_slice()) {
            Ok(id) => Some(FileKey {
                volume: u64_of(v),
                id: u128::from_be_bytes(id),
            }),
            Err(_) => return Ok(None),
        },
        _ => None,
    };
    let hash = match hash {
        Some(h) => match <[u8; 32]>::try_from(h.as_slice()) {
            Ok(h) => Some(h),
            Err(_) => return Ok(None),
        },
        None => None,
    };
    // A row this version cannot read is a miss, not an error: the file is read again.
    let Some(kind) = Kind::from_code(kind) else {
        return Ok(None);
    };
    Ok(Some(FileRecord {
        file_key,
        size: u64_of(size),
        mtime,
        kind,
        hash,
    }))
}

impl Cache {
    /// Opens (or creates) the cache at `path`.
    ///
    /// # Errors
    /// When the file cannot be opened, is not a cache, or has another layout.
    pub fn open(path: &Path) -> Result<Self> {
        Self::init(Connection::open(path)?)
    }

    /// A cache that lives in memory only (tests).
    ///
    /// # Errors
    /// Never in practice.
    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        // Read-only checks first: another program's database (or any other file) is refused
        // before anything is written to it.
        let app_id: i64 = conn
            .query_row("PRAGMA application_id", [], |r| r.get(0))
            .map_err(|_| CacheError::NotACache)?;
        let objects: i64 = conn
            .query_row("SELECT count(*) FROM sqlite_master", [], |r| r.get(0))
            .map_err(|_| CacheError::NotACache)?;
        match (app_id, objects) {
            (APPLICATION_ID, _) => {}
            (0, 0) => {
                conn.pragma_update(None, "application_id", APPLICATION_ID)?;
            }
            _ => return Err(CacheError::NotACache),
        }
        conn.pragma_update(None, "journal_mode", "WAL")?;
        // WAL + NORMAL: a commit survives a crash of the process; a power loss may drop the
        // last commits but never corrupts the file. Right for a cache.
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(SCHEMA)?;
        let found: Option<i64> = conn
            .query_row("SELECT value FROM meta WHERE name = 'schema'", [], |r| {
                r.get(0)
            })
            .optional()?;
        match found {
            None => {
                conn.execute(
                    "INSERT INTO meta (name, value) VALUES ('schema', ?1)",
                    [SCHEMA_VERSION],
                )?;
            }
            Some(v) if v == SCHEMA_VERSION => {}
            Some(v) => return Err(CacheError::Schema { found: v }),
        }
        Ok(Self { conn })
    }

    /// The record of the file at `key` (a [`path_key`]).
    ///
    /// # Errors
    /// On a database error.
    pub fn get(&self, key: &str) -> Result<Option<FileRecord>> {
        let mut st = self.conn.prepare_cached(
            "SELECT volume, file_id, size, mtime, kind, hash FROM files WHERE key = ?1",
        )?;
        Ok(st
            .query_row([key], |r| record_from(r, 0))
            .optional()?
            .flatten())
    }

    /// Looks up many keys in one read transaction (much faster than one [`Cache::get`] each).
    /// `found` gets the index of the key and its record.
    ///
    /// # Errors
    /// On a database error.
    pub fn get_many<'k>(
        &mut self,
        keys: impl IntoIterator<Item = &'k str>,
        mut found: impl FnMut(usize, FileRecord),
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "SELECT volume, file_id, size, mtime, kind, hash FROM files WHERE key = ?1",
            )?;
            for (i, key) in keys.into_iter().enumerate() {
                if let Some(Some(rec)) = st.query_row([key], |r| record_from(r, 0)).optional()? {
                    found(i, rec);
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// The records of a physical file, under any path (a file moved or renamed on its volume).
    ///
    /// # Errors
    /// On a database error.
    pub fn by_file_key(&self, key: FileKey) -> Result<Vec<(String, FileRecord)>> {
        let mut st = self.conn.prepare_cached(
            "SELECT key, volume, file_id, size, mtime, kind, hash FROM files
             WHERE volume = ?1 AND file_id = ?2",
        )?;
        let rows = st.query_map(
            params![i64_of(key.volume), key.id.to_be_bytes().as_slice()],
            |r| Ok((r.get::<_, String>(0)?, record_from(r, 1)?)),
        )?;
        let mut out = Vec::new();
        for row in rows {
            if let (k, Some(rec)) = row? {
                out.push((k, rec));
            }
        }
        Ok(out)
    }

    /// Writes `records` (path key, record) in one transaction.
    ///
    /// # Errors
    /// On a database error; nothing of the batch is written then.
    pub fn put_batch(&mut self, records: &[(String, FileRecord)]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "INSERT OR REPLACE INTO files (key, volume, file_id, size, mtime, kind, hash)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for (key, r) in records {
                st.execute(params![
                    key,
                    r.file_key.map(|k| i64_of(k.volume)),
                    r.file_key.map(|k| k.id.to_be_bytes().to_vec()),
                    i64_of(r.size),
                    r.mtime,
                    r.kind.code(),
                    r.hash.map(|h| h.to_vec()),
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Deletes the rows of files under `roots` that the scan did not see (`seen` holds path
    /// keys), except under `keep_under` (folders that could not be listed: their files may still
    /// be there). Returns how many rows went.
    ///
    /// # Errors
    /// On a database error; nothing is deleted then.
    pub fn prune_files(
        &mut self,
        roots: &[PathBuf],
        seen: &HashSet<String>,
        keep_under: &[PathBuf],
    ) -> Result<u64> {
        let tx = self.conn.transaction()?;
        let mut doomed = Vec::new();
        {
            let mut st = tx.prepare("SELECT key FROM files WHERE key >= ?1 AND key < ?2")?;
            for root in roots {
                let root_key = path_key(root);
                // Every key under the root starts with "root\" ('\' + 1 = ']').
                let (lo, hi) = (format!("{root_key}\\"), format!("{root_key}]"));
                let rows = st.query_map([&lo, &hi], |r| r.get::<_, String>(0))?;
                for key in rows {
                    let key = key?;
                    if !seen.contains(&key)
                        && !keep_under.iter().any(|k| is_within(Path::new(&key), k))
                    {
                        doomed.push(key);
                    }
                }
            }
        }
        doomed.sort_unstable();
        doomed.dedup();
        {
            let mut del = tx.prepare_cached("DELETE FROM files WHERE key = ?1")?;
            for key in &doomed {
                del.execute([key])?;
            }
        }
        tx.commit()?;
        Ok(doomed.len() as u64)
    }

    /// Deletes the features of contents no file row has any more. Returns how many rows went.
    ///
    /// # Errors
    /// On a database error.
    pub fn prune_features(&mut self) -> Result<u64> {
        let n = self.conn.execute(
            "DELETE FROM features WHERE NOT EXISTS
                (SELECT 1 FROM files WHERE files.hash = features.hash)",
            [],
        )?;
        Ok(n as u64)
    }

    /// Stores the features of a content for one pipeline version and model.
    ///
    /// # Errors
    /// On a database error.
    pub fn put_features(
        &mut self,
        hash: &[u8; 32],
        pipeline: u32,
        model: &str,
        data: &[u8],
    ) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO features (hash, pipeline, model, data) VALUES (?1, ?2, ?3, ?4)",
            params![hash.as_slice(), pipeline, model, data],
        )?;
        Ok(())
    }

    /// Writes many `(hash, data)` feature blobs in one transaction.
    ///
    /// # Errors
    /// On a database error; nothing of the batch is written then.
    pub fn put_features_batch(
        &mut self,
        rows: &[([u8; 32], Vec<u8>)],
        pipeline: u32,
        model: &str,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "INSERT OR REPLACE INTO features (hash, pipeline, model, data)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            for (hash, data) in rows {
                st.execute(params![hash.as_slice(), pipeline, model, data.as_slice()])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Looks up many feature blobs in one read transaction. `found` receives the index in
    /// `hashes` and the stored blob for each hit.
    ///
    /// # Errors
    /// On a database error.
    pub fn get_features_many<'h>(
        &mut self,
        hashes: impl IntoIterator<Item = &'h [u8; 32]>,
        pipeline: u32,
        model: &str,
        mut found: impl FnMut(usize, Vec<u8>),
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "SELECT data FROM features WHERE hash = ?1 AND pipeline = ?2 AND model = ?3",
            )?;
            for (i, hash) in hashes.into_iter().enumerate() {
                if let Some(data) = st
                    .query_row(params![hash.as_slice(), pipeline, model], |r| {
                        r.get::<_, Vec<u8>>(0)
                    })
                    .optional()?
                {
                    found(i, data);
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// The features of a content for one pipeline version and model.
    ///
    /// # Errors
    /// On a database error.
    pub fn features(&self, hash: &[u8; 32], pipeline: u32, model: &str) -> Result<Option<Vec<u8>>> {
        Ok(self
            .conn
            .query_row(
                "SELECT data FROM features WHERE hash = ?1 AND pipeline = ?2 AND model = ?3",
                params![hash.as_slice(), pipeline, model],
                |r| r.get(0),
            )
            .optional()?)
    }

    /// Rows in the `files` table.
    ///
    /// # Errors
    /// On a database error.
    pub fn file_count(&self) -> Result<u64> {
        let n: i64 = self
            .conn
            .query_row("SELECT count(*) FROM files", [], |r| r.get(0))?;
        Ok(u64_of(n))
    }

    /// Rows in the `features` table (Stage 2 features and Stage 3 embeddings).
    ///
    /// # Errors
    /// On a database error.
    pub fn feature_count(&self) -> Result<u64> {
        let n: i64 = self
            .conn
            .query_row("SELECT count(*) FROM features", [], |r| r.get(0))?;
        Ok(u64_of(n))
    }

    /// Looks up a cached local-VLM verdict for unordered pair `(hash_a, hash_b)` and language.
    ///
    /// # Errors
    /// On a database error.
    pub fn get_ai_verdict(
        &self,
        hash_a_hex: &str,
        hash_b_hex: &str,
        model: &str,
        prompt_ver: u32,
        lang_code: &str,
    ) -> Result<Option<crate::ai::AiVerdict>> {
        let (lo, hi) = if hash_a_hex <= hash_b_hex {
            (hash_a_hex, hash_b_hex)
        } else {
            (hash_b_hex, hash_a_hex)
        };
        let row = self
            .conn
            .query_row(
                "SELECT class, confidence, reason FROM ai_verdicts
                 WHERE hash_a = ?1 AND hash_b = ?2 AND model = ?3 AND prompt_ver = ?4 AND lang = ?5",
                params![lo, hi, model, prompt_ver, lang_code],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, f64>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?;
        Ok(row.and_then(|(cls, conf, reason)| {
            crate::ai::AiClass::from_label(&cls).map(|class| crate::ai::AiVerdict {
                class,
                confidence: conf as f32,
                reason,
                model: model.to_owned(),
                prompt_version: prompt_ver,
            })
        }))
    }

    /// Stores a local-VLM verdict in `ai_verdicts` so re-scans reuse prior evaluations at 0 ms.
    ///
    /// # Errors
    /// On a database error.
    pub fn put_ai_verdict(
        &mut self,
        hash_a_hex: &str,
        hash_b_hex: &str,
        lang_code: &str,
        verdict: &crate::ai::AiVerdict,
    ) -> Result<()> {
        let (lo, hi) = if hash_a_hex <= hash_b_hex {
            (hash_a_hex, hash_b_hex)
        } else {
            (hash_b_hex, hash_a_hex)
        };
        self.conn.execute(
            "INSERT OR REPLACE INTO ai_verdicts
             (hash_a, hash_b, model, prompt_ver, lang, class, confidence, reason)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                lo,
                hi,
                verdict.model,
                verdict.prompt_version,
                lang_code,
                verdict.class.label(),
                f64::from(verdict.confidence),
                verdict.reason,
            ],
        )?;
        Ok(())
    }

    /// Deletes all cached file records, feature blobs, and AI verdicts, then vacuums and truncates
    /// the WAL so disk space is reclaimed while keeping the database schema intact.
    ///
    /// Returns `(deleted_files, deleted_features)`.
    ///
    /// # Errors
    /// On a database error.
    pub fn clear(&mut self) -> Result<(u64, u64)> {
        let tx = self.conn.transaction()?;
        let del_files = tx.execute("DELETE FROM files", [])? as u64;
        let del_features = tx.execute("DELETE FROM features", [])? as u64;
        let _ = tx.execute("DELETE FROM ai_verdicts", [])?;
        tx.commit()?;
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        self.conn.execute_batch("VACUUM;")?;
        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        Ok((del_files, del_features))
    }

    /// Merges the write-ahead log into the main file (on a clean end of a scan), so the cache is
    /// one file at rest.
    ///
    /// # Errors
    /// On a database error.
    pub fn checkpoint(&self) -> Result<()> {
        let _ = self.conn.execute_batch("PRAGMA optimize;");
        self.conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn rec(size: u64, hash: u8, key: Option<FileKey>) -> FileRecord {
        FileRecord {
            file_key: key,
            size,
            mtime: 1000 + i64::from(hash),
            kind: Kind::Png,
            hash: Some([hash; 32]),
        }
    }

    #[test]
    fn round_trips_records_and_finds_by_file_key() {
        let mut c = Cache::in_memory().unwrap();
        let key = FileKey {
            volume: u64::MAX,
            id: u128::MAX - 3,
        };
        let a = rec(10, 1, Some(key));
        let b = FileRecord {
            kind: Kind::Video,
            hash: None,
            ..rec(u64::MAX, 2, None)
        };
        c.put_batch(&[(r"f:\a.png".into(), a), (r"f:\b.mp4".into(), b)])
            .unwrap();
        assert_eq!(c.get(r"f:\a.png").unwrap(), Some(a));
        assert_eq!(c.get(r"f:\b.mp4").unwrap(), Some(b));
        assert_eq!(c.get(r"f:\c.png").unwrap(), None);
        assert_eq!(c.by_file_key(key).unwrap(), [(r"f:\a.png".to_owned(), a)]);
        let mut got = Vec::new();
        c.get_many([r"f:\b.mp4", r"f:\x", r"f:\a.png"], |i, r| got.push((i, r)))
            .unwrap();
        assert_eq!(got, [(0, b), (2, a)]);
    }

    #[test]
    fn matches_needs_size_time_and_the_same_file_key() {
        let k1 = FileKey { volume: 1, id: 1 };
        let k2 = FileKey { volume: 1, id: 2 };
        let r = rec(10, 1, Some(k1));
        assert!(r.matches(10, r.mtime, Some(k1)));
        assert!(r.matches(10, r.mtime, None));
        assert!(!r.matches(10, r.mtime, Some(k2)));
        assert!(!r.matches(11, r.mtime, Some(k1)));
        assert!(!r.matches(10, r.mtime + 1, Some(k1)));
    }

    #[test]
    fn prune_keeps_other_roots_seen_files_and_unreadable_folders() {
        let mut c = Cache::in_memory().unwrap();
        let rows: Vec<(String, FileRecord)> = [
            r"f:\lib\a.png",
            r"f:\lib\gone.png",
            r"f:\lib\locked\x.png",
            r"f:\lib2\other.png",
            r"f:\other\y.png",
        ]
        .iter()
        .map(|k| ((*k).to_owned(), rec(1, 1, None)))
        .collect();
        c.put_batch(&rows).unwrap();
        c.put_features(&[1; 32], 1, "m", b"x").unwrap();
        c.put_features(&[9; 32], 1, "m", b"y").unwrap();
        let seen: HashSet<String> = [r"f:\lib\a.png".to_owned()].into();
        let n = c
            .prune_files(
                &[PathBuf::from(r"F:\LIB")],
                &seen,
                &[PathBuf::from(r"F:\lib\locked")],
            )
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(c.get(r"f:\lib\gone.png").unwrap(), None);
        assert_eq!(c.file_count().unwrap(), 4);
        assert_eq!(c.prune_features().unwrap(), 1);
        assert!(c.features(&[1; 32], 1, "m").unwrap().is_some());
        assert!(c.features(&[1; 32], 2, "m").unwrap().is_none());
    }

    #[test]
    fn reopening_keeps_rows_and_refuses_another_layout() {
        let dir = std::env::temp_dir().join(format!("mediadiff-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.sqlite");
        {
            let mut c = Cache::open(&path).unwrap();
            c.put_batch(&[("k".into(), rec(5, 5, None))]).unwrap();
        }
        {
            let c = Cache::open(&path).unwrap();
            assert_eq!(c.get("k").unwrap(), Some(rec(5, 5, None)));
            c.conn
                .execute("UPDATE meta SET value = 99 WHERE name = 'schema'", [])
                .unwrap();
        }
        assert!(matches!(
            Cache::open(&path),
            Err(CacheError::Schema { found: 99 })
        ));
        #[expect(
            clippy::disallowed_methods,
            reason = "removes the test's own temp folder"
        )]
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn other_databases_and_files_are_refused_untouched() {
        let dir = std::env::temp_dir().join(format!("mediadiff-foreign-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("other.db");
        {
            let c = Connection::open(&db).unwrap();
            c.execute_batch("CREATE TABLE photos (id INTEGER)").unwrap();
        }
        let before = std::fs::read(&db).unwrap();
        assert!(matches!(Cache::open(&db), Err(CacheError::NotACache)));
        assert_eq!(std::fs::read(&db).unwrap(), before);
        let jpeg = dir.join("x.jpg");
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&jpeg)
                .unwrap();
            f.write_all(&[0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3, 4].repeat(200))
                .unwrap();
        }
        let before = std::fs::read(&jpeg).unwrap();
        assert!(matches!(Cache::open(&jpeg), Err(CacheError::NotACache)));
        assert_eq!(std::fs::read(&jpeg).unwrap(), before);
        #[expect(
            clippy::disallowed_methods,
            reason = "removes the test's own temp folder"
        )]
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn features_batch_and_lookup_many() {
        let mut c = Cache::in_memory().unwrap();
        let h1 = [1u8; 32];
        let h2 = [2u8; 32];
        let h3 = [3u8; 32];
        c.put_features_batch(&[(h1, b"abc".to_vec()), (h3, b"xyz".to_vec())], 1, "m")
            .unwrap();
        let mut got = Vec::new();
        c.get_features_many([&h1, &h2, &h3], 1, "m", |i, b| got.push((i, b)))
            .unwrap();
        assert_eq!(got, [(0, b"abc".to_vec()), (2, b"xyz".to_vec())]);
        let mut other_ver = Vec::new();
        c.get_features_many([&h1, &h3], 2, "m", |i, b| other_ver.push((i, b)))
            .unwrap();
        assert!(other_ver.is_empty());
    }

    #[test]
    fn unreadable_rows_are_misses() {
        let c = Cache::in_memory().unwrap();
        c.conn
            .execute(
                "INSERT INTO files VALUES ('bad', NULL, NULL, 1, 1, 250, NULL),
                                          ('short', 1, x'01', 1, 1, 2, NULL)",
                [],
            )
            .unwrap();
        assert_eq!(c.get("bad").unwrap(), None);
        assert_eq!(c.get("short").unwrap(), None);
    }

    #[test]
    fn clear_empties_rows_and_preserves_schema() {
        let mut c = Cache::in_memory().unwrap();
        let rows = vec![
            (r"f:\a.png".to_owned(), rec(100, 1, None)),
            (r"f:\b.png".to_owned(), rec(200, 2, None)),
        ];
        c.put_batch(&rows).unwrap();
        c.put_features(&[1; 32], 1, "m", b"feat").unwrap();
        assert_eq!(c.file_count().unwrap(), 2);
        assert_eq!(c.feature_count().unwrap(), 1);

        let (df, dfeat) = c.clear().unwrap();
        assert_eq!((df, dfeat), (2, 1));
        assert_eq!(c.file_count().unwrap(), 0);
        assert_eq!(c.feature_count().unwrap(), 0);
        c.put_batch(&rows[..1]).unwrap();
        assert_eq!(c.file_count().unwrap(), 1);
    }

    #[test]
    fn ai_verdicts_round_trip_order_independent_and_clear() {
        let mut c = Cache::in_memory().unwrap();
        let v = crate::ai::AiVerdict {
            class: crate::ai::AiClass::SameCharacterDiffPose,
            confidence: 0.94,
            reason: "Mesmo personagem de frente e de costas.".into(),
            model: "qwen3-vl-8b".into(),
            prompt_version: 1,
        };
        c.put_ai_verdict("bbbb", "aaaa", "pt-BR", &v).unwrap();
        // Order-independent lookup hits regardless of (a, b) vs (b, a).
        let hit = c
            .get_ai_verdict("aaaa", "bbbb", "qwen3-vl-8b", 1, "pt-BR")
            .unwrap()
            .expect("expected cached verdict");
        assert_eq!(hit.class, crate::ai::AiClass::SameCharacterDiffPose);
        assert!((hit.confidence - 0.94).abs() < 1e-4);
        assert_eq!(hit.reason, v.reason);
        // Different language, model, or prompt version is a cache miss.
        assert!(
            c.get_ai_verdict("aaaa", "bbbb", "qwen3-vl-8b", 1, "en")
                .unwrap()
                .is_none()
        );
        assert!(
            c.get_ai_verdict("aaaa", "bbbb", "qwen3-vl-8b", 2, "pt-BR")
                .unwrap()
                .is_none()
        );
        assert!(
            c.get_ai_verdict("aaaa", "bbbb", "other-model", 1, "pt-BR")
                .unwrap()
                .is_none()
        );
        // `clear()` must also purge `ai_verdicts`.
        c.clear().unwrap();
        assert!(
            c.get_ai_verdict("aaaa", "bbbb", "qwen3-vl-8b", 1, "pt-BR")
                .unwrap()
                .is_none()
        );
    }

    proptest! {
        #[test]
        fn any_record_round_trips(
            size in any::<u64>(), mtime in any::<i64>(), volume in any::<u64>(),
            id in any::<u128>(), hash in any::<[u8; 32]>(), with_key in any::<bool>(),
        ) {
            let mut c = Cache::in_memory().unwrap();
            let r = FileRecord {
                file_key: with_key.then_some(FileKey { volume, id }),
                size, mtime, kind: Kind::Jpeg, hash: Some(hash),
            };
            c.put_batch(&[("k".into(), r)]).unwrap();
            prop_assert_eq!(c.get("k").unwrap(), Some(r));
        }
    }
}
