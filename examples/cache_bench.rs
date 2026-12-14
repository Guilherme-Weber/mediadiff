//! Stage 1 decision: the scan cache in SQLite (WAL) or redb.
//!
//! Both stores get the same schema and the same work, with the real path keys of the library
//! (the inventory CSV of spike 0, 1.32 million rows):
//! 1. first scan: insert every file record in batches of `--batch` rows, one commit each;
//! 2. reopen the file (what a second scan pays before its first lookup);
//! 3. second scan: point lookup of every path key, in listing order, in one read transaction;
//! 4. moved files: 10,000 lookups by `(volume, file id)` through the secondary table;
//! 5. a rescan with 1% of the files changed (update in batches);
//! 6. pruning: delete 10% of the rows found by a range scan over one folder prefix;
//! 7. the size of the file on disk.
//!
//! ```text
//! cargo run --release --features bench-cache --example cache_bench -- <inventory.csv> <out-dir> [--batch N] [--rows N]
//! ```

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use redb::{Durability, ReadableDatabase, ReadableTable, TableDefinition};

/// One file record: the value both stores keep per path key (73 bytes, as in `src/cache.rs`).
#[derive(Clone)]
struct Rec {
    key: String,
    volume: u64,
    file_id: u128,
    size: u64,
    mtime: i64,
    kind: u8,
    hash: [u8; 32],
}

impl Rec {
    fn encode(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(73);
        v.extend_from_slice(&self.volume.to_le_bytes());
        v.extend_from_slice(&self.file_id.to_le_bytes());
        v.extend_from_slice(&self.size.to_le_bytes());
        v.extend_from_slice(&self.mtime.to_le_bytes());
        v.push(self.kind);
        v.extend_from_slice(&self.hash);
        v
    }

    fn id_key(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(24);
        v.extend_from_slice(&self.volume.to_be_bytes());
        v.extend_from_slice(&self.file_id.to_be_bytes());
        v
    }
}

fn load(csv: &Path, limit: usize) -> std::io::Result<Vec<Rec>> {
    let mut out = Vec::new();
    let file = std::fs::File::open(csv)?;
    for (i, line) in BufReader::new(file).lines().skip(1).enumerate() {
        if out.len() >= limit {
            break;
        }
        let line = line?;
        // "path",ext,kind,size,...,volume,file_index,links,error
        let Some(rest) = line.strip_prefix('"') else {
            continue;
        };
        let Some(end) = rest.find("\",") else {
            continue;
        };
        let path = &rest[..end];
        let cols: Vec<&str> = rest[end + 2..].split(',').collect();
        let num = |i: usize| cols.get(i).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let mut hash = [0u8; 32];
        hash[..8].copy_from_slice(&(i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
        out.push(Rec {
            key: path.replace('/', "\\").to_lowercase(),
            volume: num(11),
            file_id: u128::from(num(12)),
            size: num(2),
            mtime: 133_000_000_000_000_000 + i as i64,
            kind: 1,
            hash,
        });
    }
    Ok(out)
}

struct Row {
    store: &'static str,
    step: &'static str,
    secs: f64,
    note: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let csv = PathBuf::from(
        args.get(1)
            .ok_or("usage: cache_bench <inventory.csv> <out-dir>")?,
    );
    let out_dir = PathBuf::from(args.get(2).ok_or("missing out-dir")?);
    let flag = |name: &str, default: usize| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let batch = flag("--batch", 5000);
    let limit = flag("--rows", usize::MAX);
    std::fs::create_dir_all(&out_dir)?;

    let t = Instant::now();
    let recs = load(&csv, limit)?;
    println!(
        "{} records loaded in {:.1}s",
        recs.len(),
        t.elapsed().as_secs_f64()
    );
    // Listing order = sorted keys per folder; the CSV is already in listing order.

    let mut rows = Vec::new();
    bench_redb(&out_dir, &recs, batch, &mut rows)?;
    bench_sqlite(&out_dir, &recs, batch, &mut rows)?;

    println!("\n| Store | Step | Seconds | Note |\n| --- | --- | ---: | --- |");
    for r in &rows {
        println!("| {} | {} | {:.2} | {} |", r.store, r.step, r.secs, r.note);
    }
    Ok(())
}

const FILES: TableDefinition<&str, &[u8]> = TableDefinition::new("files");
const BY_ID: TableDefinition<&[u8], &str> = TableDefinition::new("by_id");

fn fresh(path: &Path) -> std::io::Result<()> {
    if path.try_exists()? {
        return Err(std::io::Error::other(format!(
            "{} exists: use a new out-dir",
            path.display()
        )));
    }
    Ok(())
}

fn bench_redb(
    dir: &Path,
    recs: &[Rec],
    batch: usize,
    rows: &mut Vec<Row>,
) -> Result<(), Box<dyn std::error::Error>> {
    let path = dir.join("cache.redb");
    fresh(&path)?;
    let store = "redb";

    let t = Instant::now();
    let db = redb::Database::create(&path)?;
    for chunk in recs.chunks(batch) {
        let mut tx = db.begin_write()?;
        tx.set_durability(Durability::Immediate)?;
        {
            let mut files = tx.open_table(FILES)?;
            let mut by_id = tx.open_table(BY_ID)?;
            for r in chunk {
                files.insert(r.key.as_str(), r.encode().as_slice())?;
                by_id.insert(r.id_key().as_slice(), r.key.as_str())?;
            }
        }
        tx.commit()?;
    }
    rows.push(Row {
        store,
        step: "insert all",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{} rows, batches of {batch}", recs.len()),
    });
    drop(db);

    let t = Instant::now();
    let db = redb::Database::open(&path)?;
    rows.push(Row {
        store,
        step: "reopen",
        secs: t.elapsed().as_secs_f64(),
        note: String::new(),
    });

    let t = Instant::now();
    let mut hits = 0usize;
    {
        let rx = db.begin_read()?;
        let files = rx.open_table(FILES)?;
        for r in recs {
            if let Some(v) = files.get(r.key.as_str())? {
                hits += usize::from(v.value().len() == 73);
            }
        }
    }
    rows.push(Row {
        store,
        step: "lookup all",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{hits} hits"),
    });

    let t = Instant::now();
    let mut found = 0usize;
    {
        let rx = db.begin_read()?;
        let by_id = rx.open_table(BY_ID)?;
        for r in recs.iter().step_by((recs.len() / 10_000).max(1)) {
            found += usize::from(by_id.get(r.id_key().as_slice())?.is_some());
        }
    }
    rows.push(Row {
        store,
        step: "lookup by id x10k",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{found} found"),
    });

    let t = Instant::now();
    let changed: Vec<Rec> = recs
        .iter()
        .step_by(100)
        .map(|r| Rec {
            mtime: r.mtime + 1,
            ..r.clone()
        })
        .collect();
    for chunk in changed.chunks(batch) {
        let mut tx = db.begin_write()?;
        tx.set_durability(Durability::Immediate)?;
        {
            let mut files = tx.open_table(FILES)?;
            for r in chunk {
                files.insert(r.key.as_str(), r.encode().as_slice())?;
            }
        }
        tx.commit()?;
    }
    rows.push(Row {
        store,
        step: "update 1%",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{} rows", changed.len()),
    });

    let prefix = prune_prefix(recs);
    let t = Instant::now();
    let pruned;
    {
        let mut tx = db.begin_write()?;
        tx.set_durability(Durability::Immediate)?;
        {
            let mut files = tx.open_table(FILES)?;
            let mut by_id = tx.open_table(BY_ID)?;
            let end = format!("{prefix}\u{10FFFF}");
            let mut doomed: Vec<(String, Vec<u8>)> = Vec::new();
            for (i, item) in files.range(prefix.as_str()..end.as_str())?.enumerate() {
                let (k, v) = item?;
                if i % 10 == 0 {
                    doomed.push((k.value().to_owned(), v.value()[..24].to_vec()));
                }
            }
            for (k, v) in &doomed {
                files.remove(k.as_str())?;
                let mut id = Vec::with_capacity(24);
                id.extend_from_slice(&u64::from_le_bytes(v[..8].try_into()?).to_be_bytes());
                id.extend_from_slice(&u128::from_le_bytes(v[8..24].try_into()?).to_be_bytes());
                by_id.remove(id.as_slice())?;
            }
            pruned = doomed.len();
        }
        tx.commit()?;
    }
    rows.push(Row {
        store,
        step: "prune 10% of a folder",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{pruned} rows under {prefix}"),
    });
    let size_before = mib(&path)?;
    let mut db = db;
    let t = Instant::now();
    while db.compact(redb::CompactionMode::Maximum)? {}
    rows.push(Row {
        store,
        step: "compact",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{size_before:.1} MiB before"),
    });
    drop(db);
    rows.push(Row {
        store,
        step: "file size",
        secs: 0.0,
        note: format!("{:.1} MiB", mib(&path)?),
    });
    Ok(())
}

fn bench_sqlite(
    dir: &Path,
    recs: &[Rec],
    batch: usize,
    rows: &mut Vec<Row>,
) -> Result<(), Box<dyn std::error::Error>> {
    let path = dir.join("cache.sqlite");
    fresh(&path)?;
    let store = "SQLite WAL";
    let open = |p: &Path| -> rusqlite::Result<rusqlite::Connection> {
        let c = rusqlite::Connection::open(p)?;
        c.pragma_update(None, "journal_mode", "WAL")?;
        c.pragma_update(None, "synchronous", "NORMAL")?;
        Ok(c)
    };

    let t = Instant::now();
    let mut db = open(&path)?;
    db.execute_batch(
        "CREATE TABLE files (key TEXT PRIMARY KEY, volume INTEGER NOT NULL, file_id BLOB NOT NULL,
            size INTEGER NOT NULL, mtime INTEGER NOT NULL, kind INTEGER NOT NULL, hash BLOB) WITHOUT ROWID;
         CREATE INDEX files_by_id ON files (volume, file_id);",
    )?;
    for chunk in recs.chunks(batch) {
        let tx = db.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "INSERT OR REPLACE INTO files VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for r in chunk {
                st.execute(rusqlite::params![
                    r.key,
                    r.volume.cast_signed(),
                    r.file_id.to_be_bytes().as_slice(),
                    r.size.cast_signed(),
                    r.mtime,
                    r.kind,
                    r.hash.as_slice()
                ])?;
            }
        }
        tx.commit()?;
    }
    rows.push(Row {
        store,
        step: "insert all",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{} rows, batches of {batch}", recs.len()),
    });
    drop(db);

    let t = Instant::now();
    let mut db = open(&path)?;
    rows.push(Row {
        store,
        step: "reopen",
        secs: t.elapsed().as_secs_f64(),
        note: String::new(),
    });

    let t = Instant::now();
    let mut hits = 0usize;
    {
        let tx = db.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "SELECT volume, file_id, size, mtime, kind, hash FROM files WHERE key = ?1",
            )?;
            for r in recs {
                let mut q = st.query([&r.key])?;
                if let Some(row) = q.next()? {
                    let h: Option<Vec<u8>> = row.get(5)?;
                    hits += usize::from(h.is_some_and(|h| h.len() == 32));
                }
            }
        }
        tx.commit()?;
    }
    rows.push(Row {
        store,
        step: "lookup all",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{hits} hits"),
    });

    let t = Instant::now();
    let mut found = 0usize;
    {
        let mut st =
            db.prepare_cached("SELECT key FROM files WHERE volume = ?1 AND file_id = ?2")?;
        for r in recs.iter().step_by((recs.len() / 10_000).max(1)) {
            let mut q = st.query(rusqlite::params![
                r.volume.cast_signed(),
                r.file_id.to_be_bytes().as_slice()
            ])?;
            found += usize::from(q.next()?.is_some());
        }
    }
    rows.push(Row {
        store,
        step: "lookup by id x10k",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{found} found"),
    });

    let t = Instant::now();
    let changed: Vec<&Rec> = recs.iter().step_by(100).collect();
    for chunk in changed.chunks(batch) {
        let tx = db.transaction()?;
        {
            let mut st = tx.prepare_cached("UPDATE files SET mtime = ?2 WHERE key = ?1")?;
            for r in chunk {
                st.execute(rusqlite::params![r.key, r.mtime + 1])?;
            }
        }
        tx.commit()?;
    }
    rows.push(Row {
        store,
        step: "update 1%",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{} rows", changed.len()),
    });

    let prefix = prune_prefix(recs);
    let t = Instant::now();
    let pruned;
    {
        let tx = db.transaction()?;
        {
            let end = format!("{prefix}\u{10FFFF}");
            let keys: Vec<String> = {
                let mut st = tx.prepare("SELECT key FROM files WHERE key >= ?1 AND key < ?2")?;
                st.query_map([&prefix, &end], |r| r.get(0))?
                    .collect::<rusqlite::Result<Vec<String>>>()?
            };
            let mut del = tx.prepare_cached("DELETE FROM files WHERE key = ?1")?;
            let doomed: Vec<&String> = keys.iter().step_by(10).collect();
            for k in &doomed {
                del.execute([k])?;
            }
            pruned = doomed.len();
        }
        tx.commit()?;
    }
    rows.push(Row {
        store,
        step: "prune 10% of a folder",
        secs: t.elapsed().as_secs_f64(),
        note: format!("{pruned} rows under {prefix}"),
    });
    db.pragma_update(None, "wal_checkpoint", "TRUNCATE")?;
    drop(db);
    rows.push(Row {
        store,
        step: "file size",
        secs: 0.0,
        note: format!("{:.1} MiB", mib(&path)?),
    });
    Ok(())
}

/// The folder with the most rows two levels under the root: a realistic prune target.
fn prune_prefix(recs: &[Rec]) -> String {
    let mut counts = std::collections::HashMap::<String, usize>::new();
    for r in recs {
        let parts: Vec<&str> = r.key.split('\\').take(4).collect();
        if parts.len() == 4 {
            *counts.entry(parts.join("\\") + "\\").or_default() += 1;
        }
    }
    counts
        .into_iter()
        .max_by_key(|(k, n)| (*n, k.clone()))
        .map_or_else(String::new, |(k, _)| k)
}

fn mib(path: &Path) -> std::io::Result<f64> {
    Ok(std::fs::metadata(path)?.len() as f64 / 1_048_576.0)
}
