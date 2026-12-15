//! Reports of a scan: JSON (everything) and CSV (one row per path of each exact group).
//!
//! Report files are created with `create_new`: an existing file is never overwritten.

use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::engine::ScanReport;
use crate::scan::SkipReason;

/// Lowercase hex of a hash.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[derive(Serialize)]
struct Json<'a> {
    tool: &'static str,
    version: &'static str,
    roots: Vec<String>,
    summary: Summary,
    groups: Vec<Group>,
    same_pixels: Vec<SamePixelsJson>,
    candidates: Vec<CandidateJson>,
    hard_links: Vec<Vec<String>>,
    skipped_images: Vec<SkippedImageJson<'a>>,
    failures: Vec<Failure<'a>>,
    skipped_folders: Vec<Skipped>,
}

#[derive(Serialize)]
struct Summary {
    files: u64,
    images: u64,
    exact_groups: u64,
    same_pixels_groups: u64,
    candidate_pairs: u64,
    extra_copies: u64,
    extra_bytes: u64,
    from_cache: u64,
    moved: u64,
    read: u64,
    bytes_read: u64,
    features_from_cache: u64,
    decoded: u64,
    embeddings_from_cache: u64,
    embedded: u64,
    embed_backend: Option<&'static str>,
    knn_backend: Option<&'static str>,
    skipped_images: u64,
    failures: u64,
    cancelled: bool,
}

#[derive(Serialize)]
struct CandidateJson {
    hash_a: String,
    hash_b: String,
    rep_a: String,
    rep_b: String,
    sscd_cosine: Option<f32>,
    sscd_csls: Option<f32>,
    phash_best8: u32,
    phash_orient: u8,
    from_sscd: bool,
    from_phash: bool,
}

#[derive(Serialize)]
struct SamePixelsJson {
    pixel_hash: String,
    width: u32,
    height: u32,
    members: Vec<SamePixelsMemberJson>,
}

#[derive(Serialize)]
struct SamePixelsMemberJson {
    content_hash: String,
    representative: String,
}

#[derive(Serialize)]
struct SkippedImageJson<'a> {
    path: String,
    format: &'static str,
    category: &'static str,
    reason: &'a str,
}

#[derive(Serialize)]
struct Group {
    hash: String,
    size: u64,
    /// Each copy is one physical file: its paths (more than one with hard links).
    copies: Vec<Vec<String>>,
}

#[derive(Serialize)]
struct Failure<'a> {
    path: String,
    reason: &'a str,
}

#[derive(Serialize)]
struct Skipped {
    path: String,
    reason: String,
}

fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn skip_reason(r: &SkipReason) -> String {
    match r {
        SkipReason::ReparsePoint => "reparse point".into(),
        SkipReason::SystemFolder => "system folder".into(),
        SkipReason::DotName => "name starts with a dot".into(),
        SkipReason::Excluded => "excluded".into(),
        SkipReason::Unreadable(e) => format!("unreadable: {e}"),
    }
}

/// The summary numbers of a report.
#[must_use]
pub fn extra_copies(r: &ScanReport) -> u64 {
    r.grouping
        .groups
        .iter()
        .map(|g| g.copies.len() as u64 - 1)
        .sum()
}

/// Writes the JSON report.
///
/// # Errors
/// On a write error.
pub fn write_json(out: impl Write, r: &ScanReport, roots: &[PathBuf]) -> io::Result<()> {
    let groups = &r.grouping.groups;
    let json = Json {
        tool: "mediadiff",
        version: env!("CARGO_PKG_VERSION"),
        roots: roots.iter().map(|p| text(p)).collect(),
        summary: Summary {
            files: r.stats.files,
            images: r.images,
            exact_groups: groups.len() as u64,
            same_pixels_groups: r.same_pixels.len() as u64,
            candidate_pairs: r.candidates.len() as u64,
            extra_copies: extra_copies(r),
            extra_bytes: groups
                .iter()
                .map(crate::exact::ExactGroup::extra_bytes)
                .sum(),
            from_cache: r.stats.from_cache,
            moved: r.stats.moved,
            read: r.stats.read,
            bytes_read: r.stats.bytes_read,
            features_from_cache: r.stats.features_from_cache,
            decoded: r.stats.decoded,
            embeddings_from_cache: r.stats.embeddings_from_cache,
            embedded: r.stats.embedded,
            embed_backend: r.stats.embed_backend.map(crate::embed::EmbedBackend::label),
            knn_backend: r.stats.knn.backend.map(crate::knn::KnnBackend::label),
            skipped_images: r.skipped_images.len() as u64,
            failures: r.failures.len() as u64,
            cancelled: r.cancelled,
        },
        groups: groups
            .iter()
            .map(|g| Group {
                hash: hex(&g.hash),
                size: g.copies.first().map_or(0, |c| c.size),
                copies: g
                    .copies
                    .iter()
                    .map(|c| c.paths.iter().map(|p| text(p)).collect())
                    .collect(),
            })
            .collect(),
        same_pixels: r
            .same_pixels
            .iter()
            .map(|g| SamePixelsJson {
                pixel_hash: hex(&g.pixel_hash),
                width: g.width,
                height: g.height,
                members: g
                    .members
                    .iter()
                    .map(|m| SamePixelsMemberJson {
                        content_hash: hex(&m.content_hash),
                        representative: text(&m.representative),
                    })
                    .collect(),
            })
            .collect(),
        candidates: r
            .candidates
            .iter()
            .map(|c| CandidateJson {
                hash_a: hex(&c.hash_a),
                hash_b: hex(&c.hash_b),
                rep_a: text(&c.rep_a),
                rep_b: text(&c.rep_b),
                sscd_cosine: c.sscd_cosine,
                sscd_csls: c.sscd_csls,
                phash_best8: c.phash_best8,
                phash_orient: c.phash_orient,
                from_sscd: c.sources.from_sscd,
                from_phash: c.sources.from_phash,
            })
            .collect(),
        hard_links: r
            .grouping
            .hard_links
            .iter()
            .map(|c| c.paths.iter().map(|p| text(p)).collect())
            .collect(),
        skipped_images: r
            .skipped_images
            .iter()
            .map(|s| SkippedImageJson {
                path: text(&s.path),
                format: s.kind.label(),
                category: s.skip_kind.label(),
                reason: &s.reason,
            })
            .collect(),
        failures: r
            .failures
            .iter()
            .map(|f| Failure {
                path: text(&f.path),
                reason: &f.reason,
            })
            .collect(),
        skipped_folders: r
            .scan
            .skipped
            .iter()
            .map(|s| Skipped {
                path: text(&s.path),
                reason: skip_reason(&s.reason),
            })
            .collect(),
    };
    let mut out = io::BufWriter::new(out);
    serde_json::to_writer_pretty(&mut out, &json)?;
    out.write_all(b"\n")?;
    out.flush()
}

/// One CSV field, quoted when it needs to be (RFC 4180).
#[must_use]
pub fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) || s.starts_with(' ') || s.ends_with(' ') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

/// Writes the CSV report: `group,hash,size,copy,path`, copies numbered from 1 inside each group
/// (hard links of one copy share its number; copy 1 is the representative).
///
/// # Errors
/// On a write error.
pub fn write_csv(out: impl Write, r: &ScanReport) -> io::Result<()> {
    let mut out = io::BufWriter::new(out);
    out.write_all(b"group,hash,size,copy,path\r\n")?;
    for (gi, g) in r.grouping.groups.iter().enumerate() {
        let hash = hex(&g.hash);
        for (ci, c) in g.copies.iter().enumerate() {
            for p in &c.paths {
                write!(
                    out,
                    "{},{hash},{},{},{}\r\n",
                    gi + 1,
                    c.size,
                    ci + 1,
                    csv_field(&p.to_string_lossy())
                )?;
            }
        }
    }
    out.flush()
}

/// Creates `path` for a report; fails if it already exists (never overwrites).
///
/// # Errors
/// When the file exists or cannot be created.
pub fn create_report(path: &Path) -> io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::{Copy, ExactGroup, Grouping};

    fn sample() -> ScanReport {
        ScanReport {
            grouping: Grouping {
                groups: vec![ExactGroup {
                    hash: [0xab; 32],
                    copies: vec![
                        Copy {
                            paths: vec![PathBuf::from(r"F:\a, b.png")],
                            size: 5,
                            file_key: None,
                        },
                        Copy {
                            paths: vec![
                                PathBuf::from(r#"F:\say "hi".png"#),
                                PathBuf::from(r"F:\l.png"),
                            ],
                            size: 5,
                            file_key: None,
                        },
                    ],
                }],
                ..Grouping::default()
            },
            images: 3,
            ..ScanReport::default()
        }
    }

    #[test]
    fn csv_quotes_and_numbers_copies() {
        let mut out = Vec::new();
        write_csv(&mut out, &sample()).unwrap();
        let text = String::from_utf8(out).unwrap();
        let h = "ab".repeat(32);
        assert_eq!(
            text,
            format!(
                "group,hash,size,copy,path\r\n1,{h},5,1,\"F:\\a, b.png\"\r\n\
                 1,{h},5,2,\"F:\\say \"\"hi\"\".png\"\r\n1,{h},5,2,F:\\l.png\r\n"
            )
        );
    }

    #[test]
    fn json_has_the_summary_and_groups() {
        let mut out = Vec::new();
        write_json(&mut out, &sample(), &[PathBuf::from(r"F:\")]).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["summary"]["exact_groups"], 1);
        assert_eq!(v["summary"]["extra_copies"], 1);
        assert_eq!(v["summary"]["extra_bytes"], 5);
        assert_eq!(v["groups"][0]["copies"][1][0], r#"F:\say "hi".png"#);
        assert_eq!(v["roots"][0], r"F:\");
    }

    #[test]
    fn reports_never_overwrite() {
        let dir = std::env::temp_dir().join(format!("mediadiff-report-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("r.json");
        drop(create_report(&path).unwrap());
        assert_eq!(
            create_report(&path).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "removes the test's own temp folder"
        )]
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
