//! Measures the app's decisions on labeled pairs through the app's own code, so a score is what a
//! user would get.
//!
//! ```text
//! pair_eval targets <session.sqlite>         every yellow alert, its queue and AI mode
//! pair_eval vlm <pairs.jsonl> <endpoint>     one model verdict per pair (`src/ai.rs`)
//! pair_eval metrics <pairs.jsonl>            layered check of every pair, no candidate search
//! ```
//!
//! All read and print JSON lines (stdout) and keep every input field, so labels in the input file
//! travel to the output. `scripts/vlm-score.py` and `scripts/green-sweep.py` read the outputs.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mediadiff::ai::{AiConfig, AiPairMode, classify_pair};
use mediadiff::i18n::Lang;
use mediadiff::session::{ReviewSession, YellowCategory};
use mediadiff::verify::{PairInput, VerifyOptions, geom, verify_pair};
use mediadiff::{decode, format};
use serde_json::{Value, json};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn targets(session: &str) -> Res<()> {
    let mut out = std::io::stdout().lock();
    for al in ReviewSession::open(Path::new(session))?.yellow_alerts()? {
        // Same choice as `ReviewWorkspace::collect_ai_review_targets(YellowCategory::Similar)`.
        let mode = if al.base_category() == YellowCategory::Similar {
            "similar"
        } else if al.is_borderline_geom_variant() {
            "borderline"
        } else {
            "locked" // the model may describe it, never move it
        };
        let row = json!({
            "id": al.id, "mode": mode, "queue": al.base_category().label(), "a": al.rep_a, "b": al.rep_b, "class": al.class,
            "sscd": al.sscd_cosine, "phash8": al.phash_best8, "orient": al.orient,
            "geom": al.geom_inliers, "same": al.geom_same, "grad": al.frame_grad_cos, "cell_err": al.cell_err,
        });
        writeln!(out, "{row}")?;
    }
    Ok(())
}

fn read_rows(path: &str) -> Res<Vec<Value>> {
    BufReader::new(std::fs::File::open(path)?)
        .lines()
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}

type Decoded = (decode::DecodedImage, Option<[u8; 32]>);

fn load(path: &str) -> Result<Decoded, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let kind = format::sniff(
        &bytes[..bytes.len().min(format::SNIFF_LEN)],
        Path::new(path),
    );
    let mut img = decode::decode_image(kind, &bytes).map_err(|e| e.reason)?;
    let (thumbs, native) = decode::decode_for_verify(kind, &bytes, true).map_err(|e| e.reason)?;
    img.thumbs = thumbs;
    Ok((img, native))
}

fn measure(row: &mut Value) -> Result<(), String> {
    let path = |k: &str| row[k].as_str().ok_or(format!("missing field {k}"));
    let (pa, pb) = (path("a")?, path("b")?);
    let ((a, na), (b, nb)) = (load(pa)?, load(pb)?);
    let v = verify_pair(
        &PairInput {
            hash_a: [0; 32],
            hash_b: [1; 32],
            rep_a: Arc::from(Path::new(pa)),
            rep_b: Arc::from(Path::new(pb)),
            feat_a: &a.features,
            feat_b: &b.features,
            thumbs_a: Some(&a.thumbs),
            thumbs_b: Some(&b.thumbs),
            sscd_cosine: None,
            sscd_csls: None,
            native_same_pixels: na.is_some() && na == nb,
        },
        &VerifyOptions::default(),
    );
    row["got"] = format!("{:?}", v.class).into();
    row["certainty"] = format!("{:?}", v.certainty).into();
    row["blocks"] = v.blocking_attrs.len().into();
    row["orient"] = v.orient.into();
    row["ar_log"] = v.ar_log.into();
    row["tiny"] = v.tiny.into();
    row["phash8"] = v.phash_best8.into();
    let (ta, tb) = (&a.thumbs[0], &b.thumbs[0]);
    let geom = v.geom.or_else(|| geom::verify_geometry(ta, tb));
    row["geom"] = geom.map(|g| g.inliers).into();
    if let Some(g) = geom {
        row["same"] = geom::overlap_same(ta, tb, &g).into();
    }
    if let Some(f) = v.frame {
        row["frame"] = json!({
            "mean": f.mean, "p99": f.p99, "max": f.max, "cell_err": f.cell_err,
            "cell_bias": f.cell_bias, "glob_bias": f.glob_bias, "grad": f.grad_cos,
        });
    }
    Ok(())
}

fn metrics(pairs: &str) -> Res<()> {
    let rows = read_rows(pairs)?;
    let next = AtomicUsize::new(0);
    let out = Mutex::new(std::io::stdout());
    let threads = std::thread::available_parallelism()?.get().min(12);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(row) = rows.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut row = row.clone();
                    if let Err(e) = measure(&mut row) {
                        row["error"] = e.into();
                    }
                    if let Ok(mut o) = out.lock() {
                        let _ = writeln!(o, "{row}");
                    }
                }
            });
        }
    });
    Ok(())
}

fn vlm(pairs: &str, endpoint: &str) -> Res<()> {
    let cfg = AiConfig {
        endpoint: endpoint.to_owned(),
        ..AiConfig::default()
    };
    let mut out = std::io::stdout().lock();
    for mut row in read_rows(pairs)? {
        let field = |k: &str| row[k].as_str().ok_or(format!("missing field {k}"));
        let mode = match field("mode")? {
            "similar" => AiPairMode::SimilarSemantic,
            "borderline" => AiPairMode::BorderlineVariant,
            other => return Err(format!("unknown mode {other}").into()),
        };
        let (a, b) = (field("a")?.to_owned(), field("b")?.to_owned());
        let t = Instant::now();
        match classify_pair(&cfg, Path::new(&a), Path::new(&b), mode, Lang::En) {
            Ok(v) => {
                row["pred"] = v.class.label().into();
                row["confidence"] = v.confidence.into();
                row["reason"] = v.reason.into();
            }
            Err(e) => row["error"] = e.to_string().into(),
        }
        row["ms"] = (t.elapsed().as_millis() as u64).into();
        writeln!(out, "{row}")?;
    }
    Ok(())
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["targets", session] => targets(session),
        ["vlm", pairs, endpoint] => vlm(pairs, endpoint),
        ["metrics", pairs] => metrics(pairs),
        _ => Err(
            "usage: pair_eval targets <session> | vlm <pairs> <endpoint> | metrics <pairs>".into(),
        ),
    }
}
