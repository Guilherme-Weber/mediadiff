//! Spike 0: read-only inventory of a reference image library.
//!
//! Lists every file with `mediadiff::scan`, then opens each one **read-only** and reads its first
//! 64 KiB and last 32 bytes (one more read for GIFs: the whole file, to count frames). From that:
//! real format by signature, dimensions, animation, alpha, bit depth, HDR hints, EXIF
//! orientation, cut-file hint (missing end marker), hard links and file id. One CSV row per file
//! plus a summary. A second phase fully decodes a random sample to estimate corrupt files.
//!
//! Usage: cargo run --release --features spikes --example inventory -- <root> <out-dir>
//!        [--threads N] [--sample N] [--skip N] [--limit N] [--no-tail]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use mediadiff::format::{self, Kind};
use mediadiff::scan::{self, RealFs, ScanOptions};

const HEAD: usize = 64 * 1024;
const TAIL: usize = 32;

#[derive(Default, Clone)]
struct Row {
    ext: String,
    kind: Option<Kind>,
    size: u64,
    width: u32,
    height: u32,
    animated: Option<bool>,
    alpha: Option<bool>,
    bits: Option<u8>,
    hdr_hint: bool,
    orientation: Option<u16>,
    tail_ok: Option<bool>,
    file_index: u64,
    volume: u64,
    links: u64,
    error: String,
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(args.get(1).expect("root folder"));
    let out_dir = PathBuf::from(args.get(2).expect("output folder"));
    let flag = |name: &str, default: usize| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let threads = flag("--threads", 8);
    let sample = flag("--sample", 3000);
    std::fs::create_dir_all(&out_dir)?;
    let mut log = new_file(&out_dir.join("inventory-log.txt"))?;

    let t0 = Instant::now();
    let found = scan::scan(&RealFs, std::slice::from_ref(&root), ScanOptions::default());
    let scan_secs = t0.elapsed().as_secs_f64();
    writeln!(
        log,
        "scan: {} files, {} folders, {} skipped folders, counts {:?}, {:.1} s",
        found.files.len(),
        found.folders,
        found.skipped.len(),
        found.counts,
        scan_secs
    )?;
    for s in &found.skipped {
        writeln!(log, "  skipped {} ({:?})", s.path.display(), s.reason)?;
    }
    log.flush()?;

    // Phase 1: headers, in listing order, `threads` readers pulling chunks of 32 files.
    // `--skip`/`--limit` take a slice of the listing (used to probe the thread count).
    let skip = flag("--skip", 0).min(found.files.len());
    let limit = flag("--limit", usize::MAX).min(found.files.len() - skip);
    let no_tail = args.iter().any(|a| a == "--no-tail");
    let files = &found.files[skip..skip + limit];
    let rows: Vec<Mutex<Option<Row>>> = files.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let t1 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let start = next.fetch_add(32, Ordering::Relaxed);
                    if start >= files.len() {
                        break;
                    }
                    for i in start..(start + 32).min(files.len()) {
                        let row = inspect(&files[i].path, files[i].size, no_tail);
                        *rows[i].lock().unwrap() = Some(row);
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
        // Progress line every 30 s.
        s.spawn(|| {
            let mut last = Instant::now();
            while done.load(Ordering::Relaxed) < files.len() {
                std::thread::park_timeout(std::time::Duration::from_millis(200));
                let d = done.load(Ordering::Relaxed);
                if last.elapsed().as_secs() >= 30 {
                    let mut l = log.try_clone().unwrap();
                    let _ = writeln!(
                        l,
                        "progress {d}/{} {:.0} files/s",
                        files.len(),
                        d as f64 / t1.elapsed().as_secs_f64()
                    );
                    last = Instant::now();
                }
            }
        });
    });
    let head_secs = t1.elapsed().as_secs_f64();
    let rows: Vec<Row> = rows
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap_or_default())
        .collect();

    // CSV of every file.
    let mut csv = BufWriter::new(new_file(&out_dir.join("inventory.csv"))?);
    writeln!(
        csv,
        "path,ext,kind,size,width,height,animated,alpha,bits,hdr_hint,orientation,tail_ok,volume,file_index,links,error"
    )?;
    for (f, r) in files.iter().zip(&rows) {
        writeln!(
            csv,
            "\"{}\",{},{},{},{},{},{},{},{},{},{},{},{},{},{},\"{}\"",
            f.path.display().to_string().replace('"', "\"\""),
            r.ext,
            r.kind.map_or("error", Kind::label),
            r.size,
            r.width,
            r.height,
            opt(r.animated),
            opt(r.alpha),
            r.bits.map_or(String::new(), |b| b.to_string()),
            u8::from(r.hdr_hint),
            r.orientation.map_or(String::new(), |o| o.to_string()),
            opt(r.tail_ok),
            r.volume,
            r.file_index,
            r.links,
            r.error.replace('"', "'"),
        )?;
    }
    csv.flush()?;

    // Phase 2: full decode of a random sample of the images the `image` crate can read.
    let decodable: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            matches!(
                r.kind,
                Some(Kind::Jpeg | Kind::Png | Kind::Gif | Kind::WebP | Kind::Bmp | Kind::Tiff)
            )
        })
        .map(|(i, _)| i)
        .collect();
    let picks = pick_sample(&decodable, sample);
    let t2 = Instant::now();
    let decode_results: Vec<(usize, Result<(), String>)> = {
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            picks
                .par_iter()
                .map(|&i| (i, full_decode(&files[i].path)))
                .collect()
        })
    };
    let decode_secs = t2.elapsed().as_secs_f64();

    // Summary.
    let mut sum = new_file(&out_dir.join("inventory-summary.md"))?;
    writeln!(sum, "# Inventory of {}\n", root.display())?;
    writeln!(
        sum,
        "- files: {} in {} folders; total {:.1} GiB",
        files.len(),
        found.folders,
        files.iter().map(|f| f.size).sum::<u64>() as f64 / GIB
    )?;
    writeln!(
        sum,
        "- skipped: {} folders; files: {:?}",
        found.skipped.len(),
        found.counts
    )?;
    writeln!(
        sum,
        "- enumeration: {scan_secs:.1} s ({:.0} files/s)",
        files.len() as f64 / scan_secs
    )?;
    writeln!(
        sum,
        "- header pass ({threads} threads, 64 KiB head + 32 B tail): {head_secs:.0} s ({:.0} files/s)\n",
        files.len() as f64 / head_secs
    )?;

    writeln!(sum, "## By real format\n")?;
    writeln!(
        sum,
        "| kind | files | GiB | ext mismatch | animated | alpha | >8 bit | HDR hint | EXIF rot. | no end marker | read error |"
    )?;
    writeln!(
        sum,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )?;
    let mut by_kind: BTreeMap<String, Vec<&Row>> = BTreeMap::new();
    for r in &rows {
        by_kind
            .entry(r.kind.map_or("error", Kind::label).to_owned())
            .or_default()
            .push(r);
    }
    for (k, rs) in &by_kind {
        let count = |f: &dyn Fn(&Row) -> bool| rs.iter().filter(|r| f(r)).count();
        writeln!(
            sum,
            "| {k} | {} | {:.2} | {} | {} | {} | {} | {} | {} | {} | {} |",
            rs.len(),
            rs.iter().map(|r| r.size).sum::<u64>() as f64 / GIB,
            count(&|r| r.kind.is_some_and(|k| !ext_matches(k, &r.ext))),
            count(&|r| r.animated == Some(true)),
            count(&|r| r.alpha == Some(true)),
            count(&|r| r.bits.is_some_and(|b| b > 8)),
            count(&|r| r.hdr_hint),
            count(&|r| r.orientation.is_some_and(|o| o > 1)),
            count(&|r| r.tail_ok == Some(false)),
            count(&|r| !r.error.is_empty()),
        )?;
    }

    let images: Vec<&Row> = rows
        .iter()
        .filter(|r| r.kind.is_some_and(Kind::is_image))
        .collect();
    writeln!(sum, "\n## Images ({})\n", images.len())?;
    histogram(
        &mut sum,
        "File size",
        &images,
        |r| r.size as f64 / 1024.0,
        &[16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0],
        "KiB",
    )?;
    histogram(
        &mut sum,
        "Megapixels",
        &images,
        |r| f64::from(r.width) * f64::from(r.height) / 1e6,
        &[0.004, 0.1, 0.5, 2.0, 8.0, 16.0, 50.0, 100.0],
        "MP",
    )?;
    histogram(
        &mut sum,
        "Shorter side",
        &images,
        |r| f64::from(r.width.min(r.height)),
        &[64.0, 256.0, 720.0, 1080.0, 2000.0, 4000.0],
        "px",
    )?;
    histogram(
        &mut sum,
        "Aspect ratio (long/short)",
        &images,
        |r| {
            let (a, b) = (r.width.max(r.height), r.width.min(r.height).max(1));
            f64::from(a) / f64::from(b)
        },
        &[1.05, 1.4, 1.8, 2.3, 3.0, 5.0],
        "",
    )?;
    let no_dims = images.iter().filter(|r| r.width == 0).count();
    writeln!(
        sum,
        "Images without dimensions from the header: {no_dims}\n"
    )?;
    let multi_link = rows.iter().filter(|r| r.links > 1).count();
    writeln!(sum, "Files with more than one hard link: {multi_link}\n")?;
    let mut ext_count: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &rows {
        *ext_count.entry(&r.ext).or_default() += 1;
    }
    let mut ext_sorted: Vec<_> = ext_count.into_iter().collect();
    ext_sorted.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    writeln!(
        sum,
        "Top extensions: {:?}\n",
        &ext_sorted[..ext_sorted.len().min(30)]
    )?;

    writeln!(
        sum,
        "## Full decode of a random sample ({} of {} decodable, {decode_secs:.0} s)\n",
        picks.len(),
        decodable.len()
    )?;
    let failed: Vec<_> = decode_results.iter().filter(|(_, r)| r.is_err()).collect();
    writeln!(sum, "Failed: {}\n", failed.len())?;
    for (i, r) in &failed {
        writeln!(
            sum,
            "- {} ({}, tail_ok {}): {}",
            files[*i].path.display(),
            rows[*i].kind.map_or("?", Kind::label),
            opt(rows[*i].tail_ok),
            r.as_ref().unwrap_err()
        )?;
    }
    let tail_bad_ok = decode_results
        .iter()
        .filter(|(i, r)| rows[*i].tail_ok == Some(false) && r.is_ok())
        .count();
    let tail_bad = decode_results
        .iter()
        .filter(|(i, _)| rows[*i].tail_ok == Some(false))
        .count();
    writeln!(
        sum,
        "\nSampled files without end marker: {tail_bad}, of which decoded fine: {tail_bad_ok}"
    )?;
    writeln!(log, "done in {:.0} s", t0.elapsed().as_secs_f64())?;
    Ok(())
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

fn new_file(p: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(p)
}

fn opt(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "1",
        Some(false) => "0",
        None => "",
    }
}

fn ext_matches(kind: Kind, ext: &str) -> bool {
    let ok: &[&str] = match kind {
        Kind::Jpeg => &["jpg", "jpeg", "jpe", "jfif"],
        Kind::Png => &["png", "apng"],
        Kind::Gif => &["gif"],
        Kind::WebP => &["webp"],
        Kind::Bmp => &["bmp", "dib"],
        Kind::Tiff => &["tif", "tiff"],
        Kind::Heif => &["heic", "heif", "hif"],
        Kind::Avif => &["avif"],
        Kind::JpegXl => &["jxl"],
        Kind::Jpeg2000 => &["jp2", "j2k", "jpf", "jpx"],
        Kind::Ico => &["ico", "cur"],
        Kind::Psd => &["psd", "psb"],
        _ => return true,
    };
    ok.contains(&ext)
}

fn histogram(
    out: &mut File,
    title: &str,
    rows: &[&Row],
    value: impl Fn(&Row) -> f64,
    edges: &[f64],
    unit: &str,
) -> std::io::Result<()> {
    let mut counts = vec![0usize; edges.len() + 1];
    for r in rows.iter().filter(|r| r.width > 0 || title == "File size") {
        let v = value(r);
        let bin = edges.iter().position(|&e| v < e).unwrap_or(edges.len());
        counts[bin] += 1;
    }
    writeln!(out, "{title}:\n")?;
    for (i, c) in counts.iter().enumerate() {
        let label = match i {
            0 => format!("< {} {unit}", edges[0]),
            i if i == edges.len() => format!(">= {} {unit}", edges[i - 1]),
            i => format!("{}–{} {unit}", edges[i - 1], edges[i]),
        };
        writeln!(out, "- {label}: {c}")?;
    }
    writeln!(out)
}

/// Deterministic pseudo-random sample (xorshift, fixed seed): the same run picks the same files.
fn pick_sample(from: &[usize], n: usize) -> Vec<usize> {
    if from.len() <= n {
        return from.to_vec();
    }
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut picked = std::collections::BTreeSet::new();
    while picked.len() < n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        picked.insert(from[(state % from.len() as u64) as usize]);
    }
    picked.into_iter().collect()
}

fn full_decode(path: &Path) -> Result<(), String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(&data));
    reader = reader.with_guessed_format().map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(2 << 30);
    reader.limits(limits);
    reader.decode().map(|_| ()).map_err(|e| e.to_string())
}

fn inspect(path: &Path, size: u64, no_tail: bool) -> Row {
    let mut row = Row {
        ext: path
            .extension()
            .map_or_default(|e| e.to_string_lossy().to_ascii_lowercase()),
        size,
        ..Row::default()
    };
    let result = (|| -> std::io::Result<()> {
        let mut f = File::open(path)?;
        if let Ok(info) = winapi_util::file::information(&f) {
            row.file_index = info.file_index();
            row.volume = info.volume_serial_number();
            row.links = info.number_of_links();
        }
        let mut head = Vec::with_capacity(HEAD);
        (&mut f).take(HEAD as u64).read_to_end(&mut head)?;
        let kind = format::sniff(&head, path);
        row.kind = Some(kind);
        if no_tail {
            // Tail not read: one seek less per file.
        } else if size > HEAD as u64 {
            let mut tail = [0u8; TAIL];
            f.seek(SeekFrom::End(-(TAIL as i64)))?;
            f.read_exact(&mut tail)?;
            row.tail_ok = format::tail_looks_complete(kind, &tail);
        } else {
            let from = head.len().saturating_sub(TAIL);
            row.tail_ok = format::tail_looks_complete(kind, &head[from..]);
        }
        if !kind.is_image() {
            return Ok(());
        }
        let mut dims = imagesize::blob_size(&head);
        if dims.is_err() && kind == Kind::Jpeg && size > HEAD as u64 {
            // EXIF with a big thumbnail can push the frame header past 64 KiB.
            let mut more = Vec::new();
            f.seek(SeekFrom::Start(0))?;
            (&mut f).take(1 << 20).read_to_end(&mut more)?;
            dims = imagesize::blob_size(&more);
        }
        if let Ok(d) = dims {
            row.width = u32::try_from(d.width).unwrap_or(u32::MAX);
            row.height = u32::try_from(d.height).unwrap_or(u32::MAX);
        }
        row.animated = format::header_says_animated(kind, &head);
        if kind == Kind::Gif {
            let mut all = head.clone();
            if size > HEAD as u64 {
                f.seek(SeekFrom::Start(HEAD as u64))?;
                f.read_to_end(&mut all)?;
            }
            row.animated = format::gif_frame_count(&all).ok().map(|n| n > 1);
        }
        attributes(kind, &head, &mut row);
        Ok(())
    })();
    if let Err(e) = result {
        row.error = e.to_string();
    }
    row
}

fn attributes(kind: Kind, head: &[u8], row: &mut Row) {
    match kind {
        Kind::Png => {
            // IHDR: bit depth at 24, color type at 25 (4 and 6 carry alpha); tRNS adds alpha.
            row.bits = head.get(24).copied();
            let ct = head.get(25).copied();
            row.alpha =
                Some(matches!(ct, Some(4 | 6)) || head.windows(4).take(HEAD).any(|w| w == b"tRNS"));
        }
        Kind::WebP => {
            if head.get(12..16) == Some(b"VP8X") {
                row.alpha = head.get(20).map(|f| f & 0x10 != 0);
            } else if head.get(12..16) == Some(b"VP8L") {
                row.alpha = head.get(24).map(|b| b & 0x10 != 0);
            } else {
                row.alpha = Some(false);
            }
        }
        Kind::Jpeg => {
            row.orientation = jpeg_orientation(head);
            row.alpha = Some(false);
        }
        Kind::Avif | Kind::Heif => {
            // `pixi` box: bits per channel; an `auxC` alpha box marks transparency.
            if let Some(p) = find(head, b"pixi") {
                row.bits = head.get(p + 9).copied();
            }
            row.alpha = Some(
                find(head, b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha").is_some()
                    || find(head, b"urn:mpeg:hevc:2015:auxid:1").is_some(),
            );
        }
        _ => {}
    }
    row.hdr_hint = find(head, b"hdrgm").is_some()
        || find(head, b"GainMap").is_some()
        || find(head, b"urn:com:photo:aux:hdrgainmap").is_some();
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// EXIF orientation (tag 0x0112 in IFD0) from a JPEG head.
fn jpeg_orientation(h: &[u8]) -> Option<u16> {
    let app1 = find(h, b"Exif\0\0")? + 6;
    let tiff = h.get(app1..)?;
    let le = match tiff.get(0..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |o: usize| {
        let b = tiff.get(o..o + 2)?;
        Some(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let u32_at = |o: usize| {
        let b = tiff.get(o..o + 4)?;
        Some(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let ifd = u32_at(4)? as usize;
    let n = u16_at(ifd)? as usize;
    for i in 0..n.min(512) {
        let e = ifd + 2 + i * 12;
        if u16_at(e)? == 0x0112 {
            return u16_at(e + 8);
        }
    }
    Some(1)
}
