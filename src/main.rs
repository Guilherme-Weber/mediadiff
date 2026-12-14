//! mediadiff command line (Stage 2): `mediadiff scan <folder>...` lists, reads, decodes and
//! caches image features (attributes, native pixel hash, 8-orientation perceptual hashes) and
//! reports exact and same-pixel duplicates. Read-only: nothing in the scanned folders is written,
//! moved or deleted.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use mediadiff::cache::Cache;
use mediadiff::engine::{self, EngineOptions, Phase, Progress, ScanReport, SetOnDrop};
use mediadiff::paths::{is_drive_root, is_within, same_path};
use mediadiff::read::ReadOptions;
use mediadiff::report;
use mediadiff::scan::RealFs;

static CANCEL: AtomicBool = AtomicBool::new(false);

const USAGE: &str = "\
mediadiff: finds duplicate images (Stage 2: exact + same-pixels + image features, read-only)

Usage:
  mediadiff scan <folder>... [options]

Options:
  --exclude <folder>     Leave a folder out (repeatable)
  --cache <file>         Cache file (default: %LOCALAPPDATA%\\mediadiff\\cache.sqlite)
  --json <file>          Write the JSON report (the file must not exist)
  --csv <file>           Write the CSV of the exact groups (the file must not exist)
  --threads <n>          Files read at the same time (default 8)
  --decode-threads <n>   Decoder worker threads (default: auto, up to 16)
  --exact-only           Skip Stage 2 image decoding (exact byte duplicates only)
  --memory-mib <n>       Bytes in transit at most, in MiB (default 1024)
  --allow-drive-root     Allow scanning a whole drive
  -h, --help             This help
  -V, --version          Version

Ctrl+C stops the scan; what was read and decoded stays in the cache and the next scan resumes.";

struct Args {
    roots: Vec<PathBuf>,
    exclude: Vec<PathBuf>,
    cache: Option<PathBuf>,
    json: Option<PathBuf>,
    csv: Option<PathBuf>,
    threads: usize,
    decode_threads: usize,
    exact_only: bool,
    memory_mib: u64,
    allow_drive_root: bool,
}

enum Command {
    Help,
    Version,
    Scan(Args),
}

fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Command, lexopt::Error> {
    use lexopt::prelude::*;
    let mut p = lexopt::Parser::from_args(args);
    let mut command = None;
    let mut a = Args {
        roots: Vec::new(),
        exclude: Vec::new(),
        cache: None,
        json: None,
        csv: None,
        threads: 8,
        decode_threads: 0,
        exact_only: false,
        memory_mib: 1024,
        allow_drive_root: false,
    };
    while let Some(arg) = p.next()? {
        match arg {
            Short('h') | Long("help") => return Ok(Command::Help),
            Short('V') | Long("version") => return Ok(Command::Version),
            Long("exclude") => a.exclude.push(p.value()?.into()),
            Long("cache") => a.cache = Some(p.value()?.into()),
            Long("json") => a.json = Some(p.value()?.into()),
            Long("csv") => a.csv = Some(p.value()?.into()),
            Long("threads") => a.threads = p.value()?.parse()?,
            Long("decode-threads") => a.decode_threads = p.value()?.parse()?,
            Long("exact-only") => a.exact_only = true,
            Long("memory-mib") => a.memory_mib = p.value()?.parse()?,
            Long("allow-drive-root") => a.allow_drive_root = true,
            Value(v) if command.is_none() => {
                let v = v.string()?;
                if v != "scan" {
                    return Err(format!("unknown command {v:?}").into());
                }
                command = Some(v);
            }
            Value(v) => a.roots.push(v.into()),
            _ => return Err(arg.unexpected()),
        }
    }
    match command {
        None => Ok(Command::Help),
        Some(_) if a.roots.is_empty() => Err("scan needs at least one folder".into()),
        Some(_) if a.threads == 0 || a.memory_mib == 0 => {
            Err("--threads and --memory-mib must be at least 1".into())
        }
        Some(_) => Ok(Command::Scan(a)),
    }
}

fn main() -> ExitCode {
    match parse(std::env::args_os().skip(1)) {
        Ok(Command::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Command::Version) => {
            println!("mediadiff {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(Command::Scan(args)) => match scan(&args) {
            Ok(code) => code,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn default_cache() -> Result<PathBuf, String> {
    let base = std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA is not set: use --cache")?;
    Ok(PathBuf::from(base).join("mediadiff").join("cache.sqlite"))
}

fn scan(args: &Args) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let mut roots = Vec::new();
    for r in &args.roots {
        let abs = std::path::absolute(r)?;
        if !std::fs::metadata(&abs).is_ok_and(|m| m.is_dir()) {
            return Err(format!("not a folder: {}", abs.display()).into());
        }
        if is_drive_root(&abs) && !args.allow_drive_root {
            return Err(format!(
                "{} is a whole drive: pass --allow-drive-root to scan it",
                abs.display()
            )
            .into());
        }
        roots.push(abs);
    }
    let exclude: Vec<PathBuf> = args
        .exclude
        .iter()
        .map(std::path::absolute)
        .collect::<Result<_, _>>()?;
    let cache_path = std::path::absolute(match &args.cache {
        Some(p) => p.clone(),
        None => default_cache()?,
    })?;
    // Stage 1 writes nothing inside the scanned folders: not the cache, not the reports.
    let mut outputs = vec![("cache", cache_path.clone())];
    for (what, out) in [("JSON report", &args.json), ("CSV report", &args.csv)] {
        if let Some(out) = out {
            let out = std::path::absolute(out)?;
            if out.try_exists()? {
                return Err(
                    format!("{} already exists (reports never overwrite)", out.display()).into(),
                );
            }
            let parent_ok = out.parent().is_some_and(Path::is_dir);
            if !parent_ok {
                return Err(
                    format!("the folder of the {what} does not exist: {}", out.display()).into(),
                );
            }
            outputs.push((what, out));
        }
    }
    for (i, (what, out)) in outputs.iter().enumerate() {
        if let Some(root) = roots.iter().find(|r| is_within(out, r)) {
            return Err(format!(
                "the {what} {} is inside the scanned folder {}: put it elsewhere",
                out.display(),
                root.display()
            )
            .into());
        }
        if outputs[..i].iter().any(|(_, o)| same_path(o, out)) {
            return Err(format!("{} is given twice", out.display()).into());
        }
    }
    if let Some(dir) = cache_path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut cache = Cache::open(&cache_path)?;

    ctrlc::set_handler(|| {
        if !CANCEL.swap(true, Ordering::Relaxed) {
            eprintln!("\nCancelling: finishing the files in flight and saving the cache...");
        }
    })?;

    let progress = Progress::default();
    let opts = EngineOptions {
        roots: &roots,
        exclude: &exclude,
        read: ReadOptions {
            threads: args.threads,
            budget: args.memory_mib.saturating_mul(1024 * 1024),
            keep_bytes: !args.exact_only,
        },
        decode: !args.exact_only,
        decode_threads: args.decode_threads,
        batch: 5000,
        cancel: &CANCEL,
        progress: &progress,
    };
    let start = Instant::now();
    eprintln!("Cache: {}", cache_path.display());
    let done = AtomicBool::new(false);
    let report = std::thread::scope(|s| {
        s.spawn(|| show_progress(&progress, &done, start));
        // Set even if the engine panics, so the progress thread ends.
        let _done = SetOnDrop(&done);
        engine::run(&RealFs, &mut cache, &opts, |_, _| {})
    })?;
    print_summary(&report, start.elapsed(), &cache_path);

    if report.cancelled {
        eprintln!("Cancelled: run the same command again to resume from the cache.");
        return Ok(ExitCode::from(130));
    }
    if let Some(path) = &args.json {
        report::write_json(report::create_report(path)?, &report, &roots)?;
        println!("JSON report: {}", path.display());
    }
    if let Some(path) = &args.csv {
        report::write_csv(report::create_report(path)?, &report)?;
        println!("CSV report: {}", path.display());
    }
    Ok(ExitCode::SUCCESS)
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / 1_048_576.0
}

fn show_progress(p: &Progress, done: &AtomicBool, start: Instant) {
    let tty = std::io::stderr().is_terminal();
    let every = if tty {
        Duration::from_millis(250)
    } else {
        Duration::from_secs(30)
    };
    let mut last = Instant::now();
    let mut read_start: Option<(Instant, u64)> = None;
    while !done.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(50));
        if last.elapsed() < every {
            continue;
        }
        last = Instant::now();
        let r = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        let line = match p.phase() {
            Phase::Listing => format!(
                "Listing: {} folders, {} files",
                r(&p.scan.folders),
                r(&p.scan.files)
            ),
            Phase::Cache => format!("Checking the cache for {} files", r(&p.scan.files)),
            Phase::Reading => {
                let (n, total, bytes) = (r(&p.read), r(&p.to_read), r(&p.read_bytes));
                let (t0, n0) = *read_start.get_or_insert((Instant::now(), n));
                let secs = t0.elapsed().as_secs_f64().max(0.001);
                let rate = (n - n0) as f64 / secs;
                let eta = if rate > 0.0 {
                    format!("{:.0} min left", (total - n) as f64 / rate / 60.0)
                } else {
                    String::new()
                };
                format!(
                    "Reading: {n}/{total} files, {:.0} MiB, {rate:.0} files/s, {eta} ({} cached, {} decoded, {} skipped)",
                    mib(bytes),
                    r(&p.cached),
                    r(&p.decoded),
                    r(&p.skipped_images)
                )
            }
            Phase::Saving => "Saving the cache".to_owned(),
            Phase::Done => break,
        };
        let elapsed = start.elapsed().as_secs();
        let mut err = std::io::stderr().lock();
        if tty {
            let _ = write!(err, "\r[{elapsed:>5}s] {line:<100}");
        } else {
            let _ = writeln!(err, "[{elapsed:>5}s] {line}");
        }
    }
    if tty {
        let _ = writeln!(std::io::stderr());
    }
}

fn print_summary(r: &ScanReport, elapsed: Duration, cache: &Path) {
    let s = &r.stats;
    println!(
        "Files: {} in {} folders ({} skipped folders, {} empty, {} links, {} cloud placeholders)",
        s.files,
        r.scan.folders,
        r.scan.skipped.len(),
        r.scan.counts.empty,
        r.scan.counts.links,
        r.scan.counts.cloud_placeholders
    );
    println!(
        "Cache: {} hits, {} moved, {} read ({:.1} MiB), {} via hard links, {} failures",
        s.from_cache,
        s.moved,
        s.read,
        mib(s.bytes_read),
        s.hard_link_reuse,
        r.failures.len()
    );
    let kinds: Vec<String> = r
        .kinds
        .iter()
        .map(|(k, n)| format!("{} {n}", k.label()))
        .collect();
    println!("Formats: {}", kinds.join(", "));
    println!(
        "Images: {}; exact groups: {}, extra copies: {} ({:.1} MiB); same-pixels groups: {}; hard-link sets: {}",
        r.images,
        r.grouping.groups.len(),
        report::extra_copies(r),
        mib(r
            .grouping
            .groups
            .iter()
            .map(mediadiff::exact::ExactGroup::extra_bytes)
            .sum()),
        r.same_pixels.len(),
        r.grouping.hard_links.len()
    );
    if s.decoded > 0 || s.features_from_cache > 0 || !r.skipped_images.is_empty() {
        println!(
            "Features: {} decoded, {} from cache, {} skipped images ({} unique)",
            s.decoded,
            s.features_from_cache,
            r.skipped_images.len(),
            s.skipped_images
        );
    }
    println!(
        "Time: {:.1}s (listing {:.1}s, cache {:.1}s, reading {:.1}s, saving {:.1}s); pruned {} rows, {} features; cache {}",
        elapsed.as_secs_f64(),
        s.listing.as_secs_f64(),
        s.lookup.as_secs_f64(),
        s.reading.as_secs_f64(),
        s.saving.as_secs_f64(),
        s.pruned_files,
        s.pruned_features,
        cache.display()
    );
}
