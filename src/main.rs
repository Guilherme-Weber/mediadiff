//! mediadiff command line & desktop UI (Stage 5):
//! - `mediadiff scan <folder>...` runs Stages 1–4 read-only and optionally saves a SQLite review
//!   session (`--session <file>`) or JSON/CSV report.
//! - `mediadiff ui [--session <file>]` opens the GPUI desktop review interface (English / pt-BR).
//! - `mediadiff undo <manifest.json>` safely restores a moved action batch from its manifest.
//! - `mediadiff update [--check]` checks GitHub Releases, verifies SHA-256, and updates in place.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use mediadiff::actions::{self, RealActionBackend};
use mediadiff::embed::{EMBED_MIN_SIDE, EpPreference};
use mediadiff::engine::{self, Phase, Progress, ScanJobConfig, ScanReport, SetOnDrop};
use mediadiff::groups::GreenGroup;
use mediadiff::i18n::Lang;
use mediadiff::knn::{
    DEFAULT_MAX_PHASH, DEFAULT_MIN_COSINE, DEFAULT_TOP_K, KnnEpPreference, KnnOptions,
};
use mediadiff::read::ReadOptions;
use mediadiff::report;
use mediadiff::session::ReviewSession;
use mediadiff::update;
use mediadiff::verify::{CropMode, VerifyOptions};
#[cfg(feature = "ui")]
use mediadiff::workspace::UiOptions;

/// The Windows heap serializes blocks of 16 KiB and up: decoding and verification threads spent more
/// time waiting for each other than working.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

static CANCEL: AtomicBool = AtomicBool::new(false);

const USAGE: &str = "\
mediadiff: precision-first duplicate image finder (CLI + desktop UI)

Usage:
  mediadiff                                  Launch the desktop review UI
  mediadiff ui [--session <file>] [--cache <file>] [--model <file>] [--lang pt-BR|en]
  mediadiff scan <folder>... [options]
  mediadiff undo <manifest.json> [--session <file>]
  mediadiff update [--check]

Scan options:
  --exclude <folder>     Leave a folder out (repeatable)
  --cache <file>         Cache file (default: %LOCALAPPDATA%\\mediadiff\\cache.sqlite)
  --session <file>       Save scan groups & alerts to a SQLite review session
  --json <file>          Write the JSON report (the file must not exist)
  --csv <file>           Write the CSV of the exact groups (the file must not exist)
  --threads <n>          Files read at the same time (default 8)
  --decode-threads <n>   Decoder worker threads (default: auto, up to 16)
  --exact-only           Skip Stage 2 decoding and Stage 3/4 (exact duplicates only)
  --no-embed             Skip Stage 3/4 (Stage 1 + 2 only)
  --no-verify            Skip Stage 4 layered verification and grouping (Stage 1–3 only)
  --crop-mode <off|auto|always> FFT/NCC crop registration mode (default: off)
  --thumb-cache-mib <n>  Thumbnail RAM budget during verification, in MiB (default 2048)
  --all-alerts           Keep every yellow alert, also between images already on review
  --model <file>         Path to sscd_disc_mixup.onnx (auto-discovered if omitted)
  --ep <auto|dml|cuda|cpu>      Execution provider for SSCD embeddings (default: auto)
  --knn-ep <auto|cuda|dml|cpu>  Execution provider for exact f16 neighbor search (default: auto)
  --embed-min-side <n>   Minimum shorter side in px for SSCD embedding (default 64; 0 = all)
  --top-k <n>            Top-k neighbors per image in embedding search (default 32)
  --min-cosine <f>       Minimum SSCD cosine for candidates (default 0.5)
  --max-phash <n>        Maximum 8-orientation pHash Hamming distance (default 48)
  --memory-mib <n>       Bytes in transit at most, in MiB (default 1024)
  --allow-drive-root     Allow scanning a whole drive
  -h, --help             This help
  -V, --version          Version

Ctrl+C stops the scan; what was read, decoded and embedded stays in the cache and the next scan resumes.";

struct Args {
    roots: Vec<PathBuf>,
    exclude: Vec<PathBuf>,
    cache: Option<PathBuf>,
    session: Option<PathBuf>,
    json: Option<PathBuf>,
    csv: Option<PathBuf>,
    threads: usize,
    decode_threads: usize,
    exact_only: bool,
    no_embed: bool,
    no_verify: bool,
    crop_mode: CropMode,
    thumb_cache_mib: u64,
    all_alerts: bool,
    model: Option<PathBuf>,
    ep: EpPreference,
    knn_ep: KnnEpPreference,
    embed_min_side: u32,
    top_k: usize,
    min_cosine: f32,
    max_phash: u32,
    memory_mib: u64,
    allow_drive_root: bool,
}

#[cfg_attr(
    not(feature = "ui"),
    expect(
        dead_code,
        reason = "UI flags stay parsed for CLI compatibility when built without the ui feature"
    )
)]
struct UiArgs {
    session: Option<PathBuf>,
    cache: Option<PathBuf>,
    model: Option<PathBuf>,
    lang: Lang,
}

struct UndoArgs {
    manifest: PathBuf,
    session: Option<PathBuf>,
}

struct UpdateArgs {
    check_only: bool,
}

enum Command {
    Help,
    Version,
    Scan(Box<Args>),
    Ui(UiArgs),
    Undo(UndoArgs),
    Update(UpdateArgs),
}

fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Command, lexopt::Error> {
    use lexopt::prelude::*;
    let mut p = lexopt::Parser::from_args(args);
    let mut command: Option<String> = None;
    let mut lang = Lang::default();
    let mut update_check_only = false;
    let mut a = Args {
        roots: Vec::new(),
        exclude: Vec::new(),
        cache: None,
        session: None,
        json: None,
        csv: None,
        threads: 8,
        decode_threads: 0,
        exact_only: false,
        no_embed: false,
        no_verify: false,
        crop_mode: CropMode::Off,
        thumb_cache_mib: 2048,
        all_alerts: false,
        model: None,
        ep: EpPreference::Auto,
        knn_ep: KnnEpPreference::Auto,
        embed_min_side: EMBED_MIN_SIDE,
        top_k: DEFAULT_TOP_K,
        min_cosine: DEFAULT_MIN_COSINE,
        max_phash: DEFAULT_MAX_PHASH,
        memory_mib: 1024,
        allow_drive_root: false,
    };
    while let Some(arg) = p.next()? {
        match arg {
            Short('h') | Long("help") => return Ok(Command::Help),
            Short('V') | Long("version") => return Ok(Command::Version),
            Long("exclude") => a.exclude.push(p.value()?.into()),
            Long("cache") => a.cache = Some(p.value()?.into()),
            Long("session") => a.session = Some(p.value()?.into()),
            Long("json") => a.json = Some(p.value()?.into()),
            Long("csv") => a.csv = Some(p.value()?.into()),
            Long("lang") => {
                let raw = p.value()?.string()?;
                lang = Lang::parse(&raw)
                    .ok_or_else(|| format!("invalid --lang {raw:?} (expected pt-BR|en)"))?;
            }
            Long("threads") => a.threads = p.value()?.parse()?,
            Long("decode-threads") => a.decode_threads = p.value()?.parse()?,
            Long("exact-only") => a.exact_only = true,
            Long("no-embed") => a.no_embed = true,
            Long("no-verify") => a.no_verify = true,
            Long("crop-mode") => {
                let raw = p.value()?.string()?;
                a.crop_mode = CropMode::parse(&raw).ok_or_else(|| {
                    format!("invalid --crop-mode {raw:?} (expected off|auto|always)")
                })?;
            }
            Long("thumb-cache-mib") => a.thumb_cache_mib = p.value()?.parse()?,
            Long("all-alerts") => a.all_alerts = true,
            Long("model") => a.model = Some(p.value()?.into()),
            Long("ep") => {
                let raw = p.value()?.string()?;
                a.ep = EpPreference::parse(&raw)
                    .ok_or_else(|| format!("invalid --ep {raw:?} (expected auto|dml|cuda|cpu)"))?;
            }
            Long("knn-ep") => {
                let raw = p.value()?.string()?;
                a.knn_ep = KnnEpPreference::parse(&raw).ok_or_else(|| {
                    format!("invalid --knn-ep {raw:?} (expected auto|cuda|dml|cpu)")
                })?;
            }
            Long("embed-min-side") => a.embed_min_side = p.value()?.parse()?,
            Long("top-k") => a.top_k = p.value()?.parse()?,
            Long("min-cosine") => a.min_cosine = p.value()?.parse()?,
            Long("max-phash") => a.max_phash = p.value()?.parse()?,
            Long("memory-mib") => a.memory_mib = p.value()?.parse()?,
            Long("allow-drive-root") => a.allow_drive_root = true,
            Long("check") => update_check_only = true,
            Value(v) if command.is_none() => {
                let v = v.string()?;
                if !matches!(v.as_str(), "scan" | "ui" | "undo" | "update") {
                    return Err(format!("unknown command {v:?}").into());
                }
                command = Some(v);
            }
            Value(v) => a.roots.push(v.into()),
            _ => return Err(arg.unexpected()),
        }
    }
    match command.as_deref() {
        None => {
            if !a.exclude.is_empty()
                || a.json.is_some()
                || a.csv.is_some()
                || a.exact_only
                || a.no_embed
                || a.no_verify
                || a.allow_drive_root
            {
                return Err("scan options require the `scan <folder>...` command".into());
            }
            Ok(Command::Ui(UiArgs {
                session: a.session,
                cache: a.cache,
                model: a.model,
                lang,
            }))
        }
        Some("ui") => Ok(Command::Ui(UiArgs {
            session: a.session,
            cache: a.cache,
            model: a.model,
            lang,
        })),
        Some("undo") => {
            let Some(manifest) = a.roots.into_iter().next() else {
                return Err("undo needs a <manifest.json> path".into());
            };
            Ok(Command::Undo(UndoArgs {
                manifest,
                session: a.session,
            }))
        }
        Some("update") => Ok(Command::Update(UpdateArgs {
            check_only: update_check_only,
        })),
        Some("scan") if a.roots.is_empty() => Err("scan needs at least one folder".into()),
        Some("scan") if a.threads == 0 || a.memory_mib == 0 => {
            Err("--threads and --memory-mib must be at least 1".into())
        }
        Some("scan") if a.top_k == 0 || a.thumb_cache_mib == 0 => {
            Err("--top-k and --thumb-cache-mib must be at least 1".into())
        }
        Some("scan") if !(0.0..=1.0).contains(&a.min_cosine) => {
            Err("--min-cosine must be between 0.0 and 1.0".into())
        }
        Some("scan") if a.max_phash > 256 => Err("--max-phash must be between 0 and 256".into()),
        Some("scan") => Ok(Command::Scan(Box::new(a))),
        Some(other) => Err(format!("unknown command {other:?}").into()),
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
        Ok(Command::Ui(args)) => match run_ui_cmd(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::Undo(args)) => match run_undo_cmd(&args) {
            Ok(code) => code,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::Update(args)) => match run_update_cmd(&args) {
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

#[cfg(feature = "ui")]
fn run_ui_cmd(args: &UiArgs) -> Result<(), Box<dyn std::error::Error>> {
    let cache_path = std::path::absolute(match &args.cache {
        Some(p) => p.clone(),
        None => default_cache()?,
    })?;
    let initial_session = match &args.session {
        Some(p) => Some(std::path::absolute(p)?),
        None => None,
    };
    let model_path = match &args.model {
        Some(p) => Some(std::path::absolute(p)?),
        None => None,
    };
    #[cfg(windows)]
    mediadiff::win::detach_owned_console();
    mediadiff::gpui_ui::run_ui(&UiOptions {
        initial_session,
        cache_path,
        model_path,
        lang: args.lang,
    })
}

#[cfg(not(feature = "ui"))]
fn run_ui_cmd(_args: &UiArgs) -> Result<(), Box<dyn std::error::Error>> {
    Err("this binary was built without the desktop UI (`--features ui`)".into())
}

fn run_update_cmd(args: &UpdateArgs) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let check = update::check_latest_release(update::CURRENT_VERSION)?;
    match check {
        update::UpdateCheck::UpToDate { current, latest } => {
            println!("mediadiff v{current} is up to date (latest: v{latest}).");
            Ok(ExitCode::SUCCESS)
        }
        update::UpdateCheck::Available { current, release } => {
            let mib = release.zip_size as f64 / (1024.0 * 1024.0);
            println!(
                "Update available: v{} (current: v{current}, {mib:.1} MiB) — {}",
                release.version, release.html_url
            );
            if args.check_only {
                return Ok(ExitCode::SUCCESS);
            }
            let exe = std::env::current_exe()?;
            let install_dir = exe
                .parent()
                .ok_or("cannot determine mediadiff executable directory")?;
            update::validate_install_dir(install_dir)?;
            println!("Downloading {} and verifying SHA-256...", release.zip_name);
            let staged = update::download_and_stage(&release)?;
            println!(
                "SHA-256 verified ({}). Applying update...",
                staged.sha256_hex
            );
            update::spawn_detached_apply(&staged, install_dir, false)?;
            println!(
                "Update to v{} scheduled in '{}'; preserving models/, vlm/, and sessions.",
                staged.version,
                install_dir.display()
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn run_undo_cmd(args: &UndoArgs) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let manifest_path = std::path::absolute(&args.manifest)?;
    let manifest = actions::read_manifest(&manifest_path)?;
    let out = actions::undo_manifest(&RealActionBackend, &manifest);
    println!(
        "Undo {}: {} restored, {} skipped (destination exists), {} skipped (missing/changed), {} recycled (restore via Windows Recycle Bin), {} failed",
        manifest.batch_id,
        out.restored,
        out.skipped_destination_exists,
        out.skipped_missing_or_changed,
        out.recycled_manual_restore,
        out.failed
    );
    for err in &out.errors {
        eprintln!("  error: {err}");
    }
    if out.failed == 0
        && let Some(sess_path) = &args.session
    {
        let mut sess = ReviewSession::open(&std::path::absolute(sess_path)?)?;
        sess.mark_batch_undone(&manifest.batch_id)?;
    }
    Ok(if out.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn default_cache() -> Result<PathBuf, String> {
    let base = std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA is not set: use --cache")?;
    Ok(PathBuf::from(base).join("mediadiff").join("cache.sqlite"))
}

fn scan(args: &Args) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let cache_path = match &args.cache {
        Some(p) => p.clone(),
        None => default_cache()?,
    };
    let mut report_outputs = Vec::new();
    if let Some(p) = &args.json {
        report_outputs.push(("JSON report", p.clone()));
    }
    if let Some(p) = &args.csv {
        report_outputs.push(("CSV report", p.clone()));
    }
    let budget = usize::try_from(args.thumb_cache_mib.max(16).saturating_mul(1024 * 1024))
        .unwrap_or(usize::MAX);
    let cfg = ScanJobConfig {
        roots: args.roots.clone(),
        exclude: args.exclude.clone(),
        cache_path,
        session_path: args.session.clone(),
        report_outputs,
        read: ReadOptions {
            threads: args.threads,
            budget: args.memory_mib.saturating_mul(1024 * 1024),
            keep_bytes: !args.exact_only,
        },
        decode: !args.exact_only,
        decode_threads: args.decode_threads,
        run_stage3: !args.exact_only && !args.no_embed,
        run_stage4: !args.exact_only && !args.no_embed && !args.no_verify,
        model_path: args.model.clone(),
        embed_ep: args.ep,
        embed_min_side: args.embed_min_side,
        knn: KnnOptions {
            ep: args.knn_ep,
            top_k: args.top_k,
            min_cosine: args.min_cosine,
            max_phash: args.max_phash,
            ..KnnOptions::default()
        },
        verify: VerifyOptions {
            crop_mode: args.crop_mode,
            thumb_budget_bytes: budget,
            ..VerifyOptions::default()
        },
        all_alerts: args.all_alerts,
        allow_drive_root: args.allow_drive_root,
    };
    // Pre-validate before registering Ctrl+C or printing banners.
    let pre = engine::validate_scan_job(&cfg)?;
    if cfg.run_stage3 {
        if let Some(p) = &pre.model_path {
            eprintln!("Model: {}", p.display());
        } else {
            eprintln!(
                "Model: not found (running pHash8 candidates only; pass --model <sscd_disc_mixup.onnx>)"
            );
        }
    }
    eprintln!("Cache: {}", pre.cache_path.display());

    ctrlc::set_handler(|| {
        if !CANCEL.swap(true, Ordering::Relaxed) {
            eprintln!("\nCancelling: finishing the files in flight and saving the cache...");
        }
    })?;

    let progress = Progress::default();
    let start = Instant::now();
    let done = AtomicBool::new(false);
    let outcome = std::thread::scope(|s| {
        s.spawn(|| show_progress(&progress, &done, start));
        // Set even if the engine panics, so the progress thread ends.
        let _done = SetOnDrop(&done);
        engine::run_scan_job(&cfg, &CANCEL, &progress)
    })?;
    for msg in &outcome.warnings {
        eprintln!("Warning: {msg}");
    }
    print_summary(
        &outcome.report,
        start.elapsed(),
        &outcome.validated.cache_path,
    );

    if outcome.report.cancelled {
        eprintln!("Cancelled: run the same command again to resume from the cache.");
        return Ok(ExitCode::from(130));
    }
    if let Some(path) = &outcome.validated.session_path {
        println!("Review session: {}", path.display());
    }
    if let Some(path) = &args.json {
        report::write_json(
            report::create_report(path)?,
            &outcome.report,
            &outcome.validated.roots,
        )?;
        println!("JSON report: {}", path.display());
    }
    if let Some(path) = &args.csv {
        report::write_csv(report::create_report(path)?, &outcome.report)?;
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
                    "Reading: {n}/{total} files, {:.0} MiB, {rate:.0} files/s, {eta} ({} cached, {} decoded, {} embedded, {} skipped)",
                    mib(bytes),
                    r(&p.cached),
                    r(&p.decoded),
                    r(&p.embedded),
                    r(&p.skipped_images)
                )
            }
            Phase::Saving => "Saving the cache".to_owned(),
            Phase::Searching => "Searching nearest neighbors and pHash candidates".to_owned(),
            Phase::Verifying => format!(
                "Verifying candidates: {}/{}",
                r(&p.verified),
                r(&p.to_verify)
            ),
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
    if s.embed_backend.is_some() || s.knn.total_pairs > 0 || s.knn.phash_items > 0 {
        let eb = s.embed_backend.map_or("none", |b| b.label());
        let kb = s.knn.backend.map_or("none", |b| b.label());
        println!(
            "Stage 3: embed={eb} ({} new, {} from cache), knn={kb} ({} SSCD + {} pHash8 -> {} candidates)",
            s.embedded,
            s.embeddings_from_cache,
            s.knn.sscd_pairs,
            s.knn.phash_pairs,
            s.knn.total_pairs
        );
    }
    let v = &s.verify;
    if v.candidates_in > 0 || !r.green_groups.is_empty() || !r.yellow_alerts.is_empty() {
        let g_extra: u64 = r.green_groups.iter().map(GreenGroup::extra_copies).sum();
        let g_bytes: u64 = r.green_groups.iter().map(GreenGroup::extra_bytes).sum();
        println!(
            "Stage 4: {} verified ({} green [{} same-px, {} reenc], {} yellow [{} edited, {} similar], {} diff; {} thumbs, {} native-hash) -> {} green groups ({g_extra} extra, {:.1} MiB), {} yellow alerts ({} more only link images already on review)",
            v.candidates_in,
            v.green_same_pixels + v.green_reencoded,
            v.green_same_pixels,
            v.green_reencoded,
            v.yellow_edited + v.yellow_similar,
            v.yellow_edited,
            v.yellow_similar,
            v.different,
            v.thumbs_decoded,
            v.native_hashes_computed,
            r.green_groups.len(),
            mib(g_bytes),
            r.yellow_alerts.len(),
            s.groups.yellow_omitted
        );
    }
    println!(
        "Time: {:.1}s (listing {:.1}s, cache {:.1}s, reading {:.1}s, saving {:.1}s, search {:.1}s, verify {:.1}s); pruned {} rows, {} features; cache {}",
        elapsed.as_secs_f64(),
        s.listing.as_secs_f64(),
        s.lookup.as_secs_f64(),
        s.reading.as_secs_f64(),
        s.saving.as_secs_f64(),
        s.searching.as_secs_f64(),
        s.verifying.as_secs_f64(),
        s.pruned_files,
        s.pruned_features,
        cache.display()
    );
}
