//! Thin Slint 1.19 GUI adapter for Stage 5 (v2 plan, steps 12–14).
//!
//! All domain logic lives in UI-agnostic Rust modules (`engine`, `verify`, `groups`, `actions`,
//! `session`, `comparer`, `i18n`); this module only binds `ui/app.slint` models and callbacks so a
//! future front-end migration (e.g. GPUI) requires touching only this adapter.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use crossbeam_channel::Sender;
use slint::{
    ComponentHandle, Image, ModelRc, Rgba8Pixel, SharedPixelBuffer, SharedString, VecModel, Weak,
};

use crate::actions::{self, ActionKind, RealActionBackend};
use crate::cache::Cache;
use crate::comparer::{self, CompareMode, ImageLru, ZoomState};
use crate::decode::RgbaImage;
use crate::embed::{self, DEFAULT_BATCH_SIZE, EMBED_MIN_SIDE, EpPreference};
use crate::engine::{self, EngineOptions, Phase, Progress, Stage3Options, Stage4Options};
use crate::groups::GreenGroup;
use crate::i18n::{self, Lang};
use crate::knn::{KnnEpPreference, KnnOptions};
use crate::paths::{is_within, path_key};
use crate::read::ReadOptions;
use crate::scan::RealFs;
use crate::session::{
    AutoSelectRule, Decision, FolderPairSummary, FolderRulePreview, ReviewSession, SessionBatch,
    StoredGreenGroup, StoredYellowAlert,
};
use crate::verify::{self, CropMatch, CropMode, VerifyOptions};

slint::include_modules!();

/// Launch options for [`run_ui`].
#[derive(Debug, Clone)]
pub struct UiOptions {
    pub initial_session: Option<PathBuf>,
    pub cache_path: PathBuf,
    pub model_path: Option<PathBuf>,
    pub lang: Lang,
}

/// Payload returned by background session loading.
struct LoadedSessionData {
    path: PathBuf,
    roots: Vec<PathBuf>,
    stored_greens: Vec<StoredGreenGroup>,
    green_groups: Vec<GreenGroup>,
    yellow_alerts: Vec<StoredYellowAlert>,
    decisions: HashMap<(u64, String), Decision>,
    disposed_keys: HashSet<String>,
    folder_pairs: Vec<FolderPairSummary>,
    batches: Vec<SessionBatch>,
}

/// Request sent to the persistent background preview worker thread.
struct PreviewRequest {
    req_id: u64,
    lang: Lang,
    left_path: PathBuf,
    right_path: PathBuf,
    left_cached: Option<Arc<RgbaImage>>,
    right_cached: Option<Arc<RgbaImage>>,
    want_diff: bool,
    orient: u8,
    mtime_paths: Vec<PathBuf>,
    prefetch: Vec<PathBuf>,
}

/// Events produced by background threads and drained on the Slint UI thread.
enum AsyncEvent {
    PreviewReady {
        req_id: u64,
        left: Option<(PathBuf, Arc<RgbaImage>)>,
        right: Option<(PathBuf, Arc<RgbaImage>)>,
        diff: Option<((String, String, u8), Arc<RgbaImage>)>,
        mtimes: Vec<(String, Option<u64>)>,
    },
    Prefetched {
        path: PathBuf,
        img: Arc<RgbaImage>,
    },
    SessionLoaded {
        path: PathBuf,
        result: Result<Box<LoadedSessionData>, String>,
    },
    ScanFinished(Result<PathBuf, String>),
}

/// UI-side application state owned on the Slint event-loop thread.
struct AppState {
    lang: Lang,
    cache_path: PathBuf,
    model_path: Option<PathBuf>,
    session_path: Option<PathBuf>,
    session: Option<ReviewSession>,
    roots: Vec<PathBuf>,

    // Loaded review data.
    stored_greens: Vec<StoredGreenGroup>,
    green_groups: Vec<GreenGroup>,
    yellow_alerts: Vec<StoredYellowAlert>,
    decisions: HashMap<(u64, String), Decision>,
    /// `path_key`s already moved or recycled in non-undone batches (so UI survivor guards never
    /// count already-disposed files as survivors, and Undo cleanly restores them).
    disposed_keys: HashSet<String>,
    folder_pairs: Vec<FolderPairSummary>,
    batches: Vec<SessionBatch>,

    // Active selection & comparer state.
    selected_green: Option<usize>,
    selected_yellow: Option<usize>,
    selected_member: usize,
    selected_folder_pair: Option<usize>,
    folder_keep_a: bool,
    folder_preview: Option<FolderRulePreview>,
    folder_downgrade_confirmed: bool,

    compare_mode: CompareMode,
    zoom: ZoomState,
    active_crop: Option<CropMatch>,
    lru: ImageLru,
    mtime_cache: HashMap<String, Option<u64>>,
    diff_cache: Option<((String, String, u8), Arc<RgbaImage>)>,

    // Background worker channels and shared state.
    preview_tx: Sender<PreviewRequest>,
    preview_gen: Arc<AtomicU64>,
    events: Arc<Mutex<Vec<AsyncEvent>>>,
    scan_cancel: Option<Arc<AtomicBool>>,
    loading_session: bool,
}

impl AppState {
    fn new(
        opts: &UiOptions,
        preview_tx: Sender<PreviewRequest>,
        preview_gen: Arc<AtomicU64>,
        events: Arc<Mutex<Vec<AsyncEvent>>>,
    ) -> Self {
        Self {
            lang: opts.lang,
            cache_path: opts.cache_path.clone(),
            model_path: opts.model_path.clone(),
            session_path: opts.initial_session.clone(),
            session: None,
            roots: Vec::new(),
            stored_greens: Vec::new(),
            green_groups: Vec::new(),
            yellow_alerts: Vec::new(),
            decisions: HashMap::new(),
            disposed_keys: HashSet::new(),
            folder_pairs: Vec::new(),
            batches: Vec::new(),
            selected_green: None,
            selected_yellow: None,
            selected_member: 1,
            selected_folder_pair: None,
            folder_keep_a: true,
            folder_preview: None,
            folder_downgrade_confirmed: false,
            compare_mode: CompareMode::SideBySide,
            zoom: ZoomState::default(),
            active_crop: None,
            lru: ImageLru::default(),
            mtime_cache: HashMap::new(),
            diff_cache: None,
            preview_tx,
            preview_gen,
            events,
            scan_cancel: None,
            loading_session: false,
        }
    }

    fn manifests_dir(&self) -> PathBuf {
        self.session_path
            .as_deref()
            .and_then(Path::parent)
            .or_else(|| self.cache_path.parent())
            .unwrap_or_else(|| Path::new("."))
            .join("manifests")
    }

    fn default_session_path(&self) -> PathBuf {
        if let Some(p) = &self.session_path {
            return p.clone();
        }
        self.cache_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("session.sqlite")
    }

    fn apply_loaded_session(&mut self, data: LoadedSessionData) -> Result<(), String> {
        let sess = ReviewSession::open(&data.path).map_err(|e| e.to_string())?;
        self.session_path = Some(data.path);
        self.session = Some(sess);
        self.roots = data.roots;
        self.stored_greens = data.stored_greens;
        self.green_groups = data.green_groups;
        self.yellow_alerts = data.yellow_alerts;
        self.decisions = data.decisions;
        self.disposed_keys = data.disposed_keys;
        self.folder_pairs = data.folder_pairs;
        self.batches = data.batches;
        self.selected_green = (!self.green_groups.is_empty()).then_some(0);
        self.selected_yellow = (!self.yellow_alerts.is_empty()).then_some(0);
        self.selected_member = 1;
        self.selected_folder_pair = (!self.folder_pairs.is_empty()).then_some(0);
        self.folder_preview = None;
        self.folder_downgrade_confirmed = false;
        self.active_crop = None;
        self.diff_cache = None;
        self.zoom.reset();
        Ok(())
    }

    fn discard_keys(&self) -> HashSet<String> {
        self.decisions
            .iter()
            .filter(|&((_, pk), &d)| d == Decision::Discard && !self.disposed_keys.contains(pk))
            .map(|((_, pk), _)| pk.clone())
            .collect()
    }

    /// Returns green groups pruned of copies already moved/recycled in non-undone batches so
    /// `actions::plan_actions` never treats an already-disposed file as a surviving copy.
    fn live_green_groups(&self) -> Vec<GreenGroup> {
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
}

/// Launches the Slint desktop review window (blocks until the user closes it).
///
/// # Errors
/// Returns an error if the Slint window fails to initialize or run.
pub fn run_ui(opts: &UiOptions) -> Result<(), Box<dyn std::error::Error>> {
    let ui = MainWindow::new()?;
    let (preview_tx, preview_rx) = crossbeam_channel::unbounded::<PreviewRequest>();
    let preview_gen = Arc::new(AtomicU64::new(0));
    let events: Arc<Mutex<Vec<AsyncEvent>>> = Arc::new(Mutex::new(Vec::new()));

    // Spawn persistent background preview & metadata worker (keeps the UI thread 100% non-blocking).
    spawn_preview_worker(
        preview_rx,
        Arc::clone(&preview_gen),
        Arc::clone(&events),
        ui.as_weak(),
    );

    let state = Rc::new(RefCell::new(AppState::new(
        opts,
        preview_tx,
        preview_gen,
        events,
    )));

    apply_strings(&ui, opts.lang);
    ui.set_status_text(SharedString::from(i18n::labels(opts.lang).status_ready));

    // ---- Drain async background events on the UI thread ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_poll_async_results(move || {
            let Some(ui) = ui_w.upgrade() else { return };
            let drained: Vec<AsyncEvent> = {
                let ev_arc = Arc::clone(&st.borrow().events);
                let mut guard = ev_arc.lock().unwrap_or_else(PoisonError::into_inner);
                std::mem::take(&mut *guard)
            };
            for ev in drained {
                match ev {
                    AsyncEvent::PreviewReady {
                        req_id,
                        left,
                        right,
                        diff,
                        mtimes,
                    } => {
                        let (is_current, had_mtimes) = {
                            let mut s = st.borrow_mut();
                            let had_m = !mtimes.is_empty();
                            for (k, v) in mtimes {
                                s.mtime_cache.insert(k, v);
                            }
                            if let Some((p, img)) = left {
                                s.lru.insert(&p, img);
                            }
                            if let Some((p, img)) = right {
                                s.lru.insert(&p, img);
                            }
                            if let Some(d) = diff {
                                s.diff_cache = Some(d);
                            }
                            (req_id == s.preview_gen.load(Ordering::Relaxed), had_m)
                        };
                        if is_current {
                            ui.set_preview_loading(false);
                            ui.set_preview_progress(1.0);
                            if had_mtimes && ui.get_active_tab() == 0 {
                                refresh_active_green(&ui, &st);
                            } else {
                                refresh_comparer_images(&ui, &st);
                            }
                        }
                    }
                    AsyncEvent::Prefetched { path, img } => {
                        st.borrow_mut().lru.insert(&path, img);
                    }
                    AsyncEvent::SessionLoaded { path, result } => {
                        st.borrow_mut().loading_session = false;
                        ui.set_loading_session(false);
                        ui.set_busy_bar_visible(false);
                        let lang = st.borrow().lang;
                        match result {
                            Ok(data) => {
                                let res = st.borrow_mut().apply_loaded_session(*data);
                                match res {
                                    Ok(()) => {
                                        refresh_all(&ui, &st);
                                        let msg = if lang == Lang::PtBr {
                                            format!("Sessão aberta: {}", path.display())
                                        } else {
                                            format!("Session loaded: {}", path.display())
                                        };
                                        ui.set_status_text(SharedString::from(msg));
                                    }
                                    Err(e) => {
                                        ui.set_status_text(SharedString::from(format!(
                                            "Error: {e}"
                                        )));
                                    }
                                }
                            }
                            Err(e) => {
                                ui.set_status_text(SharedString::from(format!("Error: {e}")));
                            }
                        }
                    }
                    AsyncEvent::ScanFinished(result) => {
                        ui.set_scanning(false);
                        st.borrow_mut().scan_cancel = None;
                        match result {
                            Ok(sp) => {
                                start_session_load(&ui, &st, sp);
                            }
                            Err(msg) => {
                                ui.set_busy_bar_visible(false);
                                ui.set_status_text(SharedString::from(msg));
                            }
                        }
                    }
                }
            }
        });
    }

    // Load an initial saved session asynchronously when provided on the CLI.
    if let Some(sess_path) = &opts.initial_session {
        start_session_load(&ui, &state, sess_path.clone());
    }

    // ---- Tab switching (refreshes comparer / preview for the newly active tab) ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_select_tab(move |tab| {
            {
                let mut s = st.borrow_mut();
                s.active_crop = None;
                s.zoom.reset();
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_active_tab(tab);
                match tab {
                    0 => refresh_active_green(&ui, &st),
                    1 => refresh_comparer_images(&ui, &st),
                    2 => refresh_folder_preview(&ui, &st),
                    3 => refresh_batches(&ui, &st),
                    _ => {}
                }
            }
        });
    }

    // ---- Language toggle ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_toggle_language(move || {
            let lang = {
                let mut s = st.borrow_mut();
                s.lang = s.lang.toggle();
                s.lang
            };
            if let Some(ui) = ui_w.upgrade() {
                apply_strings(&ui, lang);
                refresh_all(&ui, &st);
            }
        });
    }

    // ---- Open saved session (background thread with progress bar) ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_open_session_file(move || {
            let picked = rfd::FileDialog::new()
                .add_filter("mediadiff session", &["sqlite", "db"])
                .pick_file();
            let Some(path) = picked else { return };
            if let Some(ui) = ui_w.upgrade() {
                start_session_load(&ui, &st, path);
            }
        });
    }

    // ---- Scan folder (background thread with live progress bar) ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_pick_scan_folder(move || {
            let Some(folder) = rfd::FileDialog::new().pick_folder() else {
                return;
            };
            let (cache_path, model_path, session_path, cancel, lang, events) = {
                let mut s = st.borrow_mut();
                if s.scan_cancel.is_some() || s.loading_session {
                    return;
                }
                let cancel = Arc::new(AtomicBool::new(false));
                s.scan_cancel = Some(Arc::clone(&cancel));
                (
                    s.cache_path.clone(),
                    s.model_path.clone(),
                    s.default_session_path(),
                    cancel,
                    s.lang,
                    Arc::clone(&s.events),
                )
            };
            if let Some(ui) = ui_w.upgrade() {
                let lbl = if lang == Lang::PtBr {
                    format!("Varrendo {}...", folder.display())
                } else {
                    format!("Scanning {}...", folder.display())
                };
                ui.set_scanning(true);
                ui.set_busy_bar_visible(true);
                ui.set_busy_indeterminate(true);
                ui.set_busy_progress(0.0);
                ui.set_busy_label(SharedString::from(&lbl));
                ui.set_busy_percent_label(SharedString::from("..."));
                ui.set_status_text(SharedString::from(lbl));
            }
            let progress = Arc::new(Progress::default());
            let ui_prog = ui_w.clone();
            let prog_poll = Arc::clone(&progress);
            let done_flag = Arc::new(AtomicBool::new(false));
            let done_poll = Arc::clone(&done_flag);

            // Live progress bar & status reporter thread.
            std::thread::spawn(move || {
                while !done_poll.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(200));
                    let (msg, frac, indet, pct) = format_progress_bar(&prog_poll, lang);
                    let _ = ui_prog.upgrade_in_event_loop(move |ui| {
                        ui.set_busy_label(SharedString::from(&msg));
                        ui.set_busy_progress(frac);
                        ui.set_busy_indeterminate(indet);
                        ui.set_busy_percent_label(SharedString::from(pct));
                        ui.set_status_text(SharedString::from(msg));
                    });
                }
            });

            // Spawn scan worker; notifies UI via `AsyncEvent::ScanFinished`.
            let ui_done = ui_w.clone();
            std::thread::spawn(move || {
                let result: Result<PathBuf, String> = (|| {
                    let abs_root = std::path::absolute(&folder).map_err(|e| e.to_string())?;
                    if is_within(&cache_path, &abs_root) {
                        return Err("Cache path cannot be inside the scanned folder".into());
                    }
                    if is_within(&session_path, &abs_root) {
                        return Err("Session path cannot be inside the scanned folder".into());
                    }
                    if let Some(p) = cache_path.parent() {
                        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                    }
                    if let Some(p) = session_path.parent() {
                        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                    }
                    let mut cache = Cache::open(&cache_path).map_err(|e| e.to_string())?;
                    let discovered_model =
                        embed::discover_model(model_path.as_deref()).map_err(|e| e.to_string())?;
                    let roots = [abs_root];
                    let opts = EngineOptions {
                        roots: &roots,
                        exclude: &[],
                        read: ReadOptions::default(),
                        decode: true,
                        decode_threads: 0,
                        stage3: Some(Stage3Options {
                            model_path: discovered_model.as_deref(),
                            embed_ep: EpPreference::Auto,
                            batch_size: DEFAULT_BATCH_SIZE,
                            min_side: EMBED_MIN_SIDE,
                            knn: KnnOptions {
                                ep: KnnEpPreference::Auto,
                                ..KnnOptions::default()
                            },
                        }),
                        stage4: Some(Stage4Options {
                            verify: VerifyOptions {
                                crop_mode: CropMode::Off,
                                ..VerifyOptions::default()
                            },
                        }),
                        batch: 5000,
                        cancel: &cancel,
                        progress: &progress,
                    };
                    let report = engine::run(&RealFs, &mut cache, &opts, |_, _| {})
                        .map_err(|e| e.to_string())?;
                    if report.cancelled {
                        return Err(if lang == Lang::PtBr {
                            "Varredura cancelada (progresso salvo no cache).".into()
                        } else {
                            "Scan cancelled (progress saved in cache).".into()
                        });
                    }
                    let saving_lbl = if lang == Lang::PtBr {
                        "Salvando sessão de revisão SQLite..."
                    } else {
                        "Saving SQLite review session..."
                    };
                    let _ = ui_done.upgrade_in_event_loop(move |ui| {
                        ui.set_busy_indeterminate(true);
                        ui.set_busy_label(SharedString::from(saving_lbl));
                        ui.set_busy_percent_label(SharedString::from("99%"));
                    });
                    let mut sess = ReviewSession::open(&session_path).map_err(|e| e.to_string())?;
                    sess.save_scan(&roots, &report).map_err(|e| e.to_string())?;
                    Ok(session_path)
                })();
                done_flag.store(true, Ordering::Relaxed);
                push_async_event(&events, &ui_done, AsyncEvent::ScanFinished(result));
            });
        });
    }

    // ---- Cancel scan ----
    {
        let st = Rc::clone(&state);
        ui.on_cancel_scan(move || {
            if let Some(flag) = &st.borrow().scan_cancel {
                flag.store(true, Ordering::Relaxed);
            }
        });
    }

    // ---- Select green group ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_select_green_group(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            {
                let mut s = st.borrow_mut();
                if i >= s.green_groups.len() {
                    return;
                }
                s.selected_green = Some(i);
                s.selected_member = 1;
                s.active_crop = None;
                s.zoom.reset();
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_green_idx(idx);
                ui.set_selected_member_idx(1);
                refresh_active_green(&ui, &st);
            }
        });
    }

    // ---- Select member inside active green group for right comparer pane ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_select_member_compare(move |midx| {
            let Ok(i) = usize::try_from(midx) else { return };
            st.borrow_mut().selected_member = i;
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_member_idx(midx);
                refresh_comparer_images(&ui, &st);
            }
        });
    }

    // ---- Set Keep / Discard decision for a member in the active green group ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_set_member_decision(move |midx, dec_i| {
            let Ok(mi) = usize::try_from(midx) else {
                return;
            };
            let Some(dec) = Decision::from_i64(i64::from(dec_i)) else {
                return;
            };
            let res: Result<(), String> = (|| {
                let mut s = st.borrow_mut();
                let Some(gi) = s.selected_green else {
                    return Ok(());
                };
                let Some(g) = s.green_groups.get(gi) else {
                    return Ok(());
                };
                let flat = flatten_group_copies(g, s.lang, &s.mtime_cache);
                let Some(target) = flat.get(mi) else {
                    return Ok(());
                };
                let gid = g.id;
                // Guard: never allow discarding the last remaining live non-discarded copy.
                let target_key = path_key(&target.path);
                if s.disposed_keys.contains(&target_key) {
                    return Err(if s.lang == Lang::PtBr {
                        "Arquivo já foi movido/enviado à Lixeira em um lote anterior.".into()
                    } else {
                        "File was already moved or recycled in an earlier batch.".into()
                    });
                }
                if dec == Decision::Discard {
                    let would_survive = flat.iter().enumerate().any(|(idx, slot)| {
                        if idx == mi {
                            false
                        } else {
                            let sk = path_key(&slot.path);
                            if s.disposed_keys.contains(&sk) {
                                return false;
                            }
                            let cur = s
                                .decisions
                                .get(&(gid, sk))
                                .copied()
                                .unwrap_or(Decision::Undecided);
                            cur != Decision::Discard
                        }
                    });
                    if !would_survive {
                        return Err(if s.lang == Lang::PtBr {
                            "Bloqueado: ao menos 1 cópia física deve sobreviver no grupo.".into()
                        } else {
                            "Blocked: at least 1 physical copy must survive in the group.".into()
                        });
                    }
                }
                let path = target.path.clone();
                if let Some(sess) = &mut s.session {
                    sess.set_decision(gid, &path, dec)
                        .map_err(|e| e.to_string())?;
                }
                if dec == Decision::Undecided {
                    s.decisions.remove(&(gid, path_key(&path)));
                } else {
                    s.decisions.insert((gid, path_key(&path)), dec);
                }
                Ok(())
            })();
            if let Some(ui) = ui_w.upgrade() {
                match res {
                    Ok(()) => {
                        refresh_green_list(&ui, &st);
                        refresh_active_green(&ui, &st);
                        refresh_pending_summary(&ui, &st);
                    }
                    Err(msg) => ui.set_status_text(SharedString::from(msg)),
                }
            }
        });
    }

    // ---- Toggle reviewed on active green group / yellow alert ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_toggle_group_reviewed(move || {
            {
                let mut s = st.borrow_mut();
                if let Some(gi) = s.selected_green
                    && let Some(sg) = s.stored_greens.get_mut(gi)
                {
                    sg.reviewed = !sg.reviewed;
                    let (gid, rev) = (sg.id, sg.reviewed);
                    if let Some(sess) = &mut s.session {
                        let _ = sess.set_group_reviewed(gid, rev);
                    }
                }
            }
            if let Some(ui) = ui_w.upgrade() {
                refresh_green_list(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_toggle_alert_reviewed(move || {
            {
                let mut s = st.borrow_mut();
                if let Some(ai) = s.selected_yellow
                    && let Some(al) = s.yellow_alerts.get_mut(ai)
                {
                    al.reviewed = !al.reviewed;
                    let (aid, rev) = (al.id, al.reviewed);
                    if let Some(sess) = &mut s.session {
                        let _ = sess.set_alert_reviewed(aid, rev);
                    }
                }
            }
            if let Some(ui) = ui_w.upgrade() {
                refresh_yellow_list(&ui, &st);
            }
        });
    }

    // ---- Select yellow alert ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_select_yellow_alert(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            {
                let mut s = st.borrow_mut();
                if i >= s.yellow_alerts.len() {
                    return;
                }
                s.selected_yellow = Some(i);
                s.active_crop = None;
                s.zoom.reset();
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_yellow_idx(idx);
                refresh_comparer_images(&ui, &st);
            }
        });
    }

    // ---- Lazy on-demand FFT/NCC crop check on active yellow alert ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_check_crop_active_alert(move || {
            let status = {
                let mut s = st.borrow_mut();
                let Some(ai) = s.selected_yellow else {
                    return;
                };
                let Some(al) = s.yellow_alerts.get(ai).cloned() else {
                    return;
                };
                let (Some(img_a), Some(img_b)) =
                    (s.lru.get_or_load(&al.rep_a), s.lru.get_or_load(&al.rep_b))
                else {
                    return;
                };
                let b_rot = verify::orient_rgba(&img_b, al.orient);
                let a_larger = u64::from(img_a.width) * u64::from(img_a.height)
                    >= u64::from(b_rot.width) * u64::from(b_rot.height);
                if let Some(c) = verify::register_crop(&img_a, &b_rot, true, a_larger) {
                    s.active_crop = Some(c);
                    if let Some(sess) = &mut s.session {
                        let _ = sess.update_alert_crop(al.id, &c);
                    }
                    format!(
                        "Recorte FFT/NCC: ncc={:.3}, cobertura={:.0}%, erro={:.4}",
                        c.ncc,
                        c.cover * 100.0,
                        c.cell_err
                    )
                } else {
                    "Imagem pequena demais para registro de recorte.".to_owned()
                }
            };
            if let Some(ui) = ui_w.upgrade() {
                ui.set_status_text(SharedString::from(status));
                refresh_comparer_images(&ui, &st);
            }
        });
    }

    // ---- Auto-select best quality across all green groups ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_auto_select_best(move || {
            let count = {
                let mut s = st.borrow_mut();
                let rows = crate::session::auto_select(
                    &s.green_groups,
                    &AutoSelectRule::KeepBestQuality,
                );
                if let Some(sess) = &mut s.session {
                    let _ = sess.set_decisions_batch(&rows);
                }
                let mut discarded = 0usize;
                for (gid, path, dec) in rows {
                    if dec == Decision::Discard {
                        discarded += 1;
                    }
                    s.decisions.insert((gid, path_key(&path)), dec);
                }
                discarded
            };
            if let Some(ui) = ui_w.upgrade() {
                refresh_green_list(&ui, &st);
                refresh_active_green(&ui, &st);
                refresh_pending_summary(&ui, &st);
                ui.set_status_text(SharedString::from(format!(
                    "Seleção automática aplicada: {count} cópia(s) marcada(s) para descarte (melhor qualidade mantida)."
                )));
            }
        });
    }

    // ---- Execute safe actions: Recycle Bin / Move to folder ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_run_recycle_bin(move || {
            let msg = execute_gui_action(&st, ActionKind::RecycleBin);
            if let Some(ui) = ui_w.upgrade() {
                refresh_all(&ui, &st);
                ui.set_status_text(SharedString::from(msg));
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_run_move_to_folder(move || {
            let Some(dest) = rfd::FileDialog::new().pick_folder() else {
                return;
            };
            let msg = execute_gui_action(&st, ActionKind::MoveTo { dest_root: dest });
            if let Some(ui) = ui_w.upgrade() {
                refresh_all(&ui, &st);
                ui.set_status_text(SharedString::from(msg));
            }
        });
    }

    // ---- Comparer mode / Blink / Zoom ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_set_compare_mode(move |mode| {
            st.borrow_mut().compare_mode = match mode {
                1 => CompareMode::BlinkA,
                2 => CompareMode::BlinkB,
                3 => CompareMode::DiffMap,
                _ => CompareMode::SideBySide,
            };
            if let Some(ui) = ui_w.upgrade() {
                ui.set_compare_mode(mode);
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_toggle_blink(move || {
            let next = {
                let mut s = st.borrow_mut();
                s.compare_mode = match s.compare_mode {
                    CompareMode::BlinkA => CompareMode::BlinkB,
                    _ => CompareMode::BlinkA,
                };
                if s.compare_mode == CompareMode::BlinkA {
                    1
                } else {
                    2
                }
            };
            if let Some(ui) = ui_w.upgrade() {
                ui.set_compare_mode(next);
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_zoom_in(move || {
            st.borrow_mut().zoom.zoom_in();
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_zoom_out(move || {
            st.borrow_mut().zoom.zoom_out();
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_zoom_reset(move || {
            st.borrow_mut().zoom.reset();
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_pan_view(move |dx, dy| {
            let zoomed = {
                let mut s = st.borrow_mut();
                if s.zoom.zoom > 1.01 {
                    s.zoom.pan(dx, dy);
                    true
                } else {
                    false
                }
            };
            if zoomed && let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }

    // ---- Keyboard up/down stepping ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_step_selection(move |delta| {
            let Some(ui) = ui_w.upgrade() else { return };
            let tab = ui.get_active_tab();
            if tab == 0 {
                let len = st.borrow().green_groups.len();
                if len == 0 {
                    return;
                }
                let cur = st.borrow().selected_green.unwrap_or(0) as isize;
                let next = (cur + delta as isize).clamp(0, len as isize - 1) as usize;
                {
                    let mut s = st.borrow_mut();
                    s.selected_green = Some(next);
                    s.selected_member = 1;
                    s.active_crop = None;
                    s.zoom.reset();
                }
                ui.set_selected_green_idx(next as i32);
                ui.set_selected_member_idx(1);
                ui.invoke_ensure_green_visible(next as i32);
                refresh_active_green(&ui, &st);
            } else if tab == 1 {
                let len = st.borrow().yellow_alerts.len();
                if len == 0 {
                    return;
                }
                let cur = st.borrow().selected_yellow.unwrap_or(0) as isize;
                let next = (cur + delta as isize).clamp(0, len as isize - 1) as usize;
                {
                    let mut s = st.borrow_mut();
                    s.selected_yellow = Some(next);
                    s.active_crop = None;
                    s.zoom.reset();
                }
                ui.set_selected_yellow_idx(next as i32);
                ui.invoke_ensure_yellow_visible(next as i32);
                refresh_comparer_images(&ui, &st);
            }
        });
    }

    // ---- Folder A x Folder B preview & rule application ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_select_folder_pair(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            {
                let mut s = st.borrow_mut();
                if i >= s.folder_pairs.len() {
                    return;
                }
                s.selected_folder_pair = Some(i);
                s.folder_downgrade_confirmed = false;
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_folder_pair_idx(idx);
                refresh_folder_preview(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_preview_folder_direction(move |keep_a| {
            {
                let mut s = st.borrow_mut();
                s.folder_keep_a = keep_a;
                s.folder_downgrade_confirmed = false;
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_folder_keep_a(keep_a);
                refresh_folder_preview(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_confirm_folder_downgrade(move || {
            st.borrow_mut().folder_downgrade_confirmed = true;
            if let Some(ui) = ui_w.upgrade() {
                ui.set_folder_downgrade_confirmed(true);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_apply_folder_rule(move || {
            let applied = {
                let mut s = st.borrow_mut();
                let Some(prev) = s.folder_preview.clone() else {
                    return;
                };
                if !prev.downgrades.is_empty() && !s.folder_downgrade_confirmed {
                    return;
                }
                let mut batch = Vec::new();
                for item in &prev.items {
                    batch.push((item.group_id, item.kept_path.clone(), Decision::Keep));
                    for dp in &item.discard_paths {
                        batch.push((item.group_id, dp.clone(), Decision::Discard));
                    }
                }
                if let Some(sess) = &mut s.session {
                    let _ = sess.set_decisions_batch(&batch);
                }
                let mut n = 0usize;
                for (gid, path, dec) in batch {
                    if dec == Decision::Discard {
                        n += 1;
                    }
                    s.decisions.insert((gid, path_key(&path)), dec);
                }
                n
            };
            if let Some(ui) = ui_w.upgrade() {
                refresh_green_list(&ui, &st);
                refresh_active_green(&ui, &st);
                refresh_pending_summary(&ui, &st);
                ui.set_status_text(SharedString::from(format!(
                    "Regra por pasta aplicada: {applied} arquivo(s) marcado(s) para descarte na aba Verde."
                )));
            }
        });
    }

    // ---- History / Undo batch ----
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(&state);
        ui.on_undo_batch(move |batch_id| {
            let bid = batch_id.to_string();
            let msg = {
                let mut s = st.borrow_mut();
                let Some(batch) = s.batches.iter().find(|b| b.batch_id == bid).cloned() else {
                    return;
                };
                let Some(mpath) = batch.manifest_path else {
                    return;
                };
                match actions::read_manifest(&mpath) {
                    Ok(manifest) => {
                        let undo = actions::undo_manifest(&RealActionBackend, &manifest);
                        if undo.restored > 0 {
                            for e in &manifest.entries {
                                if e.status == actions::EntryStatus::Moved
                                    && e.src.try_exists().unwrap_or(false)
                                {
                                    s.disposed_keys.remove(&path_key(&e.src));
                                }
                            }
                        }
                        if undo.failed == 0
                            && let Some(sess) = &mut s.session
                        {
                            let _ = sess.mark_batch_undone(&bid);
                            if let Ok(bs) = sess.batches() {
                                s.batches = bs;
                            }
                        }
                        if s.lang == Lang::PtBr {
                            format!(
                                "Desfazer {bid}: {} restaurado(s), {} já existente(s), {} ausente/alterado(s), {} erro(s).",
                                undo.restored,
                                undo.skipped_destination_exists,
                                undo.skipped_missing_or_changed,
                                undo.failed
                            )
                        } else {
                            format!(
                                "Undo {bid}: {} restored, {} destination existed, {} missing/changed, {} failed.",
                                undo.restored,
                                undo.skipped_destination_exists,
                                undo.skipped_missing_or_changed,
                                undo.failed
                            )
                        }
                    }
                    Err(e) => format!("Erro ao ler manifesto: {e}"),
                }
            };
            if let Some(ui) = ui_w.upgrade() {
                refresh_all(&ui, &st);
                ui.set_status_text(SharedString::from(msg));
            }
        });
    }

    ui.run()?;
    Ok(())
}

fn execute_gui_action(st: &Rc<RefCell<AppState>>, action: ActionKind) -> String {
    let mut s = st.borrow_mut();
    let lang = s.lang;
    let discards = s.discard_keys();
    if discards.is_empty() {
        return if lang == Lang::PtBr {
            "Nenhum arquivo marcado para descarte.".into()
        } else {
            "No files marked for disposal.".into()
        };
    }
    let live_groups = s.live_green_groups();
    let plan = match actions::plan_actions(&live_groups, &discards, &s.roots, action) {
        Ok(p) => p,
        Err(e) => return format!("Refused: {e}"),
    };
    let manifest_dir = s.manifests_dir();
    match actions::execute_plan(&RealActionBackend, &plan, Some(&manifest_dir)) {
        Ok(outcome) => {
            if let Some(sess) = &mut s.session {
                let _ = sess.record_batch(&outcome);
                if let Ok(bs) = sess.batches() {
                    s.batches = bs;
                }
            }
            // Clear applied discard decisions and mark paths disposed so they are never counted
            // as surviving copies in subsequent batches.
            for entry in &outcome.manifest.entries {
                if matches!(
                    entry.status,
                    actions::EntryStatus::Moved | actions::EntryStatus::Recycled
                ) {
                    let pk = path_key(&entry.src);
                    s.disposed_keys.insert(pk.clone());
                    s.decisions.remove(&(entry.group_id, pk));
                    if let Some(sess) = &mut s.session {
                        let _ = sess.set_decision(entry.group_id, &entry.src, Decision::Undecided);
                    }
                }
            }
            if lang == Lang::PtBr {
                format!(
                    "Lote {}: {} aplicado(s) ({}), {} alterado(s), {} abortado(s) por sobrevivente, {} falha(s).",
                    outcome.manifest.batch_id,
                    outcome.summary.applied,
                    i18n::format_bytes(outcome.summary.bytes_freed),
                    outcome.summary.skipped_changed,
                    outcome.summary.aborted_survivor,
                    outcome.summary.failed
                )
            } else {
                format!(
                    "Batch {}: {} applied ({}), {} changed, {} survivor-aborted, {} failed.",
                    outcome.manifest.batch_id,
                    outcome.summary.applied,
                    i18n::format_bytes(outcome.summary.bytes_freed),
                    outcome.summary.skipped_changed,
                    outcome.summary.aborted_survivor,
                    outcome.summary.failed
                )
            }
        }
        Err(e) => format!("Pre-flight failed: {e}"),
    }
}

fn apply_strings(ui: &MainWindow, lang: Lang) {
    let l = i18n::labels(lang);
    ui.set_strings(UiStrings {
        app_title: l.app_title.into(),
        tab_green: l.tab_green.into(),
        tab_yellow: l.tab_yellow.into(),
        tab_folders: l.tab_folders.into(),
        tab_history: l.tab_history.into(),
        btn_scan_folder: l.btn_scan_folder.into(),
        btn_open_session: l.btn_open_session.into(),
        btn_cancel: l.btn_cancel.into(),
        btn_auto_best: l.btn_auto_best.into(),
        btn_recycle_bin: l.btn_recycle_bin.into(),
        btn_move_folder: l.btn_move_folder.into(),
        btn_undo_batch: l.btn_undo_batch.into(),
        btn_keep: l.btn_keep.into(),
        btn_discard: l.btn_discard.into(),
        btn_reviewed: l.btn_reviewed.into(),
        btn_check_crop: l.btn_check_crop.into(),
        btn_apply_folder_rule: l.btn_apply_folder_rule.into(),
        btn_confirm_downgrade: l.btn_confirm_downgrade.into(),
        btn_lang_switch: l.btn_lang_switch.into(),
        mode_side_by_side: l.mode_side_by_side.into(),
        mode_blink: l.mode_blink.into(),
        mode_diff_map: l.mode_diff_map.into(),
        zoom_in: l.zoom_in.into(),
        zoom_out: l.zoom_out.into(),
        zoom_reset: l.zoom_reset.into(),
        safety_note: l.safety_note.into(),
        yellow_isolation_note: l.yellow_isolation_note.into(),
        keep_a_discard_b: l.keep_a_discard_b.into(),
        keep_b_discard_a: l.keep_b_discard_a.into(),
        shortcuts_hint: l.shortcuts_hint.into(),
    });
}

fn refresh_all(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    {
        let s = st.borrow();
        let extra_bytes: u64 = s.green_groups.iter().map(GreenGroup::extra_bytes).sum();
        let badge = if s.lang == Lang::PtBr {
            format!(
                "{} verdes ({})  •  {} amarelos",
                s.green_groups.len(),
                i18n::format_bytes(extra_bytes),
                s.yellow_alerts.len()
            )
        } else {
            format!(
                "{} green ({})  •  {} yellow",
                s.green_groups.len(),
                i18n::format_bytes(extra_bytes),
                s.yellow_alerts.len()
            )
        };
        ui.set_summary_badge(SharedString::from(badge));
        ui.set_selected_green_idx(s.selected_green.map_or(-1, |i| i as i32));
        ui.set_selected_yellow_idx(s.selected_yellow.map_or(-1, |i| i as i32));
        ui.set_selected_folder_pair_idx(s.selected_folder_pair.map_or(-1, |i| i as i32));
    }
    refresh_green_list(ui, st);
    refresh_yellow_list(ui, st);
    refresh_folder_pairs(ui, st);
    refresh_batches(ui, st);
    refresh_active_green(ui, st);
    refresh_folder_preview(ui, st);
    refresh_pending_summary(ui, st);
}

fn refresh_green_list(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    let s = st.borrow();
    let l = i18n::labels(s.lang);
    let rows: Vec<GroupRow> = s
        .green_groups
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let reviewed = s.stored_greens.get(i).is_some_and(|sg| sg.reviewed);
            let title = g
                .members
                .first()
                .and_then(|m| m.copies.first())
                .and_then(|c| c.paths.first())
                .and_then(|p| p.file_name())
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            let mut disc = 0i32;
            for m in &g.members {
                for c in &m.copies {
                    if let Some(p) = c.paths.first()
                        && s.decisions.get(&(g.id, path_key(p))) == Some(&Decision::Discard)
                    {
                        disc += 1;
                    }
                }
            }
            let kind_label = match g.kind {
                crate::groups::GreenGroupKind::Exact => l.badge_exact,
                crate::groups::GreenGroupKind::SamePixels => l.badge_same_pixels,
                crate::groups::GreenGroupKind::Reencoded => l.badge_reencoded,
            };
            let subtitle = if s.lang == Lang::PtBr {
                format!("{} cópias físicas", g.physical_copies())
            } else {
                format!("{} physical copies", g.physical_copies())
            };
            GroupRow {
                id: g.id as i32,
                kind_label: kind_label.into(),
                title: title.into(),
                subtitle: subtitle.into(),
                extra_bytes: i18n::format_bytes(g.extra_bytes()).into(),
                reviewed,
                discard_count: disc,
            }
        })
        .collect();
    ui.set_green_groups(ModelRc::new(VecModel::from(rows)));
}

fn refresh_yellow_list(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    let s = st.borrow();
    let l = i18n::labels(s.lang);
    let rows: Vec<AlertRow> = s
        .yellow_alerts
        .iter()
        .map(|a| {
            let na = a
                .rep_a
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            let nb = a
                .rep_b
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            let cls = if a.class == "edited" {
                l.badge_edited
            } else {
                l.badge_similar
            };
            AlertRow {
                id: a.id as i32,
                class_label: cls.into(),
                title: format!("{na}  ↔  {nb}").into(),
                subtitle: a.reasons.join(", ").into(),
                reviewed: a.reviewed,
                unmerged_green: a.from_unmerged_green,
            }
        })
        .collect();
    ui.set_yellow_alerts(ModelRc::new(VecModel::from(rows)));
}

fn refresh_folder_pairs(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    let s = st.borrow();
    let rows: Vec<FolderPairRow> = s
        .folder_pairs
        .iter()
        .map(|fp| FolderPairRow {
            folder_a: fp.folder_a.to_string_lossy().as_ref().into(),
            folder_b: fp.folder_b.to_string_lossy().as_ref().into(),
            shared_groups: fp.shared_green_groups as i32,
            reclaim_keep_a: i18n::format_bytes(fp.reclaimable_bytes_if_keep_a).into(),
            reclaim_keep_b: i18n::format_bytes(fp.reclaimable_bytes_if_keep_b).into(),
        })
        .collect();
    ui.set_folder_pairs(ModelRc::new(VecModel::from(rows)));
}

fn refresh_batches(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    let s = st.borrow();
    let rows: Vec<BatchRow> = s
        .batches
        .iter()
        .map(|b| {
            let (label, can_undo) = match &b.action {
                ActionKind::RecycleBin => ("Lixeira".to_owned(), false),
                ActionKind::MoveTo { dest_root } => (
                    format!("Mover -> {}", dest_root.display()),
                    b.manifest_path.is_some(),
                ),
            };
            BatchRow {
                batch_id: b.batch_id.clone().into(),
                summary: format!(
                    "{} arquivo(s) • {}",
                    b.applied_count,
                    i18n::format_bytes(b.bytes_freed)
                )
                .into(),
                action_label: label.into(),
                undone: b.undone,
                can_undo,
            }
        })
        .collect();
    ui.set_batches(ModelRc::new(VecModel::from(rows)));
}

struct FlatCopySlot {
    path: PathBuf,
    meta: String,
    relation: String,
    is_reference: bool,
    reason: String,
}

fn format_unix_date(secs: u64) -> String {
    // Howard Hinnant's civil-from-days algorithm (UTC YYYY-MM-DD HH:MM, zero dependencies).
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

fn file_mtime_secs(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}

fn flatten_group_copies(
    g: &GreenGroup,
    lang: Lang,
    mtime_cache: &HashMap<String, Option<u64>>,
) -> Vec<FlatCopySlot> {
    struct RawSlot {
        path: PathBuf,
        kind_lbl: String,
        width: u32,
        height: u32,
        size: u64,
        mtime: Option<u64>,
        relation: String,
        is_reference: bool,
        reason: String,
    }
    let mut raw = Vec::new();
    for (mi, m) in g.members.iter().enumerate() {
        let reason = match (m.frame, m.sscd_cosine) {
            (Some(f), Some(c)) => format!(
                "{} • cell_err={:.4}, bias={:.4}, sscd={:.3}",
                m.relation.label(),
                f.cell_err,
                f.cell_bias,
                c
            ),
            (Some(f), None) => format!(
                "{} • cell_err={:.4}, bias={:.4}",
                m.relation.label(),
                f.cell_err,
                f.cell_bias
            ),
            (None, _) => m.relation.label().to_owned(),
        };
        for (ci, c) in m.copies.iter().enumerate() {
            if let Some(p) = c.paths.first() {
                let is_ref = mi == 0 && ci == 0;
                let mtime = mtime_cache.get(&path_key(p)).copied().flatten();
                raw.push(RawSlot {
                    path: p.clone(),
                    kind_lbl: m.kind.label().to_ascii_uppercase(),
                    width: m.width,
                    height: m.height,
                    size: c.size,
                    mtime,
                    relation: if is_ref {
                        "ref".to_owned()
                    } else {
                        m.relation.label().to_owned()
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

    // Show exact byte count whenever two distinct file sizes round to the same label (e.g. "1.5 MiB").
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
            FlatCopySlot {
                path: r.path,
                meta: format!(
                    "{} {}x{} • {size_str}{date_str}",
                    r.kind_lbl, r.width, r.height
                ),
                relation: r.relation,
                is_reference: r.is_reference,
                reason: r.reason,
            }
        })
        .collect()
}

fn refresh_active_green(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    {
        let s = st.borrow();
        let Some(gi) = s.selected_green else {
            ui.set_active_members(ModelRc::new(VecModel::<MemberRow>::default()));
            return;
        };
        let Some(g) = s.green_groups.get(gi) else {
            return;
        };
        let flat = flatten_group_copies(g, s.lang, &s.mtime_cache);
        let rows: Vec<MemberRow> = flat
            .iter()
            .map(|slot| {
                let dec = s
                    .decisions
                    .get(&(g.id, path_key(&slot.path)))
                    .copied()
                    .unwrap_or(Decision::Undecided);
                let filename = slot
                    .path
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                MemberRow {
                    path: slot.path.to_string_lossy().as_ref().into(),
                    filename: filename.into(),
                    meta: slot.meta.clone().into(),
                    relation: slot.relation.clone().into(),
                    decision: dec as i32,
                    is_reference: slot.is_reference,
                }
            })
            .collect();
        ui.set_active_members(ModelRc::new(VecModel::from(rows)));
    }
    refresh_comparer_images(ui, st);
}

fn push_async_event(events: &Arc<Mutex<Vec<AsyncEvent>>>, ui_w: &Weak<MainWindow>, ev: AsyncEvent) {
    events
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(ev);
    let _ = ui_w.upgrade_in_event_loop(|ui| ui.invoke_poll_async_results());
}

fn spawn_preview_worker(
    rx: crossbeam_channel::Receiver<PreviewRequest>,
    current_gen: Arc<AtomicU64>,
    events: Arc<Mutex<Vec<AsyncEvent>>>,
    ui_w: Weak<MainWindow>,
) {
    std::thread::spawn(move || {
        while let Ok(mut req) = rx.recv() {
            // Drain queued requests so rapid ↑/↓ navigation jumps straight to the latest pair.
            while let Ok(newer) = rx.try_recv() {
                req = newer;
            }
            if req.req_id != current_gen.load(Ordering::Relaxed) {
                continue;
            }

            // Resolve any uncached file mtimes off the UI thread.
            let mtimes: Vec<(String, Option<u64>)> = req
                .mtime_paths
                .iter()
                .map(|p| (path_key(p), file_mtime_secs(p)))
                .collect();

            if req.req_id != current_gen.load(Ordering::Relaxed) {
                continue;
            }

            let left_img = if let Some(img) = req.left_cached {
                Some(img)
            } else {
                comparer::load_preview_from_disk(&req.left_path)
            };

            if req.req_id != current_gen.load(Ordering::Relaxed) {
                continue;
            }

            // Update slim progress bar halfway through pair loading when right side still needs disk.
            if req.right_cached.is_none() {
                let ui_mid = ui_w.clone();
                let txt = if req.lang == Lang::PtBr {
                    "Carregando imagens (1/2)..."
                } else {
                    "Loading images (1/2)..."
                };
                let _ = ui_mid.upgrade_in_event_loop(move |ui| {
                    if ui.get_preview_loading() {
                        ui.set_preview_progress(0.55);
                        ui.set_preview_loading_text(SharedString::from(txt));
                    }
                });
            }

            let right_img = if let Some(img) = req.right_cached {
                Some(img)
            } else if path_key(&req.right_path) == path_key(&req.left_path) {
                left_img.clone()
            } else {
                comparer::load_preview_from_disk(&req.right_path)
            };

            if req.req_id != current_gen.load(Ordering::Relaxed) {
                continue;
            }

            let diff = if req.want_diff
                && let (Some(a), Some(b)) = (&left_img, &right_img)
            {
                let dkey = (
                    path_key(&req.left_path),
                    path_key(&req.right_path),
                    req.orient,
                );
                Some((dkey, Arc::new(comparer::diff_heatmap(a, b, req.orient))))
            } else {
                None
            };

            if req.req_id != current_gen.load(Ordering::Relaxed) {
                continue;
            }

            push_async_event(
                &events,
                &ui_w,
                AsyncEvent::PreviewReady {
                    req_id: req.req_id,
                    left: left_img.map(|img| (req.left_path.clone(), img)),
                    right: right_img.map(|img| (req.right_path.clone(), img)),
                    diff,
                    mtimes,
                },
            );

            // Silently prefetch neighboring items while user stays on this selection.
            for p in req.prefetch {
                if req.req_id != current_gen.load(Ordering::Relaxed) || !rx.is_empty() {
                    break;
                }
                if let Some(img) = comparer::load_preview_from_disk(&p) {
                    push_async_event(&events, &ui_w, AsyncEvent::Prefetched { path: p, img });
                }
            }
        }
    });
}

fn start_session_load(ui: &MainWindow, st: &Rc<RefCell<AppState>>, path: PathBuf) {
    let (lang, events) = {
        let mut s = st.borrow_mut();
        if s.loading_session || s.scan_cancel.is_some() {
            return;
        }
        s.loading_session = true;
        (s.lang, Arc::clone(&s.events))
    };
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let init_lbl = if lang == Lang::PtBr {
        format!("Carregando sessão {name}...")
    } else {
        format!("Loading session {name}...")
    };
    ui.set_loading_session(true);
    ui.set_busy_bar_visible(true);
    ui.set_busy_indeterminate(false);
    ui.set_busy_progress(0.10);
    ui.set_busy_label(SharedString::from(&init_lbl));
    ui.set_busy_percent_label(SharedString::from("10%"));
    ui.set_status_text(SharedString::from(init_lbl));

    let ui_w = ui.as_weak();
    std::thread::spawn(move || {
        let step = |frac: f32, pt: &'static str, en: &'static str| {
            let lbl = if lang == Lang::PtBr { pt } else { en };
            let pct = format!("{:.0}%", frac * 100.0);
            let _ = ui_w.upgrade_in_event_loop(move |ui| {
                ui.set_busy_progress(frac);
                ui.set_busy_label(SharedString::from(lbl));
                ui.set_busy_percent_label(SharedString::from(pct));
            });
        };

        let result: Result<Box<LoadedSessionData>, String> = (|| {
            step(
                0.15,
                "Abrindo banco SQLite da sessão...",
                "Opening SQLite session database...",
            );
            let sess = ReviewSession::open(&path).map_err(|e| e.to_string())?;
            let roots = sess.roots().map_err(|e| e.to_string())?;

            step(
                0.38,
                "Carregando grupos verdes...",
                "Loading green groups...",
            );
            let stored_greens = sess.green_groups().map_err(|e| e.to_string())?;
            let green_groups: Vec<GreenGroup> = stored_greens
                .iter()
                .map(StoredGreenGroup::to_green_group)
                .collect();

            step(
                0.62,
                "Carregando alertas amarelos...",
                "Loading yellow alerts...",
            );
            let yellow_alerts = sess.yellow_alerts().map_err(|e| e.to_string())?;

            step(
                0.82,
                "Carregando decisões e histórico de lotes...",
                "Loading decisions and batch history...",
            );
            let decisions = sess.decisions().map_err(|e| e.to_string())?;
            let batches = sess.batches().map_err(|e| e.to_string())?;
            let mut disposed_keys = HashSet::new();
            for b in batches.iter().filter(|b| !b.undone) {
                if let Some(mp) = &b.manifest_path
                    && let Ok(m) = actions::read_manifest(mp)
                {
                    for e in &m.entries {
                        if matches!(
                            e.status,
                            actions::EntryStatus::Moved | actions::EntryStatus::Recycled
                        ) {
                            disposed_keys.insert(path_key(&e.src));
                        }
                    }
                }
            }

            step(
                0.94,
                "Indexando visão Pasta A × Pasta B...",
                "Indexing Folder A × Folder B overview...",
            );
            let folder_pairs = crate::session::folder_pair_summaries(&green_groups);

            Ok(Box::new(LoadedSessionData {
                path: path.clone(),
                roots,
                stored_greens,
                green_groups,
                yellow_alerts,
                decisions,
                disposed_keys,
                folder_pairs,
                batches,
            }))
        })();
        push_async_event(&events, &ui_w, AsyncEvent::SessionLoaded { path, result });
    });
}

fn collect_neighbor_prefetch(s: &AppState, tab: i32) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if tab == 0
        && let Some(gi) = s.selected_green
    {
        for offset in [1isize, -1] {
            let Some(ni) = gi.checked_add_signed(offset) else {
                continue;
            };
            if let Some(g) = s.green_groups.get(ni) {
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
    } else if tab == 1
        && let Some(ai) = s.selected_yellow
    {
        for offset in [1isize, -1] {
            let Some(ni) = ai.checked_add_signed(offset) else {
                continue;
            };
            if let Some(a) = s.yellow_alerts.get(ni) {
                out.push(a.rep_a.clone());
                out.push(a.rep_b.clone());
            }
        }
    }
    out
}

fn refresh_comparer_images(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    let tab = ui.get_active_tab();
    let mut s = st.borrow_mut();
    ui.set_zoom_label(SharedString::from(format!("{:.0}%", s.zoom.zoom * 100.0)));

    let mut uncached_mtimes: Vec<PathBuf> = Vec::new();
    let pair_info: Option<(PathBuf, PathBuf, String, String, String, u8)> = if tab == 0 {
        s.selected_green
            .and_then(|gi| s.green_groups.get(gi))
            .and_then(|g| {
                let flat = flatten_group_copies(g, s.lang, &s.mtime_cache);
                for slot in &flat {
                    if !s.mtime_cache.contains_key(&path_key(&slot.path)) {
                        uncached_mtimes.push(slot.path.clone());
                    }
                }
                let left = flat.first()?;
                let ridx = s.selected_member.min(flat.len().saturating_sub(1));
                let right = flat.get(ridx).or_else(|| flat.get(1)).unwrap_or(left);
                Some((
                    left.path.clone(),
                    right.path.clone(),
                    format!("{} — {}", left.path.display(), left.meta),
                    format!("{} — {}", right.path.display(), right.meta),
                    right.reason.clone(),
                    0u8,
                ))
            })
    } else if tab == 1 {
        s.selected_yellow
            .and_then(|ai| s.yellow_alerts.get(ai))
            .map(|a| {
                (
                    a.rep_a.clone(),
                    a.rep_b.clone(),
                    a.rep_a.to_string_lossy().into_owned(),
                    a.rep_b.to_string_lossy().into_owned(),
                    a.reasons.join(" • "),
                    a.orient,
                )
            })
    } else {
        None
    };

    let Some((pa, pb, cap_a, cap_b, reason, orient)) = pair_info else {
        ui.set_preview_loading(false);
        ui.set_left_image(Image::default());
        ui.set_right_image(Image::default());
        ui.set_diff_image(Image::default());
        ui.set_left_caption(SharedString::new());
        ui.set_right_caption(SharedString::new());
        ui.set_compare_reason(SharedString::new());
        return;
    };

    ui.set_left_caption(SharedString::from(cap_a));
    ui.set_right_caption(SharedString::from(cap_b));
    ui.set_compare_reason(SharedString::from(reason));

    // O(1) memory-only LRU lookup — never blocks the UI thread on disk I/O or decoding.
    let img_a = s.lru.get_cached(&pa);
    let img_b = s.lru.get_cached(&pb);
    let zoom = s.zoom;
    let crop_opt = s.active_crop;
    let mode = s.compare_mode;
    let diff_key = (path_key(&pa), path_key(&pb), orient);
    let cached_diff = s
        .diff_cache
        .as_ref()
        .filter(|(k, _)| *k == diff_key)
        .map(|(_, img)| Arc::clone(img));

    let need_diff = mode == CompareMode::DiffMap && cached_diff.is_none();
    let need_async = img_a.is_none() || img_b.is_none() || need_diff || !uncached_mtimes.is_empty();

    if let Some(a) = &img_a {
        let a_vis = match crop_opt {
            Some(c) if c.a_is_larger => comparer::draw_crop_box(a, &c),
            _ => (**a).clone(),
        };
        ui.set_left_image(rgba_to_slint(&zoom.slice_viewport(&a_vis)));
    } else {
        ui.set_left_image(Image::default());
    }
    if let Some(b) = &img_b {
        let b_rot = verify::orient_rgba(b, orient);
        let b_vis = match crop_opt {
            Some(c) if !c.a_is_larger => comparer::draw_crop_box(&b_rot, &c),
            _ => b_rot,
        };
        ui.set_right_image(rgba_to_slint(&zoom.slice_viewport(&b_vis)));
    } else {
        ui.set_right_image(Image::default());
    }
    if mode == CompareMode::DiffMap
        && let Some(diff) = &cached_diff
    {
        ui.set_diff_image(rgba_to_slint(&zoom.slice_viewport(diff)));
    } else {
        ui.set_diff_image(Image::default());
    }

    if need_async {
        let req_id = s.preview_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let show_bar = img_a.is_none() || img_b.is_none() || need_diff;
        if show_bar {
            let txt = if s.lang == Lang::PtBr {
                if need_diff && img_a.is_some() && img_b.is_some() {
                    "Calculando mapa de diferenças..."
                } else {
                    "Carregando imagens (0/2)..."
                }
            } else if need_diff && img_a.is_some() && img_b.is_some() {
                "Computing difference map..."
            } else {
                "Loading images (0/2)..."
            };
            ui.set_preview_loading(true);
            ui.set_preview_progress(if img_a.is_some() || img_b.is_some() {
                0.55
            } else {
                0.15
            });
            ui.set_preview_loading_text(SharedString::from(txt));
        } else {
            ui.set_preview_loading(false);
        }
        let prefetch = collect_neighbor_prefetch(&s, tab);
        let _ = s.preview_tx.send(PreviewRequest {
            req_id,
            lang: s.lang,
            left_path: pa,
            right_path: pb,
            left_cached: img_a,
            right_cached: img_b,
            want_diff: need_diff,
            orient,
            mtime_paths: uncached_mtimes,
            prefetch,
        });
    } else {
        ui.set_preview_loading(false);
    }
}

fn refresh_folder_preview(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    let mut s = st.borrow_mut();
    let Some(idx) = s.selected_folder_pair else {
        ui.set_folder_preview_text(SharedString::new());
        ui.set_folder_has_downgrade(false);
        return;
    };
    let Some(fp) = s.folder_pairs.get(idx).cloned() else {
        return;
    };
    let (keep, disc) = if s.folder_keep_a {
        (&fp.folder_a, &fp.folder_b)
    } else {
        (&fp.folder_b, &fp.folder_a)
    };
    let prev = crate::session::preview_folder_rule(&s.green_groups, keep, disc);
    let lang = s.lang;
    let l = i18n::labels(lang);

    let text = if lang == Lang::PtBr {
        format!(
            "Manter: {}\nDescartar: {}\n\nGrupos verdes afetados: {}\nArquivos a descartar: {} ({})",
            keep.display(),
            disc.display(),
            prev.items.len(),
            prev.total_discard_files,
            i18n::format_bytes(prev.total_reclaimable_bytes)
        )
    } else {
        format!(
            "Keep: {}\nDiscard: {}\n\nAffected green groups: {}\nFiles to discard: {} ({})",
            keep.display(),
            disc.display(),
            prev.items.len(),
            prev.total_discard_files,
            i18n::format_bytes(prev.total_reclaimable_bytes)
        )
    };
    ui.set_folder_preview_text(SharedString::from(text));

    if prev.downgrades.is_empty() {
        ui.set_folder_has_downgrade(false);
        ui.set_folder_downgrade_warning(SharedString::new());
    } else {
        let mut lines = vec![format!(
            "{} ({} grupo(s)):",
            l.downgrade_warning_title,
            prev.downgrades.len()
        )];
        for dg in prev.downgrades.iter().take(5) {
            let rs: Vec<&str> = dg
                .reasons
                .iter()
                .map(|c| i18n::downgrade_reason(lang, c))
                .collect();
            lines.push(format!(
                "• Grupo #{}: {} ({})",
                dg.group_id,
                dg.kept_path
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                rs.join(", ")
            ));
        }
        ui.set_folder_has_downgrade(true);
        ui.set_folder_downgrade_confirmed(s.folder_downgrade_confirmed);
        ui.set_folder_downgrade_warning(SharedString::from(lines.join("\n")));
    }
    s.folder_preview = Some(prev);
}

fn refresh_pending_summary(ui: &MainWindow, st: &Rc<RefCell<AppState>>) {
    let s = st.borrow();
    let discards = s.discard_keys();
    let mut files = 0u64;
    let mut bytes = 0u64;
    for g in &s.green_groups {
        for m in &g.members {
            for c in &m.copies {
                if c.paths.iter().any(|p| discards.contains(&path_key(p))) {
                    files += 1;
                    bytes = bytes.saturating_add(c.size);
                }
            }
        }
    }
    ui.set_has_pending_discards(files > 0);
    if files > 0 {
        let summary = if s.lang == Lang::PtBr {
            format!(
                "Selecionado para descarte: {files} arquivo(s) ({})",
                i18n::format_bytes(bytes)
            )
        } else {
            format!(
                "Selected for disposal: {files} file(s) ({})",
                i18n::format_bytes(bytes)
            )
        };
        ui.set_pending_action_summary(SharedString::from(summary));
    } else {
        ui.set_pending_action_summary(SharedString::new());
    }
}

fn rgba_to_slint(img: &RgbaImage) -> Image {
    if img.width == 0 || img.height == 0 {
        return Image::default();
    }
    let expected = (img.width as usize)
        .saturating_mul(img.height as usize)
        .saturating_mul(4);
    if img.rgba.len() < expected {
        return Image::default();
    }
    let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(img.width, img.height);
    buf.make_mut_bytes().copy_from_slice(&img.rgba[..expected]);
    Image::from_rgba8(buf)
}

fn format_progress_bar(p: &Progress, lang: Lang) -> (String, f32, bool, String) {
    let r = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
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
