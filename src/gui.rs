//! Thin Slint 1.19 GUI adapter over [`crate::workspace::ReviewWorkspace`].
//!
//! All review state, safety invariants (`disposed_keys`, last-survivor guard, Folder A x B
//! downgrade gate), background preview decoding, and scan-job validation live in UI-agnostic Rust
//! modules (`workspace`, `engine`, `session`, `actions`, `comparer`, `i18n`). This module only
//! binds `ui/app.slint` models and callbacks so a future GPUI migration replaces only this file
//! and `ui/app.slint`.
//!
//! Every `RefCell` access goes through [`with_state`] or [`with_state_mut`] (enforced by
//! `clippy.toml`) so borrows always drop before any `ui.set_*`, `ui.invoke_*`, or `refresh_*`
//! call.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use crossbeam_channel::Sender;
use slint::{
    ComponentHandle, Image, ModelRc, Rgba8Pixel, SharedPixelBuffer, SharedString, VecModel, Weak,
};

use crate::actions::{ActionKind, RealActionBackend};
use crate::comparer::{self, CompareMode};
use crate::decode::RgbaImage;
use crate::engine::{self, Progress};
use crate::groups::GreenGroup;
use crate::i18n::{self, Lang};
use crate::paths::path_key;
use crate::session::Decision;
use crate::verify;
use crate::workspace::{self, PreviewRequest, ReviewWorkspace, WorkspaceConfig, WorkspaceEvent};

slint::include_modules!();

/// Launch options for [`run_ui`].
#[derive(Debug, Clone)]
pub struct UiOptions {
    pub initial_session: Option<PathBuf>,
    pub cache_path: PathBuf,
    pub model_path: Option<PathBuf>,
    pub lang: Lang,
}

/// Slint-side wrapper holding the UI-agnostic [`ReviewWorkspace`] plus event-loop bridge handles.
struct SlintAdapter {
    ws: ReviewWorkspace,
    preview_tx: Sender<PreviewRequest>,
    preview_gen: Arc<AtomicU64>,
    events: Arc<Mutex<Vec<WorkspaceEvent>>>,
}

impl SlintAdapter {
    fn new(
        opts: &UiOptions,
        preview_tx: Sender<PreviewRequest>,
        preview_gen: Arc<AtomicU64>,
        events: Arc<Mutex<Vec<WorkspaceEvent>>>,
    ) -> Self {
        Self {
            ws: ReviewWorkspace::new(&WorkspaceConfig {
                cache_path: opts.cache_path.clone(),
                model_path: opts.model_path.clone(),
                session_path: opts.initial_session.clone(),
                lang: opts.lang,
            }),
            preview_tx,
            preview_gen,
            events,
        }
    }
}

/// Centralized scoped read borrow: drops the `Ref` guard before returning so callers never hold
/// a borrow across `match`, `if let`, or re-entrant Slint UI updates.
fn with_state<R>(st: &Rc<RefCell<SlintAdapter>>, f: impl FnOnce(&SlintAdapter) -> R) -> R {
    #[expect(
        clippy::disallowed_methods,
        reason = "centralized scoped RefCell read helper; borrows always drop before returning"
    )]
    let guard = st.borrow();
    f(&guard)
}

/// Centralized scoped mutable borrow: drops the `RefMut` guard before returning so callers never
/// hold a mutable borrow across `match`, `if let`, or re-entrant Slint UI updates.
fn with_state_mut<R>(st: &Rc<RefCell<SlintAdapter>>, f: impl FnOnce(&mut SlintAdapter) -> R) -> R {
    #[expect(
        clippy::disallowed_methods,
        reason = "centralized scoped RefCell write helper; borrows always drop before returning"
    )]
    let mut guard = st.borrow_mut();
    f(&mut guard)
}

/// Repository and Releases URLs opened from the Settings / About page.
const GITHUB_REPO_URL: &str = "https://github.com/Guilherme-Weber/mediadiff";
const GITHUB_RELEASES_URL: &str = "https://github.com/Guilherme-Weber/mediadiff/releases";

/// Opens an allowlisted HTTPS URL in the user's default browser via Windows `explorer.exe`
/// resolved by its absolute `%SystemRoot%` path.
fn open_external_url(url: &str) -> Result<(), String> {
    if !url.starts_with("https://github.com/Guilherme-Weber/mediadiff") {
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

/// Wires all Slint window strings and callbacks onto `ui` (shared by [`run_ui`] and headless UI
/// tests).
fn bind_window(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>, lang: Lang) {
    apply_strings(ui, lang);
    ui.set_status_text(SharedString::from(i18n::labels(lang).status_ready));
    refresh_settings(ui, state);
    wire_async_drain(ui, state);
    wire_navigation_callbacks(ui, state);
    wire_scan_and_session_callbacks(ui, state);
    wire_decision_and_action_callbacks(ui, state);
    wire_comparer_callbacks(ui, state);
    wire_folder_and_history_callbacks(ui, state);
    wire_settings_callbacks(ui, state);
}

/// Launches the Slint desktop review window (blocks until the user closes it).
///
/// # Errors
/// Returns an error if the Slint window fails to initialize or run.
pub fn run_ui(opts: &UiOptions) -> Result<(), Box<dyn std::error::Error>> {
    let ui = MainWindow::new()?;
    let (preview_tx, preview_rx) = crossbeam_channel::unbounded::<PreviewRequest>();
    let preview_gen = Arc::new(AtomicU64::new(0));
    let events: Arc<Mutex<Vec<WorkspaceEvent>>> = Arc::new(Mutex::new(Vec::new()));

    // Spawn framework-agnostic background preview worker wired into the Slint event loop.
    {
        let ui_mid = ui.as_weak();
        let ui_ev = ui.as_weak();
        let ev_tx = Arc::clone(&events);
        workspace::spawn_preview_worker(
            preview_rx,
            Arc::clone(&preview_gen),
            move |frac, txt| {
                let _ = ui_mid.upgrade_in_event_loop(move |ui| {
                    if ui.get_preview_loading() {
                        ui.set_preview_progress(frac);
                        ui.set_preview_loading_text(SharedString::from(txt));
                    }
                });
            },
            move |ev| {
                push_event(&ev_tx, &ui_ev, ev);
            },
        );
    }

    let state = Rc::new(RefCell::new(SlintAdapter::new(
        opts,
        preview_tx,
        preview_gen,
        events,
    )));

    bind_window(&ui, &state, opts.lang);
    if let Some(sess_path) = &opts.initial_session {
        start_session_load(&ui, &state, sess_path.clone());
    }

    ui.run()?;
    Ok(())
}

fn push_event(
    events: &Arc<Mutex<Vec<WorkspaceEvent>>>,
    ui_w: &Weak<MainWindow>,
    ev: WorkspaceEvent,
) {
    events
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(ev);
    let _ = ui_w.upgrade_in_event_loop(|ui| ui.invoke_poll_async_results());
}

fn wire_async_drain(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    let ui_w = ui.as_weak();
    let st = Rc::clone(state);
    ui.on_poll_async_results(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let drained: Vec<WorkspaceEvent> = {
            let ev_arc = with_state(&st, |a| Arc::clone(&a.events));
            let mut guard = ev_arc.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        for ev in drained {
            match ev {
                WorkspaceEvent::PreviewReady {
                    req_id,
                    left,
                    right,
                    diff,
                    mtimes,
                } => {
                    let (is_current, had_mtimes) = with_state_mut(&st, |a| {
                        let had_m = !mtimes.is_empty();
                        for (k, v) in mtimes {
                            a.ws.mtime_cache.insert(k, v);
                        }
                        if let Some((p, img)) = left {
                            a.ws.lru.insert(&p, img);
                        }
                        if let Some((p, img)) = right {
                            a.ws.lru.insert(&p, img);
                        }
                        if let Some(d) = diff {
                            a.ws.diff_cache = Some(d);
                        }
                        (req_id == a.preview_gen.load(Ordering::Relaxed), had_m)
                    });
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
                WorkspaceEvent::Prefetched { path, img } => {
                    with_state_mut(&st, |a| a.ws.lru.insert(&path, img));
                }
                WorkspaceEvent::SessionLoaded { path, result } => {
                    let (lang, warnings) = with_state_mut(&st, |a| {
                        a.ws.loading_session = false;
                        let w = std::mem::take(&mut a.ws.pending_scan_warnings);
                        (a.ws.lang, w)
                    });
                    ui.set_loading_session(false);
                    ui.set_busy_bar_visible(false);
                    match result {
                        Ok(data) => {
                            let apply_res =
                                with_state_mut(&st, |a| a.ws.apply_loaded_session(*data));
                            match apply_res {
                                Ok(()) => {
                                    refresh_all(&ui, &st);
                                    let mut msg = if lang == Lang::PtBr {
                                        format!("Sessão aberta: {}", path.display())
                                    } else {
                                        format!("Session loaded: {}", path.display())
                                    };
                                    if !warnings.is_empty() {
                                        msg.push_str("  [");
                                        msg.push_str(&warnings.join(" | "));
                                        msg.push(']');
                                    }
                                    ui.set_status_text(SharedString::from(msg));
                                }
                                Err(e) => {
                                    ui.set_status_text(SharedString::from(format!("Error: {e}")));
                                }
                            }
                        }
                        Err(e) => ui.set_status_text(SharedString::from(format!("Error: {e}"))),
                    }
                }
                WorkspaceEvent::ScanFinished(result) => {
                    ui.set_scanning(false);
                    with_state_mut(&st, |a| a.ws.scan_cancel = None);
                    match result {
                        Ok((sp, warnings)) => {
                            with_state_mut(&st, |a| a.ws.pending_scan_warnings = warnings);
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

fn wire_navigation_callbacks(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_select_tab(move |tab| {
            with_state_mut(&st, |a| {
                a.ws.active_crop = None;
                a.ws.zoom.reset();
            });
            if let Some(ui) = ui_w.upgrade() {
                ui.set_active_tab(tab);
                match tab {
                    0 => refresh_active_green(&ui, &st),
                    1 => refresh_comparer_images(&ui, &st),
                    2 => refresh_folder_preview(&ui, &st),
                    3 => refresh_batches(&ui, &st),
                    4 => refresh_settings(&ui, &st),
                    _ => {}
                }
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_toggle_language(move || {
            let lang = with_state_mut(&st, |a| {
                a.ws.lang = a.ws.lang.toggle();
                a.ws.lang
            });
            if let Some(ui) = ui_w.upgrade() {
                apply_strings(&ui, lang);
                refresh_all(&ui, &st);
                refresh_settings(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_set_language(move |code| {
            let Some(next) = Lang::parse(code.as_str()) else {
                return;
            };
            with_state_mut(&st, |a| a.ws.lang = next);
            if let Some(ui) = ui_w.upgrade() {
                apply_strings(&ui, next);
                refresh_all(&ui, &st);
                refresh_settings(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_select_green_group(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            let ok = with_state_mut(&st, |a| a.ws.select_green(i));
            if !ok {
                return;
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_green_idx(idx);
                ui.set_selected_member_idx(1);
                refresh_active_green(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_select_member_compare(move |midx| {
            let Ok(i) = usize::try_from(midx) else { return };
            with_state_mut(&st, |a| a.ws.selected_member = i);
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_member_idx(midx);
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_select_yellow_alert(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            let ok = with_state_mut(&st, |a| a.ws.select_yellow(i));
            if !ok {
                return;
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_yellow_idx(idx);
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_step_selection(move |delta| {
            let Some(ui) = ui_w.upgrade() else { return };
            let tab = ui.get_active_tab();
            if tab == 0 {
                let next = with_state_mut(&st, |a| a.ws.step_green(delta as isize));
                if let Some(next) = next {
                    ui.set_selected_green_idx(next as i32);
                    ui.set_selected_member_idx(1);
                    ui.invoke_ensure_green_visible(next as i32);
                    refresh_active_green(&ui, &st);
                }
            } else if tab == 1 {
                let next = with_state_mut(&st, |a| a.ws.step_yellow(delta as isize));
                if let Some(next) = next {
                    ui.set_selected_yellow_idx(next as i32);
                    ui.invoke_ensure_yellow_visible(next as i32);
                    refresh_comparer_images(&ui, &st);
                }
            }
        });
    }
}

fn wire_scan_and_session_callbacks(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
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
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_pick_scan_folder(move || {
            let Some(folder) = rfd::FileDialog::new().pick_folder() else {
                return;
            };
            let prep: Result<_, String> = with_state_mut(&st, |a| {
                if a.ws.scan_cancel.is_some() || a.ws.loading_session {
                    return Ok(None);
                }
                let cfg = a.ws.build_scan_job_config(folder.clone());
                engine::validate_scan_job(&cfg).map_err(|e| format!("Refused: {e}"))?;
                let cancel = Arc::new(AtomicBool::new(false));
                a.ws.scan_cancel = Some(Arc::clone(&cancel));
                Ok(Some((cfg, cancel, a.ws.lang, Arc::clone(&a.events))))
            });
            let (cfg, cancel, lang, events) = match prep {
                Ok(Some(v)) => v,
                Ok(None) => return,
                Err(msg) => {
                    if let Some(ui) = ui_w.upgrade() {
                        ui.set_status_text(SharedString::from(msg));
                    }
                    return;
                }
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
                ui.set_busy_percent_label(SharedString::from("..."));
                ui.set_status_text(SharedString::from(lbl));
            }
            let progress = Arc::new(Progress::default());
            let ui_prog = ui_w.clone();
            let prog_poll = Arc::clone(&progress);
            let done_flag = Arc::new(AtomicBool::new(false));
            let done_poll = Arc::clone(&done_flag);

            std::thread::spawn(move || {
                while !done_poll.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(200));
                    let (msg, frac, indet, pct) = workspace::format_progress_bar(&prog_poll, lang);
                    let _ = ui_prog.upgrade_in_event_loop(move |ui| {
                        ui.set_busy_progress(frac);
                        ui.set_busy_indeterminate(indet);
                        ui.set_busy_percent_label(SharedString::from(pct));
                        ui.set_status_text(SharedString::from(msg));
                    });
                }
            });

            let ui_done = ui_w.clone();
            std::thread::spawn(move || {
                let result: Result<(PathBuf, Vec<String>), String> =
                    match engine::run_scan_job(&cfg, &cancel, &progress) {
                        Ok(outcome) if outcome.report.cancelled => Err(if lang == Lang::PtBr {
                            "Varredura cancelada (progresso salvo no cache).".into()
                        } else {
                            "Scan cancelled (progress saved in cache).".into()
                        }),
                        Ok(outcome) => outcome
                            .validated
                            .session_path
                            .ok_or_else(|| "missing session path".to_owned())
                            .map(|sp| (sp, outcome.warnings)),
                        Err(e) => Err(e.to_string()),
                    };
                done_flag.store(true, Ordering::Relaxed);
                push_event(&events, &ui_done, WorkspaceEvent::ScanFinished(result));
            });
        });
    }
    {
        let st = Rc::clone(state);
        ui.on_cancel_scan(move || {
            let flag = with_state(&st, |a| a.ws.scan_cancel.clone());
            if let Some(flag) = flag {
                flag.store(true, Ordering::Relaxed);
            }
        });
    }
}

fn wire_decision_and_action_callbacks(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_set_member_decision(move |midx, dec_i| {
            let Ok(mi) = usize::try_from(midx) else {
                return;
            };
            let Some(dec) = Decision::from_i64(i64::from(dec_i)) else {
                return;
            };
            let res = with_state_mut(&st, |a| a.ws.set_member_decision(mi, dec));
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
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_toggle_group_reviewed(move || {
            let changed = with_state_mut(&st, |a| a.ws.toggle_active_green_reviewed());
            if changed && let Some(ui) = ui_w.upgrade() {
                refresh_green_list(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_toggle_alert_reviewed(move || {
            let changed = with_state_mut(&st, |a| a.ws.toggle_active_yellow_reviewed());
            if changed && let Some(ui) = ui_w.upgrade() {
                refresh_yellow_list(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_auto_select_best(move || {
            let (count, lang) = with_state_mut(&st, |a| (a.ws.auto_select_best(), a.ws.lang));
            if let Some(ui) = ui_w.upgrade() {
                refresh_green_list(&ui, &st);
                refresh_active_green(&ui, &st);
                refresh_pending_summary(&ui, &st);
                let msg = if lang == Lang::PtBr {
                    format!(
                        "Seleção automática aplicada: {count} cópia(s) marcada(s) para descarte (melhor qualidade mantida)."
                    )
                } else {
                    format!(
                        "Auto-selection applied: {count} copy/copies marked for disposal (best quality kept)."
                    )
                };
                ui.set_status_text(SharedString::from(msg));
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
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
        let st = Rc::clone(state);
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
}

fn wire_comparer_callbacks(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_check_crop_active_alert(move || {
            let (lang, res) = with_state_mut(&st, |a| (a.ws.lang, a.ws.check_crop_active_alert()));
            let status = match res {
                Ok(Some(c)) => {
                    if lang == Lang::PtBr {
                        format!(
                            "Recorte FFT/NCC: ncc={:.3}, cobertura={:.0}%, erro={:.4}",
                            c.ncc,
                            c.cover * 100.0,
                            c.cell_err
                        )
                    } else {
                        format!(
                            "FFT/NCC crop: ncc={:.3}, cover={:.0}%, err={:.4}",
                            c.ncc,
                            c.cover * 100.0,
                            c.cell_err
                        )
                    }
                }
                Ok(None) => {
                    if lang == Lang::PtBr {
                        "Imagem pequena demais para registro de recorte.".to_owned()
                    } else {
                        "Image too small for crop registration.".to_owned()
                    }
                }
                Err(e) => e,
            };
            if let Some(ui) = ui_w.upgrade() {
                ui.set_status_text(SharedString::from(status));
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_set_compare_mode(move |mode| {
            with_state_mut(&st, |a| {
                a.ws.compare_mode = match mode {
                    1 => CompareMode::BlinkA,
                    2 => CompareMode::BlinkB,
                    3 => CompareMode::DiffMap,
                    _ => CompareMode::SideBySide,
                };
            });
            if let Some(ui) = ui_w.upgrade() {
                ui.set_compare_mode(mode);
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_toggle_blink(move || {
            let next = with_state_mut(&st, |a| {
                a.ws.compare_mode = match a.ws.compare_mode {
                    CompareMode::BlinkA => CompareMode::BlinkB,
                    _ => CompareMode::BlinkA,
                };
                if a.ws.compare_mode == CompareMode::BlinkA {
                    1
                } else {
                    2
                }
            });
            if let Some(ui) = ui_w.upgrade() {
                ui.set_compare_mode(next);
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_zoom_in(move || {
            with_state_mut(&st, |a| a.ws.zoom.zoom_in());
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_zoom_out(move || {
            with_state_mut(&st, |a| a.ws.zoom.zoom_out());
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_zoom_reset(move || {
            with_state_mut(&st, |a| a.ws.zoom.reset());
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_pan_view(move |dx, dy| {
            let zoomed = with_state_mut(&st, |a| {
                if a.ws.zoom.zoom > 1.01 {
                    a.ws.zoom.pan(dx, dy);
                    true
                } else {
                    false
                }
            });
            if zoomed && let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
}

fn wire_folder_and_history_callbacks(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_select_folder_pair(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            let ok = with_state_mut(&st, |a| a.ws.select_folder_pair(i));
            if !ok {
                return;
            }
            if let Some(ui) = ui_w.upgrade() {
                ui.set_selected_folder_pair_idx(idx);
                refresh_folder_preview(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_preview_folder_direction(move |keep_a| {
            with_state_mut(&st, |a| a.ws.set_folder_keep_a(keep_a));
            if let Some(ui) = ui_w.upgrade() {
                ui.set_folder_keep_a(keep_a);
                refresh_folder_preview(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_confirm_folder_downgrade(move || {
            with_state_mut(&st, |a| a.ws.confirm_folder_downgrade());
            if let Some(ui) = ui_w.upgrade() {
                ui.set_folder_downgrade_confirmed(true);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_apply_folder_rule(move || {
            let (res, lang) = with_state_mut(&st, |a| (a.ws.apply_folder_rule(), a.ws.lang));
            if let Some(ui) = ui_w.upgrade() {
                match res {
                    Ok(applied) => {
                        refresh_green_list(&ui, &st);
                        refresh_active_green(&ui, &st);
                        refresh_pending_summary(&ui, &st);
                        let msg = if lang == Lang::PtBr {
                            format!(
                                "Regra por pasta aplicada: {applied} arquivo(s) marcado(s) para descarte na aba Verde."
                            )
                        } else {
                            format!(
                                "Folder rule applied: {applied} file(s) marked for disposal in the Green tab."
                            )
                        };
                        ui.set_status_text(SharedString::from(msg));
                    }
                    Err(e) => ui.set_status_text(SharedString::from(e)),
                }
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_undo_batch(move |batch_id| {
            let bid = batch_id.to_string();
            let (res, lang) =
                with_state_mut(&st, |a| (a.ws.undo_batch(&RealActionBackend, &bid), a.ws.lang));
            let msg = match res {
                Ok(undo) => {
                    if lang == Lang::PtBr {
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
                Err(e) => format!("Undo error: {e}"),
            };
            if let Some(ui) = ui_w.upgrade() {
                refresh_all(&ui, &st);
                ui.set_status_text(SharedString::from(msg));
            }
        });
    }
}

fn execute_gui_action(st: &Rc<RefCell<SlintAdapter>>, action: ActionKind) -> String {
    let (lang, res) = with_state_mut(st, |a| {
        (
            a.ws.lang,
            a.ws.execute_action(&RealActionBackend, action, true),
        )
    });
    match res {
        Ok(outcome) => {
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
        Err(msg) => msg,
    }
}

fn start_session_load(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>, path: PathBuf) {
    let Some((lang, events)) = with_state_mut(st, |a| {
        if a.ws.loading_session || a.ws.scan_cancel.is_some() {
            return None;
        }
        a.ws.loading_session = true;
        Some((a.ws.lang, Arc::clone(&a.events)))
    }) else {
        return;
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
    ui.set_busy_percent_label(SharedString::from("10%"));
    ui.set_status_text(SharedString::from(init_lbl));

    let ui_w = ui.as_weak();
    std::thread::spawn(move || {
        let ui_step = ui_w.clone();
        let result = workspace::load_session_snapshot(&path, |frac, pt, en| {
            let lbl = if lang == Lang::PtBr { pt } else { en };
            let pct = format!("{:.0}%", frac * 100.0);
            let _ = ui_step.upgrade_in_event_loop(move |ui| {
                ui.set_busy_progress(frac);
                ui.set_busy_percent_label(SharedString::from(pct));
                ui.set_status_text(SharedString::from(lbl));
            });
        })
        .map(Box::new);
        push_event(
            &events,
            &ui_w,
            WorkspaceEvent::SessionLoaded { path, result },
        );
    });
}

fn wire_settings_callbacks(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_clear_cache(move || {
            let (lang, res) = with_state_mut(&st, |a| (a.ws.lang, a.ws.clear_cache()));
            let msg = match res {
                Ok((files, features)) => {
                    if lang == Lang::PtBr {
                        format!(
                            "Cache limpo: {files} arquivo(s) e {features} registro(s) de features removidos."
                        )
                    } else {
                        format!(
                            "Cache cleared: removed {files} file row(s) and {features} feature row(s)."
                        )
                    }
                }
                Err(e) => e,
            };
            if let Some(ui) = ui_w.upgrade() {
                refresh_settings(&ui, &st);
                ui.set_status_text(SharedString::from(msg));
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_check_updates(move || {
            let lang = with_state(&st, |a| a.ws.lang);
            let msg = if lang == Lang::PtBr {
                format!(
                    "Versão atual: v{}. A verificação e atualização automática entra na próxima release; use Abrir Releases para conferir novas versões.",
                    env!("CARGO_PKG_VERSION")
                )
            } else {
                format!(
                    "Current version: v{}. Automatic update checking is planned for the next release; use Open Releases to check GitHub.",
                    env!("CARGO_PKG_VERSION")
                )
            };
            if let Some(ui) = ui_w.upgrade() {
                ui.set_update_status_text(SharedString::from(&msg));
                ui.set_status_text(SharedString::from(msg));
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        ui.on_open_github(move || {
            if let Err(e) = open_external_url(GITHUB_REPO_URL)
                && let Some(ui) = ui_w.upgrade()
            {
                ui.set_status_text(SharedString::from(format!("Error: {e}")));
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        ui.on_open_releases(move || {
            if let Err(e) = open_external_url(GITHUB_RELEASES_URL)
                && let Some(ui) = ui_w.upgrade()
            {
                ui.set_status_text(SharedString::from(format!("Error: {e}")));
            }
        });
    }
}

fn refresh_settings(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let (cache_path, cache_stats, model_text, session_text, version_text) = with_state(st, |a| {
        let ws = &a.ws;
        let stats = ws.inspect_cache_stats();
        let cache_stats = if !stats.exists {
            if ws.lang == Lang::PtBr {
                "Cache ainda não criado.".to_owned()
            } else {
                "Cache file not created yet.".to_owned()
            }
        } else if ws.lang == Lang::PtBr {
            format!(
                "{} • {} arquivo(s) • {} feature(s)/embedding(s)",
                i18n::format_bytes(stats.size_bytes),
                stats.file_rows,
                stats.feature_rows
            )
        } else {
            format!(
                "{} • {} file row(s) • {} feature/embedding row(s)",
                i18n::format_bytes(stats.size_bytes),
                stats.file_rows,
                stats.feature_rows
            )
        };
        let model_lbl = if ws.lang == Lang::PtBr {
            format!("Modelo SSCD: {}", ws.model_status_text())
        } else {
            format!("SSCD model: {}", ws.model_status_text())
        };
        let sess_lbl = match &ws.session_path {
            Some(p) if ws.lang == Lang::PtBr => format!("Sessão ativa: {}", p.display()),
            Some(p) => format!("Active session: {}", p.display()),
            None => String::new(),
        };
        (
            stats.path.display().to_string(),
            cache_stats,
            model_lbl,
            sess_lbl,
            format!("v{}", env!("CARGO_PKG_VERSION")),
        )
    });
    ui.set_cache_path_text(SharedString::from(cache_path));
    ui.set_cache_stats_text(SharedString::from(cache_stats));
    ui.set_model_status_text(SharedString::from(model_text));
    ui.set_session_path_text(SharedString::from(session_text));
    ui.set_app_version_text(SharedString::from(version_text));
}

fn apply_strings(ui: &MainWindow, lang: Lang) {
    let l = i18n::labels(lang);
    ui.set_is_pt_br(lang == Lang::PtBr);
    ui.set_strings(UiStrings {
        app_title: l.app_title.into(),
        tab_green: l.tab_green.into(),
        tab_yellow: l.tab_yellow.into(),
        tab_folders: l.tab_folders.into(),
        tab_history: l.tab_history.into(),
        tab_settings: l.tab_settings.into(),
        btn_scan_folder: l.btn_scan_folder.into(),
        btn_open_session: l.btn_open_session.into(),
        btn_cancel: l.btn_cancel.into(),
        btn_auto_best: l.btn_auto_best.into(),
        btn_recycle_bin: l.btn_recycle_bin.into(),
        btn_move_folder: l.btn_move_folder.into(),
        btn_undo_batch: l.btn_undo_batch.into(),
        btn_clear_cache: l.btn_clear_cache.into(),
        btn_check_updates: l.btn_check_updates.into(),
        btn_open_github: l.btn_open_github.into(),
        btn_open_releases: l.btn_open_releases.into(),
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
        status_no_batches: l.status_no_batches.into(),
        safety_note: l.safety_note.into(),
        yellow_isolation_note: l.yellow_isolation_note.into(),
        keep_a_discard_b: l.keep_a_discard_b.into(),
        keep_b_discard_a: l.keep_b_discard_a.into(),
        shortcuts_hint: l.shortcuts_hint.into(),
        settings_language_title: l.settings_language_title.into(),
        settings_cache_title: l.settings_cache_title.into(),
        settings_updates_title: l.settings_updates_title.into(),
        settings_updates_note: l.settings_updates_note.into(),
        settings_about_title: l.settings_about_title.into(),
        settings_about_desc: l.settings_about_desc.into(),
        settings_shortcuts_title: l.settings_shortcuts_title.into(),
        top_empty_hint: l.top_empty_hint.into(),
    });
}

fn refresh_all(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let (badge, sel_green, sel_yellow, sel_folder) = with_state(st, |a| {
        let ws = &a.ws;
        let extra_bytes: u64 = ws.green_groups.iter().map(GreenGroup::extra_bytes).sum();
        let badge = if ws.lang == Lang::PtBr {
            format!(
                "{} verdes ({})  •  {} amarelos",
                ws.green_groups.len(),
                i18n::format_bytes(extra_bytes),
                ws.yellow_alerts.len()
            )
        } else {
            format!(
                "{} green ({})  •  {} yellow",
                ws.green_groups.len(),
                i18n::format_bytes(extra_bytes),
                ws.yellow_alerts.len()
            )
        };
        (
            badge,
            ws.selected_green.map_or(-1, |i| i as i32),
            ws.selected_yellow.map_or(-1, |i| i as i32),
            ws.selected_folder_pair.map_or(-1, |i| i as i32),
        )
    });
    ui.set_summary_badge(SharedString::from(badge));
    ui.set_selected_green_idx(sel_green);
    ui.set_selected_yellow_idx(sel_yellow);
    ui.set_selected_folder_pair_idx(sel_folder);

    refresh_green_list(ui, st);
    refresh_yellow_list(ui, st);
    refresh_folder_pairs(ui, st);
    refresh_batches(ui, st);
    refresh_active_green(ui, st);
    refresh_folder_preview(ui, st);
    refresh_pending_summary(ui, st);
    refresh_settings(ui, st);
}

fn refresh_green_list(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let rows: Vec<GroupRow> = with_state(st, |a| {
        let ws = &a.ws;
        let l = i18n::labels(ws.lang);
        ws.green_groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let reviewed = ws.stored_greens.get(i).is_some_and(|sg| sg.reviewed);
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
                            && ws.decisions.get(&(g.id, path_key(p))) == Some(&Decision::Discard)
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
                let subtitle = if ws.lang == Lang::PtBr {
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
            .collect()
    });
    ui.set_green_groups(ModelRc::new(VecModel::from(rows)));
}

fn refresh_yellow_list(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let rows: Vec<AlertRow> = with_state(st, |a| {
        let ws = &a.ws;
        let l = i18n::labels(ws.lang);
        ws.yellow_alerts
            .iter()
            .map(|al| {
                let na = al
                    .rep_a
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                let nb = al
                    .rep_b
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                let cls = if al.class == "edited" {
                    l.badge_edited
                } else {
                    l.badge_similar
                };
                AlertRow {
                    id: al.id as i32,
                    class_label: cls.into(),
                    title: format!("{na}  ↔  {nb}").into(),
                    subtitle: al.reasons.join(", ").into(),
                    reviewed: al.reviewed,
                    unmerged_green: al.from_unmerged_green,
                }
            })
            .collect()
    });
    ui.set_yellow_alerts(ModelRc::new(VecModel::from(rows)));
}

fn refresh_folder_pairs(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let rows: Vec<FolderPairRow> = with_state(st, |a| {
        a.ws.folder_pairs
            .iter()
            .map(|fp| FolderPairRow {
                folder_a: fp.folder_a.to_string_lossy().as_ref().into(),
                folder_b: fp.folder_b.to_string_lossy().as_ref().into(),
                shared_groups: fp.shared_green_groups as i32,
                reclaim_keep_a: i18n::format_bytes(fp.reclaimable_bytes_if_keep_a).into(),
                reclaim_keep_b: i18n::format_bytes(fp.reclaimable_bytes_if_keep_b).into(),
            })
            .collect()
    });
    ui.set_folder_pairs(ModelRc::new(VecModel::from(rows)));
}

fn refresh_batches(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let rows: Vec<BatchRow> = with_state(st, |a| {
        let ws = &a.ws;
        ws.batches
            .iter()
            .map(|b| {
                let (label, can_undo) = match &b.action {
                    ActionKind::RecycleBin => (
                        if ws.lang == Lang::PtBr {
                            "Lixeira".to_owned()
                        } else {
                            "Recycle Bin".to_owned()
                        },
                        false,
                    ),
                    ActionKind::MoveTo { dest_root } => (
                        format!("Move -> {}", dest_root.display()),
                        b.manifest_path.is_some(),
                    ),
                };
                let summary = if ws.lang == Lang::PtBr {
                    format!(
                        "{} arquivo(s) • {}",
                        b.applied_count,
                        i18n::format_bytes(b.bytes_freed)
                    )
                } else {
                    format!(
                        "{} file(s) • {}",
                        b.applied_count,
                        i18n::format_bytes(b.bytes_freed)
                    )
                };
                BatchRow {
                    batch_id: b.batch_id.clone().into(),
                    summary: summary.into(),
                    action_label: label.into(),
                    undone: b.undone,
                    can_undo,
                }
            })
            .collect()
    });
    ui.set_batches(ModelRc::new(VecModel::from(rows)));
}

fn refresh_active_green(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let rows: Option<Vec<MemberRow>> = with_state(st, |a| {
        let ws = &a.ws;
        let gi = ws.selected_green?;
        let g = ws.green_groups.get(gi)?;
        let flat = ws.flatten_active_group_copies();
        Some(
            flat.iter()
                .map(|slot| {
                    let dec = ws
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
                .collect(),
        )
    });
    match rows {
        Some(rows) => {
            ui.set_active_members(ModelRc::new(VecModel::from(rows)));
            refresh_comparer_images(ui, st);
        }
        None => {
            ui.set_active_members(ModelRc::new(VecModel::<MemberRow>::default()));
        }
    }
}

struct ComparerFrame {
    zoom_label: String,
    left_caption: String,
    right_caption: String,
    compare_reason: String,
    left_img: Option<RgbaImage>,
    right_img: Option<RgbaImage>,
    diff_img: Option<RgbaImage>,
    preview_loading: bool,
    preview_progress: f32,
    preview_loading_text: &'static str,
}

fn refresh_comparer_images(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let tab = ui.get_active_tab();
    let frame: ComparerFrame = with_state_mut(st, |a| {
        let zoom = a.ws.zoom;
        let zoom_label = format!("{:.0}%", zoom.zoom * 100.0);
        let pair = if tab == 0 || tab == 1 {
            a.ws.active_pair_info(tab == 0)
        } else {
            None
        };
        let Some((info, uncached_mtimes)) = pair else {
            return ComparerFrame {
                zoom_label,
                left_caption: String::new(),
                right_caption: String::new(),
                compare_reason: String::new(),
                left_img: None,
                right_img: None,
                diff_img: None,
                preview_loading: false,
                preview_progress: 0.0,
                preview_loading_text: "",
            };
        };

        let img_a = a.ws.lru.get_cached(&info.left_path);
        let img_b = a.ws.lru.get_cached(&info.right_path);
        let crop_opt = a.ws.active_crop;
        let mode = a.ws.compare_mode;
        let diff_key = (
            path_key(&info.left_path),
            path_key(&info.right_path),
            info.orient,
        );
        let cached_diff =
            a.ws.diff_cache
                .as_ref()
                .filter(|(k, _)| *k == diff_key)
                .map(|(_, img)| Arc::clone(img));

        let need_diff = mode == CompareMode::DiffMap && cached_diff.is_none();
        let need_async =
            img_a.is_none() || img_b.is_none() || need_diff || !uncached_mtimes.is_empty();

        let left_img = img_a.as_ref().map(|la| {
            let a_vis = match crop_opt {
                Some(c) if c.a_is_larger => comparer::draw_crop_box(la, &c),
                _ => (**la).clone(),
            };
            zoom.slice_viewport(&a_vis)
        });
        let right_img = img_b.as_ref().map(|lb| {
            let b_rot = verify::orient_rgba(lb, info.orient);
            let b_vis = match crop_opt {
                Some(c) if !c.a_is_larger => comparer::draw_crop_box(&b_rot, &c),
                _ => b_rot,
            };
            zoom.slice_viewport(&b_vis)
        });
        let diff_img = if mode == CompareMode::DiffMap {
            cached_diff.as_ref().map(|d| zoom.slice_viewport(d))
        } else {
            None
        };

        let (preview_loading, preview_progress, preview_loading_text) = if need_async {
            let req_id = a.preview_gen.fetch_add(1, Ordering::Relaxed) + 1;
            let show_bar = img_a.is_none() || img_b.is_none() || need_diff;
            let bar = if show_bar {
                let txt = if a.ws.lang == Lang::PtBr {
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
                let frac = if img_a.is_some() || img_b.is_some() {
                    0.55
                } else {
                    0.15
                };
                (true, frac, txt)
            } else {
                (false, 0.0, "")
            };
            let prefetch = a.ws.collect_neighbor_prefetch(tab == 0);
            let _ = a.preview_tx.send(PreviewRequest {
                req_id,
                lang: a.ws.lang,
                left_path: info.left_path,
                right_path: info.right_path,
                left_cached: img_a,
                right_cached: img_b,
                want_diff: need_diff,
                orient: info.orient,
                mtime_paths: uncached_mtimes,
                prefetch,
            });
            bar
        } else {
            (false, 0.0, "")
        };

        ComparerFrame {
            zoom_label,
            left_caption: info.left_caption,
            right_caption: info.right_caption,
            compare_reason: info.reason,
            left_img,
            right_img,
            diff_img,
            preview_loading,
            preview_progress,
            preview_loading_text,
        }
    });

    ui.set_zoom_label(SharedString::from(frame.zoom_label));
    ui.set_left_caption(SharedString::from(frame.left_caption));
    ui.set_right_caption(SharedString::from(frame.right_caption));
    ui.set_compare_reason(SharedString::from(frame.compare_reason));
    ui.set_left_image(
        frame
            .left_img
            .as_ref()
            .map_or_else(Image::default, rgba_to_slint),
    );
    ui.set_right_image(
        frame
            .right_img
            .as_ref()
            .map_or_else(Image::default, rgba_to_slint),
    );
    ui.set_diff_image(
        frame
            .diff_img
            .as_ref()
            .map_or_else(Image::default, rgba_to_slint),
    );
    ui.set_preview_loading(frame.preview_loading);
    if frame.preview_loading {
        ui.set_preview_progress(frame.preview_progress);
        ui.set_preview_loading_text(SharedString::from(frame.preview_loading_text));
    }
}

struct FolderPreviewView {
    text: String,
    has_downgrade: bool,
    confirmed: bool,
    warning: String,
}

fn refresh_folder_preview(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let view: FolderPreviewView = with_state_mut(st, |a| {
        let lang = a.ws.lang;
        let confirmed = a.ws.folder_downgrade_confirmed;
        let Some(idx) = a.ws.selected_folder_pair else {
            return FolderPreviewView {
                text: String::new(),
                has_downgrade: false,
                confirmed: false,
                warning: String::new(),
            };
        };
        let Some(fp) = a.ws.folder_pairs.get(idx).cloned() else {
            return FolderPreviewView {
                text: String::new(),
                has_downgrade: false,
                confirmed: false,
                warning: String::new(),
            };
        };
        let (keep, disc) = if a.ws.folder_keep_a {
            (&fp.folder_a, &fp.folder_b)
        } else {
            (&fp.folder_b, &fp.folder_a)
        };
        let Some(prev) = a.ws.recompute_folder_preview() else {
            return FolderPreviewView {
                text: String::new(),
                has_downgrade: false,
                confirmed: false,
                warning: String::new(),
            };
        };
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
        if prev.downgrades.is_empty() {
            FolderPreviewView {
                text,
                has_downgrade: false,
                confirmed: false,
                warning: String::new(),
            }
        } else {
            let header = if lang == Lang::PtBr {
                format!(
                    "{} ({} grupo(s)):",
                    l.downgrade_warning_title,
                    prev.downgrades.len()
                )
            } else {
                format!(
                    "{} ({} group(s)):",
                    l.downgrade_warning_title,
                    prev.downgrades.len()
                )
            };
            let item_prefix = if lang == Lang::PtBr { "Grupo" } else { "Group" };
            let mut lines = vec![header];
            for dg in prev.downgrades.iter().take(5) {
                let rs: Vec<&str> = dg
                    .reasons
                    .iter()
                    .map(|c| i18n::downgrade_reason(lang, c))
                    .collect();
                lines.push(format!(
                    "• {item_prefix} #{}: {} ({})",
                    dg.group_id,
                    dg.kept_path
                        .file_name()
                        .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                    rs.join(", ")
                ));
            }
            FolderPreviewView {
                text,
                has_downgrade: true,
                confirmed,
                warning: lines.join("\n"),
            }
        }
    });

    ui.set_folder_preview_text(SharedString::from(view.text));
    ui.set_folder_has_downgrade(view.has_downgrade);
    ui.set_folder_downgrade_confirmed(view.confirmed);
    ui.set_folder_downgrade_warning(SharedString::from(view.warning));
}

fn refresh_pending_summary(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let (files, summary) = with_state(st, |a| {
        let (files, bytes) = a.ws.pending_discard_counts();
        let summary = if files > 0 {
            if a.ws.lang == Lang::PtBr {
                format!(
                    "Selecionado para descarte: {files} arquivo(s) ({})",
                    i18n::format_bytes(bytes)
                )
            } else {
                format!(
                    "Selected for disposal: {files} file(s) ({})",
                    i18n::format_bytes(bytes)
                )
            }
        } else {
            String::new()
        };
        (files, summary)
    });
    ui.set_has_pending_discards(files > 0);
    ui.set_pending_action_summary(SharedString::from(summary));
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

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::Once;

    use slint::Model;
    use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
    use slint::platform::{Platform, WindowAdapter};

    use super::*;
    use crate::exact::Copy;
    use crate::features::GreenAttrs;
    use crate::format::Kind;
    use crate::groups::{GreenGroupKind, GreenMember, GreenRelation};
    use crate::session::{ReviewSession, StoredGreenGroup, StoredYellowAlert};
    use crate::workspace::LoadedSessionData;

    struct HeadlessPlatform;

    impl Platform for HeadlessPlatform {
        fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, slint::PlatformError> {
            Ok(MinimalSoftwareWindow::new(RepaintBufferType::ReusedBuffer))
        }
    }

    fn init_headless_slint() {
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            let _ = slint::platform::set_platform(Box::new(HeadlessPlatform));
        });
    }

    fn make_group(id: u64, a_path: &str, b_path: &str) -> GreenGroup {
        GreenGroup {
            id,
            kind: GreenGroupKind::Reencoded,
            members: vec![
                GreenMember {
                    content_hash: [id as u8; 32],
                    kind: Kind::Png,
                    width: 3840,
                    height: 2160,
                    attrs: GreenAttrs::default(),
                    relation: GreenRelation::Reference,
                    copies: vec![Copy {
                        paths: vec![PathBuf::from(a_path)],
                        size: 2_000_000,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: None,
                },
                GreenMember {
                    content_hash: [id as u8 + 100; 32],
                    kind: Kind::Jpeg,
                    width: 1920,
                    height: 1080,
                    attrs: GreenAttrs::default(),
                    relation: GreenRelation::Reencoded,
                    copies: vec![Copy {
                        paths: vec![PathBuf::from(b_path)],
                        size: 350_000,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: Some(0.98),
                },
            ],
        }
    }

    /// Exercises every wired Slint UI callback headlessly through `MainWindow` so any `RefCell`
    /// borrow held across `match`, `if let`, or re-entrant `refresh_*` calls panics immediately
    /// under `cargo test`.
    #[test]
    fn headless_slint_callbacks_never_panic_on_refcell_reentry() {
        init_headless_slint();

        let dir = std::env::temp_dir().join(format!(
            "mediadiff-gui-headless-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sess_path = dir.join("session.sqlite");
        // Ensure a valid SQLite ReviewSession exists so `apply_loaded_session` opens it cleanly.
        drop(ReviewSession::open(&sess_path).unwrap());

        let ui = MainWindow::new().unwrap();
        let (preview_tx, _preview_rx) = crossbeam_channel::unbounded::<PreviewRequest>();
        let preview_gen = Arc::new(AtomicU64::new(0));
        let events: Arc<Mutex<Vec<WorkspaceEvent>>> = Arc::new(Mutex::new(Vec::new()));

        let state = Rc::new(RefCell::new(SlintAdapter::new(
            &UiOptions {
                initial_session: None,
                cache_path: dir.join("cache.sqlite"),
                model_path: None,
                lang: Lang::PtBr,
            },
            preview_tx,
            Arc::clone(&preview_gen),
            Arc::clone(&events),
        )));
        bind_window(&ui, &state, Lang::PtBr);

        let g1 = make_group(1, r"F:\lib\A\one.png", r"F:\lib\B\one.jpg");
        let g2 = make_group(2, r"F:\lib\A\two.png", r"F:\lib\B\two.jpg");
        let green_groups = vec![g1, g2];
        let folder_pairs = crate::session::folder_pair_summaries(&green_groups);
        let stored_greens = vec![
            StoredGreenGroup {
                id: 1,
                kind: "reencoded".into(),
                extra_copies: 1,
                extra_bytes: 350_000,
                reviewed: false,
                members: Vec::new(),
            },
            StoredGreenGroup {
                id: 2,
                kind: "reencoded".into(),
                extra_copies: 1,
                extra_bytes: 350_000,
                reviewed: false,
                members: Vec::new(),
            },
        ];
        let yellow_alerts = vec![StoredYellowAlert {
            id: 10,
            class: "edited".into(),
            hash_a_hex: "00".repeat(32),
            hash_b_hex: "11".repeat(32),
            rep_a: PathBuf::from(r"F:\lib\A\edit_a.png"),
            rep_b: PathBuf::from(r"F:\lib\B\edit_b.png"),
            orient: 0,
            blocking_attrs: Vec::new(),
            sscd_cosine: Some(0.85),
            phash_best8: 12,
            cell_err: Some(0.05),
            cell_bias: Some(0.01),
            crop_ncc: None,
            crop_cover: None,
            reasons: vec!["local edit".into()],
            from_unmerged_green: false,
            reviewed: false,
        }];

        // 1. Deliver `SessionLoaded` through the async drain callback (previously panicked at L199 -> L887).
        events.lock().unwrap().push(WorkspaceEvent::SessionLoaded {
            path: sess_path.clone(),
            result: Ok(Box::new(LoadedSessionData {
                path: sess_path,
                roots: vec![PathBuf::from(r"F:\lib")],
                stored_greens,
                green_groups,
                yellow_alerts,
                decisions: HashMap::new(),
                disposed_keys: HashSet::new(),
                folder_pairs,
                batches: Vec::new(),
            })),
        });
        ui.invoke_poll_async_results();
        assert_eq!(ui.get_green_groups().row_count(), 2);
        assert_eq!(ui.get_yellow_alerts().row_count(), 1);
        assert_eq!(ui.get_selected_green_idx(), 0);

        // 2. Arrow-key stepping & reviewed toggles (previously panicked at L323, L330, L470, L481).
        ui.invoke_step_selection(1);
        assert_eq!(ui.get_selected_green_idx(), 1);
        ui.invoke_step_selection(-1);
        assert_eq!(ui.get_selected_green_idx(), 0);
        ui.invoke_select_green_group(1);
        ui.invoke_select_member_compare(0);
        ui.invoke_toggle_group_reviewed();
        assert!(ui.get_green_groups().row_data(1).unwrap().reviewed);

        // 3. Decisions, auto-select, comparer modes, zoom/pan, and language toggle.
        ui.invoke_set_member_decision(1, Decision::Discard as i32);
        assert!(ui.get_has_pending_discards());
        ui.invoke_auto_select_best();
        ui.invoke_set_compare_mode(3);
        ui.invoke_toggle_blink();
        ui.invoke_zoom_in();
        ui.invoke_pan_view(0.1, 0.1);
        ui.invoke_zoom_out();
        ui.invoke_zoom_reset();
        ui.invoke_toggle_language();

        // 4. Deliver `PreviewReady` & `Prefetched` events with a synthetic 4x4 RGBA image.
        let req_id = preview_gen.load(Ordering::Relaxed);
        let tiny = Arc::new(RgbaImage {
            width: 4,
            height: 4,
            rgba: vec![128u8; 4 * 4 * 4],
        });
        events.lock().unwrap().push(WorkspaceEvent::PreviewReady {
            req_id,
            left: Some((PathBuf::from(r"F:\lib\A\two.png"), Arc::clone(&tiny))),
            right: Some((PathBuf::from(r"F:\lib\B\two.jpg"), Arc::clone(&tiny))),
            diff: None,
            mtimes: vec![
                (
                    path_key(std::path::Path::new(r"F:\lib\A\two.png")),
                    Some(1_700_000_000),
                ),
                (
                    path_key(std::path::Path::new(r"F:\lib\B\two.jpg")),
                    Some(1_750_000_000),
                ),
            ],
        });
        events.lock().unwrap().push(WorkspaceEvent::Prefetched {
            path: PathBuf::from(r"F:\lib\A\one.png"),
            img: tiny,
        });
        ui.invoke_poll_async_results();

        // 5. Yellow alerts tab: select, step, toggle reviewed.
        ui.invoke_select_tab(1);
        ui.invoke_select_yellow_alert(0);
        ui.invoke_step_selection(1);
        ui.invoke_toggle_alert_reviewed();
        assert!(ui.get_yellow_alerts().row_data(0).unwrap().reviewed);

        // 6. Folder A x B tab: select pair, trigger downgrade warning, confirm, apply.
        ui.invoke_select_tab(2);
        ui.invoke_select_folder_pair(0);
        ui.invoke_preview_folder_direction(false);
        assert!(ui.get_folder_has_downgrade());
        ui.invoke_apply_folder_rule();
        ui.invoke_confirm_folder_downgrade();
        assert!(ui.get_folder_downgrade_confirmed());
        ui.invoke_apply_folder_rule();

        // 7. History tab, Settings tab (language, cache clear, updates), & cancel scan callback.
        ui.invoke_select_tab(3);
        ui.invoke_select_tab(4);
        ui.invoke_set_language("en".into());
        assert!(!ui.get_is_pt_br());
        assert_eq!(ui.get_strings().btn_lang_switch.as_str(), "EN");
        ui.invoke_set_language("pt-BR".into());
        assert!(ui.get_is_pt_br());
        assert_eq!(ui.get_strings().btn_lang_switch.as_str(), "PT-BR");
        ui.invoke_clear_cache();
        ui.invoke_check_updates();
        assert!(!ui.get_update_status_text().is_empty());
        ui.invoke_cancel_scan();

        #[expect(
            clippy::disallowed_methods,
            reason = "test cleanup of its own temporary folder"
        )]
        let _ = std::fs::remove_dir_all(&dir);
    }
}
