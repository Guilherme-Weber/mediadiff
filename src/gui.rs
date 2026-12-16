//! Thin Slint 1.19 GUI adapter over [`crate::workspace::ReviewWorkspace`].
//!
//! All review state, safety invariants (`disposed_keys`, last-survivor guard, Folder A x B
//! downgrade gate), background preview decoding, and scan-job validation live in UI-agnostic Rust
//! modules (`workspace`, `engine`, `session`, `actions`, `comparer`, `i18n`). This module only
//! binds `ui/app.slint` models and callbacks so a future GPUI migration replaces only this file
//! and `ui/app.slint`.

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

    apply_strings(&ui, opts.lang);
    ui.set_status_text(SharedString::from(i18n::labels(opts.lang).status_ready));

    wire_async_drain(&ui, &state);
    if let Some(sess_path) = &opts.initial_session {
        start_session_load(&ui, &state, sess_path.clone());
    }
    wire_navigation_callbacks(&ui, &state);
    wire_scan_and_session_callbacks(&ui, &state);
    wire_decision_and_action_callbacks(&ui, &state);
    wire_comparer_callbacks(&ui, &state);
    wire_folder_and_history_callbacks(&ui, &state);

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
            let ev_arc = Arc::clone(&st.borrow().events);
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
                    let (is_current, had_mtimes) = {
                        let mut a = st.borrow_mut();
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
                WorkspaceEvent::Prefetched { path, img } => {
                    st.borrow_mut().ws.lru.insert(&path, img);
                }
                WorkspaceEvent::SessionLoaded { path, result } => {
                    st.borrow_mut().ws.loading_session = false;
                    ui.set_loading_session(false);
                    ui.set_busy_bar_visible(false);
                    let (lang, warnings) = {
                        let mut a = st.borrow_mut();
                        let w = std::mem::take(&mut a.ws.pending_scan_warnings);
                        (a.ws.lang, w)
                    };
                    match result {
                        Ok(data) => match st.borrow_mut().ws.apply_loaded_session(*data) {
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
                            Err(e) => ui.set_status_text(SharedString::from(format!("Error: {e}"))),
                        },
                        Err(e) => ui.set_status_text(SharedString::from(format!("Error: {e}"))),
                    }
                }
                WorkspaceEvent::ScanFinished(result) => {
                    ui.set_scanning(false);
                    st.borrow_mut().ws.scan_cancel = None;
                    match result {
                        Ok((sp, warnings)) => {
                            st.borrow_mut().ws.pending_scan_warnings = warnings;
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
            {
                let mut a = st.borrow_mut();
                a.ws.active_crop = None;
                a.ws.zoom.reset();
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
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_toggle_language(move || {
            let lang = {
                let mut a = st.borrow_mut();
                a.ws.lang = a.ws.lang.toggle();
                a.ws.lang
            };
            if let Some(ui) = ui_w.upgrade() {
                apply_strings(&ui, lang);
                refresh_all(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_select_green_group(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            if !st.borrow_mut().ws.select_green(i) {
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
            st.borrow_mut().ws.selected_member = i;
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
            if !st.borrow_mut().ws.select_yellow(i) {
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
            if tab == 0
                && let Some(next) = st.borrow_mut().ws.step_green(delta as isize)
            {
                ui.set_selected_green_idx(next as i32);
                ui.set_selected_member_idx(1);
                ui.invoke_ensure_green_visible(next as i32);
                refresh_active_green(&ui, &st);
            } else if tab == 1
                && let Some(next) = st.borrow_mut().ws.step_yellow(delta as isize)
            {
                ui.set_selected_yellow_idx(next as i32);
                ui.invoke_ensure_yellow_visible(next as i32);
                refresh_comparer_images(&ui, &st);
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
            let (cfg, cancel, lang, events) = {
                let mut a = st.borrow_mut();
                if a.ws.scan_cancel.is_some() || a.ws.loading_session {
                    return;
                }
                let cfg = a.ws.build_scan_job_config(folder.clone());
                if let Err(e) = engine::validate_scan_job(&cfg) {
                    if let Some(ui) = ui_w.upgrade() {
                        ui.set_status_text(SharedString::from(format!("Refused: {e}")));
                    }
                    return;
                }
                let cancel = Arc::new(AtomicBool::new(false));
                a.ws.scan_cancel = Some(Arc::clone(&cancel));
                (cfg, cancel, a.ws.lang, Arc::clone(&a.events))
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

            std::thread::spawn(move || {
                while !done_poll.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(200));
                    let (msg, frac, indet, pct) = workspace::format_progress_bar(&prog_poll, lang);
                    let _ = ui_prog.upgrade_in_event_loop(move |ui| {
                        ui.set_busy_label(SharedString::from(&msg));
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
            if let Some(flag) = &st.borrow().ws.scan_cancel {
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
            let res = st.borrow_mut().ws.set_member_decision(mi, dec);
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
            if st.borrow_mut().ws.toggle_active_green_reviewed()
                && let Some(ui) = ui_w.upgrade()
            {
                refresh_green_list(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_toggle_alert_reviewed(move || {
            if st.borrow_mut().ws.toggle_active_yellow_reviewed()
                && let Some(ui) = ui_w.upgrade()
            {
                refresh_yellow_list(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_auto_select_best(move || {
            let (count, lang) = {
                let mut a = st.borrow_mut();
                (a.ws.auto_select_best(), a.ws.lang)
            };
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
            let lang = st.borrow().ws.lang;
            let status = match st.borrow_mut().ws.check_crop_active_alert() {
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
            st.borrow_mut().ws.compare_mode = match mode {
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
        let st = Rc::clone(state);
        ui.on_toggle_blink(move || {
            let next = {
                let mut a = st.borrow_mut();
                a.ws.compare_mode = match a.ws.compare_mode {
                    CompareMode::BlinkA => CompareMode::BlinkB,
                    _ => CompareMode::BlinkA,
                };
                if a.ws.compare_mode == CompareMode::BlinkA {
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
        let st = Rc::clone(state);
        ui.on_zoom_in(move || {
            st.borrow_mut().ws.zoom.zoom_in();
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_zoom_out(move || {
            st.borrow_mut().ws.zoom.zoom_out();
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_zoom_reset(move || {
            st.borrow_mut().ws.zoom.reset();
            if let Some(ui) = ui_w.upgrade() {
                refresh_comparer_images(&ui, &st);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_pan_view(move |dx, dy| {
            let zoomed = {
                let mut a = st.borrow_mut();
                if a.ws.zoom.zoom > 1.01 {
                    a.ws.zoom.pan(dx, dy);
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
}

fn wire_folder_and_history_callbacks(ui: &MainWindow, state: &Rc<RefCell<SlintAdapter>>) {
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_select_folder_pair(move |idx| {
            let Ok(i) = usize::try_from(idx) else { return };
            if !st.borrow_mut().ws.select_folder_pair(i) {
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
            st.borrow_mut().ws.set_folder_keep_a(keep_a);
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
            st.borrow_mut().ws.confirm_folder_downgrade();
            if let Some(ui) = ui_w.upgrade() {
                ui.set_folder_downgrade_confirmed(true);
            }
        });
    }
    {
        let ui_w = ui.as_weak();
        let st = Rc::clone(state);
        ui.on_apply_folder_rule(move || {
            let (res, lang) = {
                let mut a = st.borrow_mut();
                (a.ws.apply_folder_rule(), a.ws.lang)
            };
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
            let (res, lang) = {
                let mut a = st.borrow_mut();
                (a.ws.undo_batch(&RealActionBackend, &bid), a.ws.lang)
            };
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
    let mut a = st.borrow_mut();
    let lang = a.ws.lang;
    match a.ws.execute_action(&RealActionBackend, action, true) {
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
    let (lang, events) = {
        let mut a = st.borrow_mut();
        if a.ws.loading_session || a.ws.scan_cancel.is_some() {
            return;
        }
        a.ws.loading_session = true;
        (a.ws.lang, Arc::clone(&a.events))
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
        let ui_step = ui_w.clone();
        let result = workspace::load_session_snapshot(&path, |frac, pt, en| {
            let lbl = if lang == Lang::PtBr { pt } else { en };
            let pct = format!("{:.0}%", frac * 100.0);
            let _ = ui_step.upgrade_in_event_loop(move |ui| {
                ui.set_busy_progress(frac);
                ui.set_busy_label(SharedString::from(lbl));
                ui.set_busy_percent_label(SharedString::from(pct));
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

fn refresh_all(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    {
        let a = st.borrow();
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
        ui.set_summary_badge(SharedString::from(badge));
        ui.set_selected_green_idx(ws.selected_green.map_or(-1, |i| i as i32));
        ui.set_selected_yellow_idx(ws.selected_yellow.map_or(-1, |i| i as i32));
        ui.set_selected_folder_pair_idx(ws.selected_folder_pair.map_or(-1, |i| i as i32));
    }
    refresh_green_list(ui, st);
    refresh_yellow_list(ui, st);
    refresh_folder_pairs(ui, st);
    refresh_batches(ui, st);
    refresh_active_green(ui, st);
    refresh_folder_preview(ui, st);
    refresh_pending_summary(ui, st);
}

fn refresh_green_list(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let a = st.borrow();
    let ws = &a.ws;
    let l = i18n::labels(ws.lang);
    let rows: Vec<GroupRow> = ws
        .green_groups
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
        .collect();
    ui.set_green_groups(ModelRc::new(VecModel::from(rows)));
}

fn refresh_yellow_list(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let a = st.borrow();
    let ws = &a.ws;
    let l = i18n::labels(ws.lang);
    let rows: Vec<AlertRow> = ws
        .yellow_alerts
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
        .collect();
    ui.set_yellow_alerts(ModelRc::new(VecModel::from(rows)));
}

fn refresh_folder_pairs(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let a = st.borrow();
    let rows: Vec<FolderPairRow> =
        a.ws.folder_pairs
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

fn refresh_batches(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let a = st.borrow();
    let ws = &a.ws;
    let rows: Vec<BatchRow> = ws
        .batches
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
        .collect();
    ui.set_batches(ModelRc::new(VecModel::from(rows)));
}

fn refresh_active_green(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    {
        let a = st.borrow();
        let ws = &a.ws;
        let Some(gi) = ws.selected_green else {
            ui.set_active_members(ModelRc::new(VecModel::<MemberRow>::default()));
            return;
        };
        let Some(g) = ws.green_groups.get(gi) else {
            return;
        };
        let flat = ws.flatten_active_group_copies();
        let rows: Vec<MemberRow> = flat
            .iter()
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
            .collect();
        ui.set_active_members(ModelRc::new(VecModel::from(rows)));
    }
    refresh_comparer_images(ui, st);
}

fn refresh_comparer_images(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let tab = ui.get_active_tab();
    let mut a = st.borrow_mut();
    ui.set_zoom_label(SharedString::from(format!(
        "{:.0}%",
        a.ws.zoom.zoom * 100.0
    )));

    let pair = if tab == 0 || tab == 1 {
        a.ws.active_pair_info(tab == 0)
    } else {
        None
    };

    let Some((info, uncached_mtimes)) = pair else {
        ui.set_preview_loading(false);
        ui.set_left_image(Image::default());
        ui.set_right_image(Image::default());
        ui.set_diff_image(Image::default());
        ui.set_left_caption(SharedString::new());
        ui.set_right_caption(SharedString::new());
        ui.set_compare_reason(SharedString::new());
        return;
    };

    ui.set_left_caption(SharedString::from(info.left_caption));
    ui.set_right_caption(SharedString::from(info.right_caption));
    ui.set_compare_reason(SharedString::from(info.reason));

    let img_a = a.ws.lru.get_cached(&info.left_path);
    let img_b = a.ws.lru.get_cached(&info.right_path);
    let zoom = a.ws.zoom;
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
    let need_async = img_a.is_none() || img_b.is_none() || need_diff || !uncached_mtimes.is_empty();

    if let Some(la) = &img_a {
        let a_vis = match crop_opt {
            Some(c) if c.a_is_larger => comparer::draw_crop_box(la, &c),
            _ => (**la).clone(),
        };
        ui.set_left_image(rgba_to_slint(&zoom.slice_viewport(&a_vis)));
    } else {
        ui.set_left_image(Image::default());
    }
    if let Some(lb) = &img_b {
        let b_rot = verify::orient_rgba(lb, info.orient);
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
        let req_id = a.preview_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let show_bar = img_a.is_none() || img_b.is_none() || need_diff;
        if show_bar {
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
    } else {
        ui.set_preview_loading(false);
    }
}

fn refresh_folder_preview(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let mut a = st.borrow_mut();
    let lang = a.ws.lang;
    let confirmed = a.ws.folder_downgrade_confirmed;
    let Some(idx) = a.ws.selected_folder_pair else {
        ui.set_folder_preview_text(SharedString::new());
        ui.set_folder_has_downgrade(false);
        return;
    };
    let Some(fp) = a.ws.folder_pairs.get(idx).cloned() else {
        return;
    };
    let (keep, disc) = if a.ws.folder_keep_a {
        (&fp.folder_a, &fp.folder_b)
    } else {
        (&fp.folder_b, &fp.folder_a)
    };
    let Some(prev) = a.ws.recompute_folder_preview() else {
        return;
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
    ui.set_folder_preview_text(SharedString::from(text));

    if prev.downgrades.is_empty() {
        ui.set_folder_has_downgrade(false);
        ui.set_folder_downgrade_warning(SharedString::new());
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
        ui.set_folder_has_downgrade(true);
        ui.set_folder_downgrade_confirmed(confirmed);
        ui.set_folder_downgrade_warning(SharedString::from(lines.join("\n")));
    }
}

fn refresh_pending_summary(ui: &MainWindow, st: &Rc<RefCell<SlintAdapter>>) {
    let a = st.borrow();
    let (files, bytes) = a.ws.pending_discard_counts();
    ui.set_has_pending_discards(files > 0);
    if files > 0 {
        let summary = if a.ws.lang == Lang::PtBr {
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
