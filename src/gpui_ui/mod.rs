//! GPUI Kit 1.0.0 desktop front end over [`crate::workspace::ReviewWorkspace`] (ADR 0002).
//!
//! Replaces only the UI adapter layer behind `--features ui-gpui`. All review state, safety
//! invariants (`disposed_keys`, last-survivor guard, Folder A x Folder B downgrade gate),
//! SQLite session persistence, and scan-job validation remain in UI-agnostic Rust modules.

mod lists;
mod settings;
mod theme;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress as UiProgress;
use gpui_kit::component::sidebar::{
    Sidebar, SidebarCollapsible, SidebarFooter, SidebarHeader, SidebarItem as _, SidebarMenu,
    SidebarMenuItem, SidebarToggleButton,
};
use gpui_kit::component::{
    ActiveTheme as _, Collapsible as _, Disableable as _, IconName, Selectable as _, Side,
    Sizable as _, StyledExt as _, h_flex, v_flex,
};
use gpui_kit::{
    AppContext as _, Bounds, Context, ImageSource, InteractiveElement as _, IntoElement, ObjectFit,
    ParentElement as _, Render, RenderImage, SharedString, StatefulInteractiveElement as _,
    Styled as _, StyledImage as _, TaskExt as _, Window, WindowBounds, WindowOptions, div, img, px,
    size,
};
use image::{Frame, RgbaImage as ImgRgba};

use crate::actions::{ActionKind, RealActionBackend};
use crate::comparer::{self, CompareMode};
use crate::decode::RgbaImage;
use crate::engine::{self, Progress as ScanProgress};
use crate::groups::GreenGroup;
use crate::i18n::{self, Lang};
use crate::paths::path_key;
use crate::session::Decision;
use crate::verify;
use crate::workspace::{
    self, CacheStats, GITHUB_RELEASES_URL, GITHUB_REPO_URL, ReviewWorkspace, UiOptions,
    WorkspaceConfig, open_external_url,
};

/// Active top-level navigation page (matching `v0.1.1` WinUI 3 layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NavTab {
    Green = 0,
    Yellow = 1,
    Folders = 2,
    History = 3,
    Settings = 4,
}

/// Root GPUI view entity wrapping the UI-agnostic [`ReviewWorkspace`].
pub(crate) struct WorkspaceView {
    pub(crate) ws: ReviewWorkspace,
    pub(crate) active_tab: NavTab,
    pub(crate) sidebar_collapsed: bool,
    pub(crate) status_text: String,
    pub(crate) busy_visible: bool,
    pub(crate) busy_indeterminate: bool,
    pub(crate) busy_progress: f32,
    pub(crate) busy_percent: String,
    pub(crate) preview_loading: bool,
    pub(crate) preview_gen: Arc<AtomicU64>,
    pub(crate) left_img: Option<Arc<RenderImage>>,
    pub(crate) right_img: Option<Arc<RenderImage>>,
    pub(crate) diff_img: Option<Arc<RenderImage>>,
    pub(crate) left_caption: String,
    pub(crate) right_caption: String,
    pub(crate) compare_reason: String,
    pub(crate) cache_stats: CacheStats,
    pub(crate) model_status: String,
    pub(crate) update_status: String,
}

impl WorkspaceView {
    fn new(opts: &UiOptions, cx: &mut Context<Self>) -> Self {
        let ws = ReviewWorkspace::new(&WorkspaceConfig {
            cache_path: opts.cache_path.clone(),
            model_path: opts.model_path.clone(),
            session_path: opts.initial_session.clone(),
            lang: opts.lang,
        });
        let cache_stats = ws.inspect_cache_stats();
        let model_status = ws.model_status_text();
        let status_text = i18n::labels(opts.lang).status_ready.to_owned();

        let mut view = Self {
            ws,
            active_tab: NavTab::Green,
            sidebar_collapsed: false,
            status_text,
            busy_visible: false,
            busy_indeterminate: false,
            busy_progress: 0.0,
            busy_percent: String::new(),
            preview_loading: false,
            preview_gen: Arc::new(AtomicU64::new(0)),
            left_img: None,
            right_img: None,
            diff_img: None,
            left_caption: String::new(),
            right_caption: String::new(),
            compare_reason: String::new(),
            cache_stats,
            model_status,
            update_status: String::new(),
        };

        if let Some(sess_path) = opts.initial_session.clone() {
            view.start_session_load(sess_path, cx);
        }
        view
    }

    pub(crate) fn busy_active(&self) -> bool {
        self.ws.loading_session || self.ws.scan_cancel.is_some()
    }

    fn summary_badge(&self) -> String {
        if self.ws.green_groups.is_empty() && self.ws.yellow_alerts.is_empty() {
            return String::new();
        }
        let extra_bytes: u64 = self
            .ws
            .green_groups
            .iter()
            .map(GreenGroup::extra_bytes)
            .sum();
        if self.ws.lang == Lang::PtBr {
            format!(
                "{} verdes ({})  •  {} amarelos",
                self.ws.green_groups.len(),
                i18n::format_bytes(extra_bytes),
                self.ws.yellow_alerts.len()
            )
        } else {
            format!(
                "{} green ({})  •  {} yellow",
                self.ws.green_groups.len(),
                i18n::format_bytes(extra_bytes),
                self.ws.yellow_alerts.len()
            )
        }
    }

    fn refresh_settings_meta(&mut self) {
        self.cache_stats = self.ws.inspect_cache_stats();
        self.model_status = self.ws.model_status_text();
    }

    fn select_tab(&mut self, tab: NavTab, cx: &mut Context<Self>) {
        self.active_tab = tab;
        self.ws.active_crop = None;
        self.ws.zoom.reset();
        match tab {
            NavTab::Green | NavTab::Yellow => self.schedule_comparer_refresh(cx),
            NavTab::Folders => {
                let _ = self.ws.recompute_folder_preview();
            }
            NavTab::Settings => self.refresh_settings_meta(),
            NavTab::History => {}
        }
        cx.notify();
    }

    fn toggle_language(&mut self, cx: &mut Context<Self>) {
        let next = self.ws.lang.toggle();
        self.set_language(next, cx);
    }

    pub(crate) fn set_language(&mut self, lang: Lang, cx: &mut Context<Self>) {
        self.ws.lang = lang;
        self.refresh_settings_meta();
        if matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            self.schedule_comparer_refresh(cx);
        }
        cx.notify();
    }

    pub(crate) fn select_green_group(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.ws.select_green(idx) {
            self.schedule_comparer_refresh(cx);
            cx.notify();
        }
    }

    pub(crate) fn select_yellow_alert(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.ws.select_yellow(idx) {
            self.schedule_comparer_refresh(cx);
            cx.notify();
        }
    }

    fn select_member_compare(&mut self, midx: usize, cx: &mut Context<Self>) {
        self.ws.selected_member = midx;
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    fn set_member_decision(&mut self, midx: usize, dec: Decision, cx: &mut Context<Self>) {
        if let Err(msg) = self.ws.set_member_decision(midx, dec) {
            self.status_text = msg;
        }
        cx.notify();
    }

    fn toggle_reviewed(&mut self, cx: &mut Context<Self>) {
        let changed = match self.active_tab {
            NavTab::Green => self.ws.toggle_active_green_reviewed(),
            NavTab::Yellow => self.ws.toggle_active_yellow_reviewed(),
            _ => false,
        };
        if changed {
            cx.notify();
        }
    }

    fn auto_select_best(&mut self, cx: &mut Context<Self>) {
        let count = self.ws.auto_select_best();
        self.status_text = if self.ws.lang == Lang::PtBr {
            format!(
                "Seleção automática aplicada: {count} cópia(s) marcada(s) para descarte (melhor qualidade mantida)."
            )
        } else {
            format!(
                "Auto-selection applied: {count} copy/copies marked for disposal (best quality kept)."
            )
        };
        cx.notify();
    }

    fn execute_action(&mut self, action: ActionKind, cx: &mut Context<Self>) {
        let lang = self.ws.lang;
        self.status_text = match self.ws.execute_action(&RealActionBackend, action, true) {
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
        };
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    pub(crate) fn select_folder_pair(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.ws.select_folder_pair(idx) {
            cx.notify();
        }
    }

    pub(crate) fn set_folder_keep_a(&mut self, keep_a: bool, cx: &mut Context<Self>) {
        self.ws.set_folder_keep_a(keep_a);
        cx.notify();
    }

    pub(crate) fn confirm_folder_downgrade(&mut self, cx: &mut Context<Self>) {
        self.ws.confirm_folder_downgrade();
        cx.notify();
    }

    pub(crate) fn apply_folder_rule(&mut self, cx: &mut Context<Self>) {
        let lang = self.ws.lang;
        self.status_text = match self.ws.apply_folder_rule() {
            Ok(applied) => {
                if lang == Lang::PtBr {
                    format!(
                        "Regra por pasta aplicada: {applied} arquivo(s) marcado(s) para descarte na aba Verde."
                    )
                } else {
                    format!(
                        "Folder rule applied: {applied} file(s) marked for disposal in the Green tab."
                    )
                }
            }
            Err(e) => e,
        };
        cx.notify();
    }

    pub(crate) fn undo_batch(&mut self, batch_id: &str, cx: &mut Context<Self>) {
        let lang = self.ws.lang;
        self.status_text = match self.ws.undo_batch(&RealActionBackend, batch_id) {
            Ok(undo) => {
                if lang == Lang::PtBr {
                    format!(
                        "Desfazer {batch_id}: {} restaurado(s), {} já existente(s), {} ausente/alterado(s), {} erro(s).",
                        undo.restored,
                        undo.skipped_destination_exists,
                        undo.skipped_missing_or_changed,
                        undo.failed
                    )
                } else {
                    format!(
                        "Undo {batch_id}: {} restored, {} destination existed, {} missing/changed, {} failed.",
                        undo.restored,
                        undo.skipped_destination_exists,
                        undo.skipped_missing_or_changed,
                        undo.failed
                    )
                }
            }
            Err(e) => format!("Undo error: {e}"),
        };
        cx.notify();
    }

    pub(crate) fn clear_cache(&mut self, cx: &mut Context<Self>) {
        let lang = self.ws.lang;
        self.status_text = match self.ws.clear_cache() {
            Ok((files, features)) => {
                self.left_img = None;
                self.right_img = None;
                self.diff_img = None;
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
        self.refresh_settings_meta();
        cx.notify();
    }

    pub(crate) fn check_updates(&mut self, cx: &mut Context<Self>) {
        let msg = if self.ws.lang == Lang::PtBr {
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
        self.update_status.clone_from(&msg);
        self.status_text = msg;
        cx.notify();
    }

    pub(crate) fn open_github(&mut self, cx: &mut Context<Self>) {
        if let Err(e) = open_external_url(GITHUB_REPO_URL) {
            self.status_text = format!("Error: {e}");
            cx.notify();
        }
    }

    pub(crate) fn open_releases(&mut self, cx: &mut Context<Self>) {
        if let Err(e) = open_external_url(GITHUB_RELEASES_URL) {
            self.status_text = format!("Error: {e}");
            cx.notify();
        }
    }

    fn set_compare_mode(&mut self, mode: CompareMode, cx: &mut Context<Self>) {
        self.ws.compare_mode = mode;
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    fn toggle_blink(&mut self, cx: &mut Context<Self>) {
        self.ws.compare_mode = match self.ws.compare_mode {
            CompareMode::BlinkA => CompareMode::BlinkB,
            _ => CompareMode::BlinkA,
        };
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    fn open_session_dialog(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .add_filter("mediadiff session", &["sqlite", "db"])
                        .pick_file()
                })
                .await;
            if let Some(path) = picked {
                let _ = this.update(cx, |view, cx| view.start_session_load(path, cx));
            }
        })
        .detach();
    }

    fn pick_scan_folder_dialog(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { rfd::FileDialog::new().pick_folder() })
                .await;
            if let Some(folder) = picked {
                let _ = this.update(cx, |view, cx| view.start_folder_scan(&folder, cx));
            }
        })
        .detach();
    }

    fn pick_move_dest_dialog(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { rfd::FileDialog::new().pick_folder() })
                .await;
            if let Some(dest) = picked {
                let _ = this.update(cx, |view, cx| {
                    view.execute_action(ActionKind::MoveTo { dest_root: dest }, cx);
                });
            }
        })
        .detach();
    }

    fn cancel_scan(&mut self) {
        if let Some(flag) = &self.ws.scan_cancel {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn start_folder_scan(&mut self, folder: &std::path::Path, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let cfg = self.ws.build_scan_job_config(folder.to_path_buf());
        if let Err(e) = engine::validate_scan_job(&cfg) {
            self.status_text = format!("Refused: {e}");
            cx.notify();
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.ws.scan_cancel = Some(Arc::clone(&cancel));
        let lang = self.ws.lang;
        self.busy_visible = true;
        self.busy_indeterminate = true;
        self.busy_progress = 0.0;
        "...".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            format!("Varrendo {}...", folder.display())
        } else {
            format!("Scanning {}...", folder.display())
        };
        cx.notify();

        let progress = Arc::new(ScanProgress::default());
        let done_flag = Arc::new(AtomicBool::new(false));
        let prog_poll = Arc::clone(&progress);
        let done_poll = Arc::clone(&done_flag);

        cx.spawn(async move |this, cx| {
            while !done_poll.load(Ordering::Relaxed) {
                cx.background_executor()
                    .timer(Duration::from_millis(200))
                    .await;
                if done_poll.load(Ordering::Relaxed) {
                    break;
                }
                let (msg, frac, indet, pct) = workspace::format_progress_bar(&prog_poll, lang);
                let _ = this.update(cx, |view, cx| {
                    view.status_text = msg;
                    view.busy_progress = frac;
                    view.busy_indeterminate = indet;
                    view.busy_percent = pct;
                    cx.notify();
                });
            }
        })
        .detach();

        cx.spawn(async move |this, cx| {
            let res: Result<(PathBuf, Vec<String>), String> = cx
                .background_executor()
                .spawn(async move {
                    let out = match engine::run_scan_job(&cfg, &cancel, &progress) {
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
                    out
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.ws.scan_cancel = None;
                match res {
                    Ok((sp, warnings)) => {
                        view.ws.pending_scan_warnings = warnings;
                        view.start_session_load(sp, cx);
                    }
                    Err(msg) => {
                        view.busy_visible = false;
                        view.status_text = msg;
                        view.refresh_settings_meta();
                        cx.notify();
                    }
                }
            });
        })
        .detach();
    }

    fn start_session_load(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        self.ws.loading_session = true;
        let lang = self.ws.lang;
        let name = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        self.busy_visible = true;
        self.busy_indeterminate = false;
        self.busy_progress = 0.15;
        "15%".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            format!("Carregando sessão {name}...")
        } else {
            format!("Loading session {name}...")
        };
        cx.notify();

        cx.spawn(async move |this, cx| {
            let load_path = path.clone();
            let result = cx
                .background_executor()
                .spawn(async move {
                    workspace::load_session_snapshot(&load_path, |_, _, _| {}).map(Box::new)
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.ws.loading_session = false;
                view.busy_visible = false;
                let warnings = std::mem::take(&mut view.ws.pending_scan_warnings);
                match result {
                    Ok(data) => match view.ws.apply_loaded_session(*data) {
                        Ok(()) => {
                            let mut msg = if view.ws.lang == Lang::PtBr {
                                format!("Sessão aberta: {}", path.display())
                            } else {
                                format!("Session loaded: {}", path.display())
                            };
                            if !warnings.is_empty() {
                                msg.push_str("  [");
                                msg.push_str(&warnings.join(" | "));
                                msg.push(']');
                            }
                            view.status_text = msg;
                            view.refresh_settings_meta();
                            view.schedule_comparer_refresh(cx);
                        }
                        Err(e) => {
                            view.status_text = format!("Error: {e}");
                        }
                    },
                    Err(e) => {
                        view.status_text = format!("Error: {e}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn schedule_comparer_refresh(&mut self, cx: &mut Context<Self>) {
        let pair = match self.active_tab {
            NavTab::Green => self.ws.active_pair_info(true),
            NavTab::Yellow => self.ws.active_pair_info(false),
            _ => None,
        };
        let Some((info, _uncached_mtimes)) = pair else {
            self.left_img = None;
            self.right_img = None;
            self.diff_img = None;
            self.left_caption.clear();
            self.right_caption.clear();
            self.compare_reason.clear();
            self.preview_loading = false;
            return;
        };

        self.left_caption = info.left_caption;
        self.right_caption = info.right_caption;
        self.compare_reason = info.reason;

        let img_a = self.ws.lru.get_cached(&info.left_path);
        let img_b = self.ws.lru.get_cached(&info.right_path);
        let mode = self.ws.compare_mode;
        let diff_key = (
            path_key(&info.left_path),
            path_key(&info.right_path),
            info.orient,
        );
        let cached_diff = self
            .ws
            .diff_cache
            .as_ref()
            .filter(|(k, _)| *k == diff_key)
            .map(|(_, d)| Arc::clone(d));

        let need_diff = mode == CompareMode::DiffMap && cached_diff.is_none();
        if let Some(a) = &img_a {
            self.left_img = rgba_to_render_image(a);
        } else {
            self.left_img = None;
        }
        if let Some(b) = &img_b {
            let b_rot = verify::orient_rgba(b, info.orient);
            self.right_img = rgba_to_render_image(&b_rot);
        } else {
            self.right_img = None;
        }
        if mode == CompareMode::DiffMap
            && let Some(d) = &cached_diff
        {
            self.diff_img = rgba_to_render_image(d);
        } else {
            self.diff_img = None;
        }

        if img_a.is_some() && img_b.is_some() && !need_diff {
            self.preview_loading = false;
            return;
        }

        self.preview_loading = true;
        let req_id = self.preview_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let prev_gen = Arc::clone(&self.preview_gen);
        let lp = info.left_path;
        let rp = info.right_path;
        let orient = info.orient;

        cx.spawn(async move |this, cx| {
            let decoded = cx
                .background_executor()
                .spawn(async move {
                    if prev_gen.load(Ordering::Relaxed) != req_id {
                        return None;
                    }
                    let la = img_a.or_else(|| comparer::load_preview_from_disk(&lp));
                    if prev_gen.load(Ordering::Relaxed) != req_id {
                        return None;
                    }
                    let lb = img_b.or_else(|| comparer::load_preview_from_disk(&rp));
                    if prev_gen.load(Ordering::Relaxed) != req_id {
                        return None;
                    }
                    let diff = if need_diff && let (Some(a), Some(b)) = (&la, &lb) {
                        Some(Arc::new(comparer::diff_heatmap(a, b, orient)))
                    } else {
                        None
                    };
                    let l_tex = la.as_deref().and_then(rgba_to_render_image);
                    let r_tex = lb.as_deref().and_then(|b| {
                        let rot = verify::orient_rgba(b, orient);
                        rgba_to_render_image(&rot)
                    });
                    let d_tex = diff.as_deref().and_then(rgba_to_render_image);
                    Some((lp, rp, orient, la, lb, diff, l_tex, r_tex, d_tex))
                })
                .await;

            if let Some((lp, rp, orient, la, lb, diff, l_tex, r_tex, d_tex)) = decoded {
                let _ = this.update(cx, |view, cx| {
                    if let Some(a) = la {
                        view.ws.lru.insert(&lp, a);
                    }
                    if let Some(b) = lb {
                        view.ws.lru.insert(&rp, b);
                    }
                    if let Some(d) = diff {
                        view.ws.diff_cache = Some(((path_key(&lp), path_key(&rp), orient), d));
                    }
                    if view.preview_gen.load(Ordering::Relaxed) == req_id {
                        view.preview_loading = false;
                        view.left_img = l_tex;
                        view.right_img = r_tex;
                        if view.ws.compare_mode == CompareMode::DiffMap {
                            view.diff_img = d_tex;
                        }
                        cx.notify();
                    }
                });
            }
        })
        .detach();
    }

    fn render_sidebar(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let labels = i18n::labels(self.ws.lang);
        let tab = self.active_tab;
        let collapsed = self.sidebar_collapsed;

        let main_menu = SidebarMenu::new()
            .child(
                SidebarMenuItem::new(labels.tab_green)
                    .id("nav-green")
                    .icon(IconName::Copy)
                    .active(tab == NavTab::Green)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.select_tab(NavTab::Green, cx);
                    })),
            )
            .child(
                SidebarMenuItem::new(labels.tab_yellow)
                    .id("nav-yellow")
                    .icon(IconName::TriangleAlert)
                    .active(tab == NavTab::Yellow)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.select_tab(NavTab::Yellow, cx);
                    })),
            )
            .child(
                SidebarMenuItem::new(labels.tab_folders)
                    .id("nav-folders")
                    .icon(IconName::Folder)
                    .active(tab == NavTab::Folders)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.select_tab(NavTab::Folders, cx);
                    })),
            );

        let footer_menu = SidebarMenu::new()
            .child(
                SidebarMenuItem::new(labels.tab_history)
                    .id("nav-history")
                    .icon(IconName::Undo2)
                    .active(tab == NavTab::History)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.select_tab(NavTab::History, cx);
                    })),
            )
            .child(
                SidebarMenuItem::new(labels.tab_settings)
                    .id("nav-settings")
                    .icon(IconName::Settings)
                    .active(tab == NavTab::Settings)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.select_tab(NavTab::Settings, cx);
                    })),
            );

        let sidebar_fg = cx.theme().sidebar_foreground;
        let toggle_btn = SidebarToggleButton::new()
            .side(Side::Left)
            .collapsed(collapsed)
            .on_click(cx.listener(|this, _, _, cx| {
                this.sidebar_collapsed = !this.sidebar_collapsed;
                cx.notify();
            }));
        let footer_el = footer_menu
            .collapsed(collapsed)
            .render("nav-footer-menu", window, cx)
            .into_any_element();

        Sidebar::new("main-sidebar")
            .side(Side::Left)
            .collapsible(SidebarCollapsible::Icon)
            .collapsed(collapsed)
            .header(
                SidebarHeader::new().child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(toggle_btn)
                        .children((!collapsed).then(|| {
                            div()
                                .flex_1()
                                .text_sm()
                                .font_semibold()
                                .text_color(sidebar_fg)
                                .child("mediadiff")
                        })),
                ),
            )
            .child(main_menu)
            .footer(SidebarFooter::new().child(v_flex().w_full().child(footer_el)))
    }

    fn render_command_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let labels = i18n::labels(self.ws.lang);
        let theme = cx.theme();
        let busy = self.busy_active();
        let scanning = self.ws.scan_cancel.is_some();
        let has_greens = !self.ws.green_groups.is_empty();
        let (pending_files, _) = self.ws.pending_discard_counts();
        let badge = self.summary_badge();
        let empty = badge.is_empty();

        let mut left = h_flex()
            .gap_2()
            .items_center()
            .child(
                Button::new("cmd-scan")
                    .small()
                    .label(labels.btn_scan_folder)
                    .disabled(busy)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.pick_scan_folder_dialog(cx);
                    })),
            )
            .child(
                Button::new("cmd-open")
                    .small()
                    .label(labels.btn_open_session)
                    .disabled(busy)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_session_dialog(cx);
                    })),
            );

        if scanning {
            left = left.child(
                Button::new("cmd-cancel")
                    .small()
                    .danger()
                    .label(labels.btn_cancel)
                    .on_click(cx.listener(|this, _, _, _| {
                        this.cancel_scan();
                    })),
            );
        }

        if self.active_tab == NavTab::Green {
            left = left
                .child(div().w(px(1.0)).h(px(20.0)).bg(theme.border))
                .child(
                    Button::new("cmd-auto-best")
                        .small()
                        .label(labels.btn_auto_best)
                        .disabled(busy || !has_greens)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.auto_select_best(cx);
                        })),
                )
                .child(
                    Button::new("cmd-recycle")
                        .small()
                        .label(labels.btn_recycle_bin)
                        .disabled(busy || pending_files == 0)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.execute_action(ActionKind::RecycleBin, cx);
                        })),
                )
                .child(
                    Button::new("cmd-move")
                        .small()
                        .label(labels.btn_move_folder)
                        .disabled(busy || pending_files == 0)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.pick_move_dest_dialog(cx);
                        })),
                );
        }

        h_flex()
            .justify_between()
            .items_center()
            .px_3()
            .py_2()
            .rounded_md()
            .bg(theme.group_box)
            .border_1()
            .border_color(theme.border)
            .child(left)
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(
                        div()
                            .text_xs()
                            .text_color(if empty {
                                theme.muted_foreground
                            } else {
                                theme.foreground
                            })
                            .child(if empty {
                                SharedString::from(labels.top_empty_hint)
                            } else {
                                SharedString::from(badge)
                            }),
                    )
                    .child(
                        Button::new("cmd-lang")
                            .small()
                            .label(labels.btn_lang_switch)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_language(cx);
                            })),
                    ),
            )
    }

    fn render_comparer_pane(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let labels = i18n::labels(self.ws.lang);
        let theme = cx.theme();
        let mode = self.ws.compare_mode;
        let bg_card = theme.group_box;
        let bg_well = theme.muted;
        let border = theme.border;
        let fg = theme.foreground;
        let muted_fg = theme.muted_foreground;
        let accent = theme.primary;
        let warn = theme.warning;

        let toolbar = h_flex()
            .justify_between()
            .items_center()
            .gap_2()
            .child(
                h_flex()
                    .gap_1()
                    .child(
                        Button::new("mode-sbs")
                            .small()
                            .label(labels.mode_side_by_side)
                            .selected(mode == CompareMode::SideBySide)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.set_compare_mode(CompareMode::SideBySide, cx);
                            })),
                    )
                    .child(
                        Button::new("mode-blink")
                            .small()
                            .label(labels.mode_blink)
                            .selected(matches!(mode, CompareMode::BlinkA | CompareMode::BlinkB))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_blink(cx);
                            })),
                    )
                    .child(
                        Button::new("mode-diff")
                            .small()
                            .label(labels.mode_diff_map)
                            .selected(mode == CompareMode::DiffMap)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.set_compare_mode(CompareMode::DiffMap, cx);
                            })),
                    ),
            )
            .child(
                h_flex().gap_1().child(
                    Button::new("btn-reviewed")
                        .small()
                        .label(labels.btn_reviewed)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.toggle_reviewed(cx);
                        })),
                ),
            );

        let viewport = match mode {
            CompareMode::SideBySide => h_flex()
                .flex_1()
                .min_h_0()
                .p_2()
                .gap_2()
                .rounded_sm()
                .bg(bg_well)
                .border_1()
                .border_color(border)
                .child(
                    v_flex()
                        .flex_1()
                        .h_full()
                        .min_w_0()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_h_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .children(self.left_img.clone().map(|ri| {
                                    img(ImageSource::Render(ri))
                                        .size_full()
                                        .object_fit(ObjectFit::Contain)
                                })),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(muted_fg)
                                .truncate()
                                .child(self.left_caption.clone()),
                        ),
                )
                .child(div().w(px(1.0)).h_full().bg(border))
                .child(
                    v_flex()
                        .flex_1()
                        .h_full()
                        .min_w_0()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_h_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .children(self.right_img.clone().map(|ri| {
                                    img(ImageSource::Render(ri))
                                        .size_full()
                                        .object_fit(ObjectFit::Contain)
                                })),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(muted_fg)
                                .truncate()
                                .child(self.right_caption.clone()),
                        ),
                )
                .into_any_element(),
            CompareMode::BlinkA | CompareMode::BlinkB => {
                let is_a = mode == CompareMode::BlinkA;
                let active_tex = if is_a {
                    self.left_img.clone()
                } else {
                    self.right_img.clone()
                };
                let caption = if is_a {
                    format!("[A ⇄ B] {}", self.left_caption)
                } else {
                    format!("[B ⇄ A] {}", self.right_caption)
                };
                v_flex()
                    .id("blink-viewport")
                    .flex_1()
                    .min_h_0()
                    .p_2()
                    .gap_1()
                    .rounded_sm()
                    .bg(bg_well)
                    .border_1()
                    .border_color(border)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_blink(cx);
                    }))
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .flex()
                            .items_center()
                            .justify_center()
                            .children(active_tex.map(|ri| {
                                img(ImageSource::Render(ri))
                                    .size_full()
                                    .object_fit(ObjectFit::Contain)
                            })),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_semibold()
                            .text_color(if is_a { accent } else { warn })
                            .truncate()
                            .child(caption),
                    )
                    .into_any_element()
            }
            CompareMode::DiffMap => v_flex()
                .flex_1()
                .min_h_0()
                .p_2()
                .gap_1()
                .rounded_sm()
                .bg(bg_well)
                .border_1()
                .border_color(border)
                .child(
                    div()
                        .flex_1()
                        .min_h_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .children(self.diff_img.clone().map(|ri| {
                            img(ImageSource::Render(ri))
                                .size_full()
                                .object_fit(ObjectFit::Contain)
                        })),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(warn)
                        .truncate()
                        .child(self.compare_reason.clone()),
                )
                .into_any_element(),
        };

        let mut pane = v_flex()
            .flex_1()
            .h_full()
            .min_w_0()
            .p_2()
            .gap_2()
            .rounded_md()
            .bg(bg_card)
            .border_1()
            .border_color(border)
            .child(toolbar)
            .children(
                self.preview_loading
                    .then(|| UiProgress::new("preview-loading").xsmall().loading(true)),
            )
            .child(viewport)
            .child(
                div()
                    .text_xs()
                    .text_color(muted_fg)
                    .truncate()
                    .child(self.compare_reason.clone()),
            );

        if self.active_tab == NavTab::Green
            && let Some(gi) = self.ws.selected_green
            && let Some(g) = self.ws.green_groups.get(gi)
        {
            let flat = self.ws.flatten_active_group_copies();
            let mut rows = v_flex()
                .h(px(164.0))
                .p_1()
                .gap_1()
                .rounded_sm()
                .bg(bg_well)
                .border_1()
                .border_color(border);
            for (midx, slot) in flat.iter().enumerate().take(4) {
                let dec = self
                    .ws
                    .decisions
                    .get(&(g.id, path_key(&slot.path)))
                    .copied()
                    .unwrap_or(Decision::Undecided);
                let is_sel = midx == self.ws.selected_member;
                rows = rows.child(
                    h_flex()
                        .id(("member-row", midx))
                        .justify_between()
                        .items_center()
                        .px_2()
                        .py_1()
                        .gap_2()
                        .rounded_sm()
                        .bg(if is_sel {
                            theme.list_active
                        } else {
                            theme.transparent
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_member_compare(midx, cx);
                        }))
                        .child(
                            h_flex()
                                .flex_1()
                                .min_w_0()
                                .gap_2()
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(if slot.is_reference {
                                            accent
                                        } else {
                                            muted_fg
                                        })
                                        .child(format!("[{}]", slot.relation)),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .text_xs()
                                        .text_color(fg)
                                        .truncate()
                                        .child(slot.path.display().to_string()),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(muted_fg)
                                        .child(slot.meta.clone()),
                                ),
                        )
                        .child(
                            h_flex()
                                .gap_1()
                                .child(
                                    Button::new(("member-keep", midx))
                                        .xsmall()
                                        .label(labels.btn_keep)
                                        .selected(dec == Decision::Keep)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.set_member_decision(midx, Decision::Keep, cx);
                                        })),
                                )
                                .child(
                                    Button::new(("member-discard", midx))
                                        .xsmall()
                                        .label(labels.btn_discard)
                                        .selected(dec == Decision::Discard)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.set_member_decision(midx, Decision::Discard, cx);
                                        })),
                                ),
                        ),
                );
            }
            pane = pane.child(rows);
        }

        pane
    }

    fn render_footer(&self, cx: &Context<Self>) -> impl IntoElement {
        let labels = i18n::labels(self.ws.lang);
        let theme = cx.theme();
        let (pending_files, pending_bytes) = self.ws.pending_discard_counts();
        let right_text = if self.busy_visible {
            self.busy_percent.clone()
        } else if pending_files > 0 {
            if self.ws.lang == Lang::PtBr {
                format!(
                    "Selecionado para descarte: {pending_files} arquivo(s) ({})",
                    i18n::format_bytes(pending_bytes)
                )
            } else {
                format!(
                    "Selected for disposal: {pending_files} file(s) ({})",
                    i18n::format_bytes(pending_bytes)
                )
            }
        } else {
            labels.shortcuts_hint.to_owned()
        };

        let left_text = if self.status_text.is_empty() {
            labels.safety_note
        } else {
            self.status_text.as_str()
        };

        v_flex()
            .px_3()
            .py_1p5()
            .gap_1()
            .rounded_md()
            .bg(theme.sidebar)
            .border_1()
            .border_color(theme.border)
            .child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .truncate()
                            .child(left_text.to_owned()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(if self.busy_visible {
                                theme.primary
                            } else {
                                theme.muted_foreground
                            })
                            .child(right_text),
                    ),
            )
            .children(self.busy_visible.then(|| {
                UiProgress::new("footer-busy-progress")
                    .xsmall()
                    .loading(self.busy_indeterminate)
                    .value((self.busy_progress * 100.0).clamp(0.0, 100.0))
            }))
    }
}

impl Render for WorkspaceView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bg = cx.theme().background;
        let fg = cx.theme().foreground;
        let content = match self.active_tab {
            NavTab::Green => h_flex()
                .flex_1()
                .min_h_0()
                .gap_2()
                .child(lists::render_green_list(self, cx))
                .child(self.render_comparer_pane(cx))
                .into_any_element(),
            NavTab::Yellow => h_flex()
                .flex_1()
                .min_h_0()
                .gap_2()
                .child(lists::render_yellow_list(self, cx))
                .child(self.render_comparer_pane(cx))
                .into_any_element(),
            NavTab::Folders => lists::render_folders_page(self, cx).into_any_element(),
            NavTab::History => lists::render_history_page(self, cx).into_any_element(),
            NavTab::Settings => settings::render_settings_page(self, cx).into_any_element(),
        };

        h_flex()
            .size_full()
            .bg(bg)
            .text_color(fg)
            .child(self.render_sidebar(window, cx))
            .child(
                v_flex()
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .p_3()
                    .gap_2()
                    .child(self.render_command_bar(cx))
                    .child(content)
                    .child(self.render_footer(cx)),
            )
    }
}

fn rgba_to_render_image(img: &RgbaImage) -> Option<Arc<RenderImage>> {
    if img.width == 0 || img.height == 0 {
        return None;
    }
    let expected = (img.width as usize)
        .saturating_mul(img.height as usize)
        .saturating_mul(4);
    if img.rgba.len() < expected {
        return None;
    }
    // GPUI RenderImage expects BGRA pixels in `image::RgbaImage`.
    let mut bgra = img.rgba[..expected].to_vec();
    for px_chunk in bgra.as_chunks_mut::<4>().0 {
        px_chunk.swap(0, 2);
    }
    let buf = ImgRgba::from_raw(img.width, img.height, bgra)?;
    Some(Arc::new(RenderImage::new(vec![Frame::new(buf)])))
}

/// Launches the GPUI Kit 1.0.0 desktop review window (blocks until the user closes it).
///
/// # Errors
/// Currently always returns `Ok(())` when the GPUI application event loop exits normally.
pub fn run_ui(opts: &UiOptions) -> Result<(), Box<dyn std::error::Error>> {
    let launch = opts.clone();
    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(move |cx| {
            gpui_kit::init(cx);
            theme::apply_dark_theme(cx);

            let bounds = Bounds::centered(None, size(px(1380.0), px(840.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..WindowOptions::default()
            };
            let opts_for_window = launch;
            gpui_kit::open_window(options, cx, move |_window, cx| {
                cx.new(|cx| WorkspaceView::new(&opts_for_window, cx))
            })
            .detach_and_log_err(cx);
        });
    Ok(())
}
