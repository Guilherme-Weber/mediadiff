//! GPUI Kit 1.0.0 desktop front end over [`crate::workspace::ReviewWorkspace`] (ADR 0002).
//!
//! All review state, safety invariants (`disposed_keys`, last-survivor guard, Folder A x Folder B
//! downgrade gate), SQLite session persistence, metadata inspection, and scan-job validation live
//! in UI-agnostic Rust modules (`workspace`, `engine`, `session`, `actions`, `comparer`, `header`,
//! `i18n`). This module binds GPUI Kit components, keybindings, virtualized lists, and GPU
//! `RenderImage` previews to [`ReviewWorkspace`].

mod comparer;
mod lists;
mod settings;
mod theme;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui_kit::assets::IconName as QueueIcon;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress as UiProgress;
use gpui_kit::component::sidebar::{
    Sidebar, SidebarCollapsible, SidebarFooter, SidebarHeader, SidebarItem as _, SidebarMenu,
    SidebarMenuItem, SidebarToggleButton,
};
use gpui_kit::component::{
    ActiveTheme as _, Collapsible as _, Disableable as _, IconName, Side, Sizable as _,
    StyledExt as _, h_flex, v_flex,
};
use gpui_kit::{
    App, AppContext as _, Bounds, Context, FocusHandle, Focusable, InteractiveElement as _,
    IntoElement, KeyBinding, ParentElement as _, Pixels, Point, Render, RenderImage,
    ScrollStrategy, SharedString, Styled as _, Subscription, TitlebarOptions,
    UniformListScrollHandle, Window, WindowBounds, WindowOptions, actions, div, px, size,
};
use image::{Frame, RgbaImage as ImgRgba};

use crate::actions::{self, ActionBackend as _, ActionKind, EntryStatus, RealActionBackend};
use crate::comparer::{self as cmp, CompareMode};
use crate::decode::RgbaImage;
use crate::engine::{self, Progress as ScanProgress};
use crate::groups::GreenGroup;
use crate::header::{self, CopyMetadata};
use crate::i18n::{self, Lang};
use crate::paths::path_key;
use crate::session::{Decision, YellowCategory};
use crate::verify;
use crate::workspace::{
    self, CacheStats, FlatCopySlot, GITHUB_RELEASES_URL, GITHUB_REPO_URL, ReviewWorkspace,
    UiOptions, WorkspaceConfig, open_external_url,
};

const KEY_CONTEXT: &str = "MediadiffWorkspace";

actions!(
    mediadiff,
    [
        SelectPrev,
        SelectNext,
        ToggleBlink,
        ToggleDiffMap,
        ZoomIn,
        ZoomOut,
        ZoomReset,
        ToggleReviewed
    ]
);

/// Registers all workspace keyboard shortcuts in GPUI's global keymap.
pub(crate) fn bind_keys(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("up", SelectPrev, Some(KEY_CONTEXT)),
        KeyBinding::new("down", SelectNext, Some(KEY_CONTEXT)),
        KeyBinding::new("b", ToggleBlink, Some(KEY_CONTEXT)),
        KeyBinding::new("shift-b", ToggleBlink, Some(KEY_CONTEXT)),
        KeyBinding::new("d", ToggleDiffMap, Some(KEY_CONTEXT)),
        KeyBinding::new("shift-d", ToggleDiffMap, Some(KEY_CONTEXT)),
        KeyBinding::new("=", ZoomIn, Some(KEY_CONTEXT)),
        KeyBinding::new("shift-=", ZoomIn, Some(KEY_CONTEXT)),
        KeyBinding::new("+", ZoomIn, Some(KEY_CONTEXT)),
        KeyBinding::new("-", ZoomOut, Some(KEY_CONTEXT)),
        KeyBinding::new("0", ZoomReset, Some(KEY_CONTEXT)),
        KeyBinding::new("r", ToggleReviewed, Some(KEY_CONTEXT)),
        KeyBinding::new("shift-r", ToggleReviewed, Some(KEY_CONTEXT)),
    ]);
}

/// Active top-level navigation page (Windows 11 Fluent left `Sidebar` layout).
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
    pub(crate) focus_handle: FocusHandle,
    pub(crate) green_scroll: UniformListScrollHandle,
    pub(crate) yellow_scroll: UniformListScrollHandle,
    pub(crate) folder_scroll: UniformListScrollHandle,
    pub(crate) member_scroll: UniformListScrollHandle,
    pub(crate) status_text: String,
    pub(crate) error_banner: Option<String>,
    pub(crate) busy_action: bool,
    pub(crate) dialog_open: bool,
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
    pub(crate) pan_dragging: bool,
    pub(crate) pan_did_drag: bool,
    pub(crate) pan_last_pos: Option<Point<Pixels>>,
    pub(crate) cache_stats: CacheStats,
    pub(crate) model_status: String,
    pub(crate) update_status: String,
    pub(crate) update_busy: bool,
    pub(crate) last_update_check: Option<crate::update::UpdateCheck>,
    pub(crate) available_update: Option<crate::update::ReleaseInfo>,
    pub(crate) ai_config: crate::ai::AiConfig,
    pub(crate) ai_status: Option<crate::ai::AiServerStatus>,
    pub(crate) ai_cancel: Option<Arc<AtomicBool>>,
    pub(crate) managed_llama: Arc<Mutex<Option<crate::ai::ManagedLlamaServer>>>,
    pub(crate) ai_setup_backend: crate::ai_setup::LlamaBackend,
    pub(crate) ai_setup_busy: bool,
    pub(crate) ai_setup_progress: f32,
    pub(crate) ai_setup_indeterminate: bool,
    pub(crate) ai_setup_status: String,
    pub(crate) ai_setup_cancel: Option<Arc<AtomicBool>>,
    pub(crate) cached_extra_bytes: u64,
    pub(crate) cached_pending: (u64, u64),
    pub(crate) cached_yellow_pending: (u64, u64),
    pub(crate) cached_old_discards: usize,
    pub(crate) active_flat_copies: Vec<FlatCopySlot>,
    pub(crate) active_yellow_flat: Vec<FlatCopySlot>,
    pub(crate) _subscriptions: Vec<Subscription>,
}

impl Drop for WorkspaceView {
    fn drop(&mut self) {
        if let Some(flag) = &self.ws.scan_cancel {
            flag.store(true, Ordering::Relaxed);
        }
        if let Some(flag) = &self.ai_cancel {
            flag.store(true, Ordering::Relaxed);
        }
        if let Some(flag) = &self.ai_setup_cancel {
            flag.store(true, Ordering::Relaxed);
        }
        if let Ok(mut guard) = self.managed_llama.lock() {
            let _ = guard.take();
        }
        self.preview_gen.fetch_add(1, Ordering::Relaxed);
    }
}

impl Focusable for WorkspaceView {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl WorkspaceView {
    fn new(opts: &UiOptions, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let ws = ReviewWorkspace::new(&WorkspaceConfig {
            cache_path: opts.cache_path.clone(),
            model_path: opts.model_path.clone(),
            session_path: opts.initial_session.clone(),
            lang: opts.lang,
        });
        let cache_stats = CacheStats {
            path: ws.cache_path.clone(),
            exists: false,
            size_bytes: 0,
            file_rows: 0,
            feature_rows: 0,
        };
        let model_status = ws.model_status_text();
        let ai_config = crate::ai::load_config(&crate::ai::default_config_path());
        let status_text = i18n::labels(opts.lang).status_ready.to_owned();
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        let focus_sub = cx.on_focus_lost(window, |this, window, cx| {
            if !this.dialog_open {
                window.focus(&this.focus_handle, cx);
            }
        });

        let mut view = Self {
            ws,
            active_tab: NavTab::Green,
            sidebar_collapsed: false,
            focus_handle,
            green_scroll: UniformListScrollHandle::new(),
            yellow_scroll: UniformListScrollHandle::new(),
            folder_scroll: UniformListScrollHandle::new(),
            member_scroll: UniformListScrollHandle::new(),
            status_text,
            error_banner: None,
            busy_action: false,
            dialog_open: false,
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
            pan_dragging: false,
            pan_did_drag: false,
            pan_last_pos: None,
            cache_stats,
            model_status,
            update_status: String::new(),
            update_busy: false,
            last_update_check: None,
            available_update: None,
            ai_config,
            ai_status: None,
            ai_cancel: None,
            managed_llama: Arc::new(Mutex::new(None)),
            ai_setup_backend: crate::ai_setup::LlamaBackend::detect_default(),
            ai_setup_busy: false,
            ai_setup_progress: 0.0,
            ai_setup_indeterminate: false,
            ai_setup_status: String::new(),
            ai_setup_cancel: None,
            cached_extra_bytes: 0,
            cached_pending: (0, 0),
            cached_yellow_pending: (0, 0),
            cached_old_discards: 0,
            active_flat_copies: Vec::new(),
            active_yellow_flat: Vec::new(),
            _subscriptions: vec![focus_sub],
        };

        view.refresh_settings_meta_async(cx);
        view.refresh_ai_status_async(cx);
        if let Some(sess_path) = opts.initial_session.clone() {
            view.start_session_load(sess_path, cx);
        }
        view
    }

    pub(crate) fn busy_active(&self) -> bool {
        self.ws.loading_session
            || self.ws.scan_cancel.is_some()
            || self.ai_cancel.is_some()
            || self.busy_action
            || self.dialog_open
    }

    pub(crate) fn refresh_cached_counts(&mut self) {
        self.cached_extra_bytes = self
            .ws
            .green_groups
            .iter()
            .map(GreenGroup::extra_bytes)
            .sum();
        self.cached_pending = self.ws.pending_discard_counts();
        self.cached_yellow_pending = self.ws.pending_yellow_discard_counts();
        self.cached_old_discards = self.ws.old_group_discards();
    }

    pub(crate) fn refresh_active_flat(&mut self) {
        self.active_flat_copies = self.ws.flatten_active_group_copies();
        self.active_yellow_flat = self.ws.flatten_active_yellow_copies();
    }

    fn set_error(&mut self, msg: String) {
        self.status_text.clone_from(&msg);
        self.error_banner = Some(msg);
    }

    fn clear_error(&mut self) {
        self.error_banner = None;
    }

    fn summary_badge(&self) -> String {
        if self.ws.green_groups.is_empty() && self.ws.yellow_groups.is_empty() {
            return String::new();
        }
        let extra = i18n::format_bytes(self.cached_extra_bytes);
        let to_review: usize = self.ws.yellow_category_counts()[..3].iter().sum();
        if self.ws.lang == Lang::PtBr {
            format!("{extra} em cópias iguais  •  {to_review} para revisar")
        } else {
            format!("{extra} in identical copies  •  {to_review} to review")
        }
    }

    fn refresh_settings_meta_async(&mut self, cx: &mut Context<Self>) {
        self.model_status = self.ws.model_status_text();
        let cache_path = self.ws.cache_path.clone();
        cx.spawn(async move |this, cx| {
            let stats = cx
                .background_executor()
                .spawn(async move { workspace::inspect_cache_stats_at(&cache_path) })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.cache_stats = stats;
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn select_tab(&mut self, tab: NavTab, cx: &mut Context<Self>) {
        self.active_tab = tab;
        self.ws.active_crop = None;
        self.ws.zoom.reset();
        match tab {
            NavTab::Green | NavTab::Yellow => self.schedule_comparer_refresh(cx),
            NavTab::Folders => {
                self.preview_gen.fetch_add(1, Ordering::Relaxed);
                self.preview_loading = false;
                let _ = self.ws.recompute_folder_preview();
            }
            NavTab::Settings => {
                self.preview_gen.fetch_add(1, Ordering::Relaxed);
                self.preview_loading = false;
                self.refresh_settings_meta_async(cx);
            }
            NavTab::History => {
                self.preview_gen.fetch_add(1, Ordering::Relaxed);
                self.preview_loading = false;
            }
        }
        cx.notify();
    }

    #[cfg(test)]
    pub(crate) fn set_language(&mut self, lang: Lang, cx: &mut Context<Self>) {
        self.set_language_in_window(lang, None, cx);
    }

    pub(crate) fn set_language_in_window(
        &mut self,
        lang: Lang,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let prev_ready = i18n::labels(self.ws.lang).status_ready;
        self.ws.lang = lang;
        if let Some(w) = window {
            w.set_window_title(i18n::labels(lang).app_title);
        }
        if self.status_text == prev_ready {
            i18n::labels(lang)
                .status_ready
                .clone_into(&mut self.status_text);
        }
        if let Some(check) = &self.last_update_check {
            self.update_status = crate::update::format_check_status(check, lang);
        }
        self.refresh_active_flat();
        self.refresh_settings_meta_async(cx);
        if matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            self.schedule_comparer_refresh(cx);
        }
        cx.notify();
    }

    pub(crate) fn select_green_group(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.ws.select_green(idx) {
            self.green_scroll
                .scroll_to_item(idx, ScrollStrategy::Nearest);
            self.member_scroll.scroll_to_item(0, ScrollStrategy::Top);
            self.refresh_active_flat();
            self.schedule_comparer_refresh(cx);
            cx.notify();
        }
    }

    pub(crate) fn set_yellow_filter(
        &mut self,
        filter: Option<YellowCategory>,
        cx: &mut Context<Self>,
    ) {
        self.ws.set_yellow_filter(filter);
        self.yellow_scroll.scroll_to_item(0, ScrollStrategy::Top);
        self.member_scroll.scroll_to_item(0, ScrollStrategy::Top);
        self.refresh_cached_counts();
        self.refresh_active_flat();
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    /// Opens one Yellow queue from the sidebar. Going back to the open queue keeps its selection.
    pub(crate) fn open_yellow_queue(&mut self, queue: YellowCategory, cx: &mut Context<Self>) {
        if self.ws.yellow_filter != Some(queue) {
            self.set_yellow_filter(Some(queue), cx);
        }
        self.select_tab(NavTab::Yellow, cx);
    }

    pub(crate) fn select_yellow_alert(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.ws.select_yellow(idx) {
            self.yellow_scroll
                .scroll_to_item(idx, ScrollStrategy::Nearest);
            self.member_scroll.scroll_to_item(0, ScrollStrategy::Top);
            self.refresh_active_flat();
            self.schedule_comparer_refresh(cx);
            cx.notify();
        }
    }

    pub(crate) fn step_selection(&mut self, delta: isize, cx: &mut Context<Self>) {
        match self.active_tab {
            NavTab::Green => {
                if let Some(next) = self.ws.step_green(delta) {
                    self.green_scroll
                        .scroll_to_item(next, ScrollStrategy::Nearest);
                    self.member_scroll.scroll_to_item(0, ScrollStrategy::Top);
                    self.refresh_active_flat();
                    self.schedule_comparer_refresh(cx);
                    cx.notify();
                }
            }
            NavTab::Yellow => {
                if let Some(next) = self.ws.step_yellow(delta) {
                    self.yellow_scroll
                        .scroll_to_item(next, ScrollStrategy::Nearest);
                    self.member_scroll.scroll_to_item(0, ScrollStrategy::Top);
                    self.refresh_active_flat();
                    self.schedule_comparer_refresh(cx);
                    cx.notify();
                }
            }
            _ => {}
        }
    }

    /// Left-click on member row `midx`: assigns it as `[B]` (swapping with `[A]` if clicked on
    /// the current `[A]` row so the comparer never shows identical `A == B` slots).
    pub(crate) fn select_member_compare(&mut self, midx: usize, cx: &mut Context<Self>) {
        match self.active_tab {
            NavTab::Green => {
                let len = self.active_flat_copies.len();
                if len < 2 {
                    return;
                }
                let clamped = midx.min(len - 1);
                if clamped == self.ws.selected_left_member {
                    std::mem::swap(
                        &mut self.ws.selected_left_member,
                        &mut self.ws.selected_member,
                    );
                } else {
                    self.ws.selected_member = clamped;
                }
            }
            NavTab::Yellow => {
                let len = self.active_yellow_flat.len();
                if len < 2 {
                    return;
                }
                let clamped = midx.min(len - 1);
                if clamped == self.ws.selected_yellow_left_member {
                    std::mem::swap(
                        &mut self.ws.selected_yellow_left_member,
                        &mut self.ws.selected_yellow_member,
                    );
                } else {
                    self.ws.selected_yellow_member = clamped;
                }
            }
            _ => return,
        }
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    /// Right-click on member row `midx`: assigns it as `[A]` (swapping with `[B]` if clicked on
    /// the current `[B]` row), letting users compare any two variants `B` vs `C` freely.
    pub(crate) fn select_member_compare_a(&mut self, midx: usize, cx: &mut Context<Self>) {
        match self.active_tab {
            NavTab::Green => {
                let len = self.active_flat_copies.len();
                if len < 2 {
                    return;
                }
                let clamped = midx.min(len - 1);
                if clamped == self.ws.selected_member {
                    std::mem::swap(
                        &mut self.ws.selected_left_member,
                        &mut self.ws.selected_member,
                    );
                } else {
                    self.ws.selected_left_member = clamped;
                }
            }
            NavTab::Yellow => {
                let len = self.active_yellow_flat.len();
                if len < 2 {
                    return;
                }
                let clamped = midx.min(len - 1);
                if clamped == self.ws.selected_yellow_member {
                    std::mem::swap(
                        &mut self.ws.selected_yellow_left_member,
                        &mut self.ws.selected_yellow_member,
                    );
                } else {
                    self.ws.selected_yellow_left_member = clamped;
                }
            }
            _ => return,
        }
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    pub(crate) fn set_member_decision(
        &mut self,
        midx: usize,
        dec: Decision,
        cx: &mut Context<Self>,
    ) {
        let res = match self.active_tab {
            NavTab::Green => self.ws.set_member_decision(midx, dec),
            NavTab::Yellow => self.ws.set_yellow_member_decision(midx, dec),
            _ => return,
        };
        match res {
            Ok(()) => {
                self.clear_error();
                self.refresh_cached_counts();
            }
            Err(msg) => self.set_error(msg),
        }
        cx.notify();
    }

    pub(crate) fn toggle_reviewed(&mut self, cx: &mut Context<Self>) {
        let res = match self.active_tab {
            NavTab::Green => self.ws.toggle_active_green_reviewed(),
            NavTab::Yellow => self.ws.toggle_active_yellow_reviewed(),
            _ => Ok(false),
        };
        match res {
            Ok(true) => {
                self.clear_error();
                cx.notify();
            }
            Ok(false) => {}
            Err(msg) => {
                self.set_error(msg);
                cx.notify();
            }
        }
    }

    fn auto_select_best(&mut self, cx: &mut Context<Self>) {
        match self.ws.auto_select_best() {
            Ok(count) => {
                self.clear_error();
                self.refresh_cached_counts();
                self.status_text = if self.ws.lang == Lang::PtBr {
                    format!(
                        "Seleção automática aplicada: {count} cópia(s) marcada(s) para descarte (melhor qualidade mantida)."
                    )
                } else {
                    format!(
                        "Auto-selection applied: {count} copy/copies marked for disposal (best quality kept)."
                    )
                };
            }
            Err(e) => self.set_error(e),
        }
        cx.notify();
    }

    fn auto_select_yellow_best(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() || self.active_tab != NavTab::Yellow {
            return;
        }
        let target_cat = self
            .ws
            .yellow_filter
            .unwrap_or(YellowCategory::NearIdentical);
        if target_cat == YellowCategory::Unrelated {
            return;
        }
        let uncached = self.ws.uncached_yellow_category_paths(target_cat);
        let lang = self.ws.lang;
        let labels = i18n::labels(lang);
        let cat_lbl = match target_cat {
            YellowCategory::NearIdentical => labels.badge_near_identical,
            YellowCategory::Variant => labels.badge_variant,
            YellowCategory::Similar => labels.badge_similar,
            YellowCategory::Unrelated => labels.badge_unrelated,
        };
        if uncached.is_empty() {
            match self.ws.apply_yellow_auto_select_best(target_cat) {
                Ok((groups, disc)) => {
                    self.clear_error();
                    self.refresh_cached_counts();
                    self.status_text = if lang == Lang::PtBr {
                        format!(
                            "Auto-seleção aplicada em {cat_lbl}: {disc} cópia(s) marcada(s) em {groups} grupo(s) (maior resolução/tamanho mantido)."
                        )
                    } else {
                        format!(
                            "Auto-selection applied in {cat_lbl}: {disc} copy/copies marked across {groups} group(s) (highest resolution/size kept)."
                        )
                    };
                }
                Err(e) => self.set_error(e),
            }
            cx.notify();
            return;
        }

        self.clear_error();
        self.busy_action = true;
        self.busy_visible = true;
        self.busy_indeterminate = true;
        self.busy_progress = 0.0;
        "...".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            format!(
                "Lendo resolução/tamanho de {} arquivo(s) em {cat_lbl}...",
                uncached.len()
            )
        } else {
            format!(
                "Inspecting resolution/size of {} file(s) in {cat_lbl}...",
                uncached.len()
            )
        };
        cx.notify();

        type MetaRow = (String, Option<u64>, Option<u64>, Option<CopyMetadata>);
        cx.spawn(async move |this, cx| {
            let rows: Vec<MetaRow> = cx
                .background_executor()
                .spawn(async move {
                    uncached
                        .into_iter()
                        .map(|mp| {
                            let mt = workspace::file_mtime_secs(&mp);
                            let sz = std::fs::metadata(&mp).ok().map(|m| m.len());
                            let cm = header::inspect_file_metadata(&mp);
                            (path_key(&mp), mt, sz, cm)
                        })
                        .collect()
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_action = false;
                view.busy_visible = false;
                for (k, mt, sz, cm) in rows {
                    view.ws.mtime_cache.insert(k.clone(), mt);
                    view.ws.file_size_cache.insert(k.clone(), sz);
                    view.ws.metadata_cache.insert(k, cm);
                }
                match view.ws.apply_yellow_auto_select_best(target_cat) {
                    Ok((groups, disc)) => {
                        view.clear_error();
                        view.refresh_cached_counts();
                        view.refresh_active_flat();
                        view.render_zoomed_from_cache();
                        view.status_text = if lang == Lang::PtBr {
                            format!(
                                "Auto-seleção aplicada em {cat_lbl}: {disc} cópia(s) marcada(s) em {groups} grupo(s) (maior resolução/tamanho mantido)."
                            )
                        } else {
                            format!(
                                "Auto-selection applied in {cat_lbl}: {disc} copy/copies marked across {groups} group(s) (highest resolution/size kept)."
                            )
                        };
                    }
                    Err(e) => view.set_error(e),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn clear_active_selection(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let lang = self.ws.lang;
        let res = match self.active_tab {
            NavTab::Green => self.ws.clear_green_decisions(),
            NavTab::Yellow => self.ws.clear_yellow_decisions(self.ws.yellow_filter),
            _ => return,
        };
        match res {
            Ok(cleared) => {
                self.clear_error();
                self.refresh_cached_counts();
                self.status_text = if lang == Lang::PtBr {
                    format!("Seleção limpa ({cleared} marcação(ões) removida(s)).")
                } else {
                    format!("Selection cleared ({cleared} mark(s) removed).")
                };
            }
            Err(e) => self.set_error(e),
        }
        cx.notify();
    }

    fn execute_action(&mut self, action: ActionKind, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let plan_res = if self.active_tab == NavTab::Yellow {
            self.ws.prepare_yellow_action_plan(action)
        } else {
            self.ws.prepare_action_plan(action)
        };
        let plan = match plan_res {
            Ok(p) => p,
            Err(msg) => {
                self.set_error(msg);
                cx.notify();
                return;
            }
        };
        let manifest_dir = self.ws.manifests_dir();
        let lang = self.ws.lang;
        self.clear_error();
        self.busy_action = true;
        self.busy_visible = true;
        self.busy_indeterminate = true;
        self.busy_progress = 0.0;
        "...".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            format!("Aplicando lote ({} arquivo(s))...", plan.items.len())
        } else {
            format!("Applying batch ({} file(s))...", plan.items.len())
        };
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    actions::execute_plan(&RealActionBackend, &plan, Some(&manifest_dir))
                        .map_err(|e| format!("Pre-flight failed: {e}"))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_action = false;
                view.busy_visible = false;
                match res {
                    Ok(outcome) => {
                        let persist_warn = view.ws.apply_action_outcome(&outcome).err();
                        view.refresh_cached_counts();
                        view.refresh_active_flat();
                        let summary_msg = if lang == Lang::PtBr {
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
                        };
                        if let Some(w) = persist_warn {
                            view.set_error(format!("{summary_msg} ({w})"));
                        } else if outcome.summary.failed > 0 || outcome.summary.aborted_survivor > 0
                        {
                            view.set_error(summary_msg);
                        } else {
                            view.clear_error();
                            view.status_text = summary_msg;
                        }
                    }
                    Err(msg) => {
                        view.status_text = if lang == Lang::PtBr {
                            "Revisão por IA falhou — verifique Opções → Revisão local por IA / VLM."
                                .to_owned()
                        } else {
                            "AI review failed — check Settings → Local AI / VLM review.".to_owned()
                        };
                        view.set_error(msg);
                    }
                }
                view.schedule_comparer_refresh(cx);
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn select_folder_pair(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.ws.select_folder_pair(idx) {
            self.folder_scroll
                .scroll_to_item(idx, ScrollStrategy::Nearest);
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
        match self.ws.apply_folder_rule() {
            Ok(applied) => {
                self.clear_error();
                self.refresh_cached_counts();
                self.status_text = if lang == Lang::PtBr {
                    format!(
                        "Regra por pasta aplicada: {applied} arquivo(s) marcado(s) para descarte na aba Iguais."
                    )
                } else {
                    format!(
                        "Folder rule applied: {applied} file(s) marked for disposal in the Identical tab."
                    )
                };
            }
            Err(e) => self.set_error(e),
        }
        cx.notify();
    }

    pub(crate) fn undo_batch(&mut self, batch_id: &str, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let mpath = match self.ws.batch_manifest_path(batch_id) {
            Ok(p) => p,
            Err(e) => {
                self.set_error(format!("Undo error: {e}"));
                cx.notify();
                return;
            }
        };
        let lang = self.ws.lang;
        let bid = batch_id.to_owned();
        self.clear_error();
        self.busy_action = true;
        self.busy_visible = true;
        self.busy_indeterminate = true;
        self.busy_progress = 0.0;
        "...".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            format!("Desfazendo lote {bid}...")
        } else {
            format!("Undoing batch {bid}...")
        };
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let manifest = actions::read_manifest(&mpath).map_err(|e| e.to_string())?;
                    let undo = actions::undo_manifest(&RealActionBackend, &manifest);
                    let mut restored_keys = Vec::new();
                    if undo.restored > 0 {
                        for e in &manifest.entries {
                            if e.status == EntryStatus::Moved
                                && RealActionBackend
                                    .verify_file_hash(&e.src)
                                    .ok()
                                    .flatten()
                                    .is_some()
                            {
                                restored_keys.push(path_key(&e.src));
                            }
                        }
                    }
                    Ok::<_, String>((undo, restored_keys))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_action = false;
                view.busy_visible = false;
                match res {
                    Ok((undo, restored_keys)) => {
                        let persist_warn = view
                            .ws
                            .apply_undo_outcome(&bid, &undo, &restored_keys)
                            .err();
                        view.refresh_cached_counts();
                        view.refresh_active_flat();
                        let summary_msg = if lang == Lang::PtBr {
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
                        };
                        if let Some(w) = persist_warn {
                            view.set_error(format!("{summary_msg} ({w})"));
                        } else if undo.failed > 0 {
                            view.set_error(summary_msg);
                        } else {
                            view.clear_error();
                            view.status_text = summary_msg;
                        }
                    }
                    Err(e) => view.set_error(format!("Undo error: {e}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn clear_cache(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let lang = self.ws.lang;
        let cache_path = self.ws.cache_path.clone();
        self.clear_error();
        self.ws.reset_memory_caches();
        self.left_img = None;
        self.right_img = None;
        self.diff_img = None;
        self.busy_action = true;
        self.busy_visible = true;
        self.busy_indeterminate = true;
        self.busy_progress = 0.0;
        "...".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            "Limpando cache SQLite...".into()
        } else {
            "Clearing SQLite cache...".into()
        };
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let cleared = workspace::clear_cache_at(&cache_path)?;
                    let stats = workspace::inspect_cache_stats_at(&cache_path);
                    Ok::<_, String>((cleared, stats))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_action = false;
                view.busy_visible = false;
                match res {
                    Ok(((files, features), stats)) => {
                        view.cache_stats = stats;
                        view.clear_error();
                        view.status_text = if lang == Lang::PtBr {
                            format!(
                                "Cache limpo: {files} arquivo(s) e {features} registro(s) de features removidos."
                            )
                        } else {
                            format!(
                                "Cache cleared: removed {files} file row(s) and {features} feature row(s)."
                            )
                        };
                    }
                    Err(e) => view.set_error(e),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn apply_update_check_result(
        &mut self,
        res: Result<crate::update::UpdateCheck, String>,
        cx: &mut Context<Self>,
    ) {
        self.update_busy = false;
        match res {
            Ok(check) => {
                self.available_update = match &check {
                    crate::update::UpdateCheck::Available { release, .. } => Some(release.clone()),
                    crate::update::UpdateCheck::UpToDate { .. } => None,
                };
                let msg = crate::update::format_check_status(&check, self.ws.lang);
                self.last_update_check = Some(check);
                self.update_status.clone_from(&msg);
                self.status_text = msg;
                self.clear_error();
            }
            Err(e) => {
                let msg = if self.ws.lang == Lang::PtBr {
                    format!("Falha ao verificar atualizações: {e}")
                } else {
                    format!("Update check failed: {e}")
                };
                self.update_status.clone_from(&msg);
                self.set_error(msg);
            }
        }
        cx.notify();
    }

    pub(crate) fn check_updates(&mut self, cx: &mut Context<Self>) {
        if self.update_busy {
            return;
        }
        self.update_busy = true;
        self.clear_error();
        let checking = if self.ws.lang == Lang::PtBr {
            format!(
                "Consultando GitHub Releases (versão atual: v{})...",
                crate::update::CURRENT_VERSION
            )
        } else {
            format!(
                "Checking GitHub Releases (current: v{})...",
                crate::update::CURRENT_VERSION
            )
        };
        self.update_status.clone_from(&checking);
        self.status_text = checking;
        cx.notify();

        let (tx, rx) = crossbeam_channel::bounded(1);
        std::thread::spawn(move || {
            let res = crate::update::check_latest_release(crate::update::CURRENT_VERSION);
            let _ = tx.send(res);
        });

        cx.spawn(async move |this, cx| {
            let res = loop {
                match rx.try_recv() {
                    Ok(r) => break r,
                    Err(crossbeam_channel::TryRecvError::Empty) => {
                        cx.background_executor()
                            .timer(Duration::from_millis(50))
                            .await;
                    }
                    Err(crossbeam_channel::TryRecvError::Disconnected) => {
                        break Err("update check worker stopped unexpectedly".to_owned());
                    }
                }
            };
            let _ = this.update(cx, |view, cx| {
                view.apply_update_check_result(res, cx);
            });
        })
        .detach();
    }

    pub(crate) fn install_available_update(&mut self, cx: &mut Context<Self>) {
        if self.update_busy || self.busy_visible {
            return;
        }
        let Some(release) = self.available_update.clone() else {
            return;
        };
        let Some(install_dir) = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
        else {
            self.set_error("Cannot determine mediadiff executable directory.".to_owned());
            cx.notify();
            return;
        };
        if let Err(e) = crate::update::validate_install_dir(&install_dir) {
            self.update_status.clone_from(&e);
            self.set_error(e);
            cx.notify();
            return;
        }

        self.update_busy = true;
        self.clear_error();
        let msg = if self.ws.lang == Lang::PtBr {
            format!(
                "Baixando v{} e validando SHA-256 (pode levar alguns segundos)...",
                release.version
            )
        } else {
            format!(
                "Downloading v{} and verifying SHA-256 (this may take a few seconds)...",
                release.version
            )
        };
        self.update_status.clone_from(&msg);
        self.status_text = msg;
        cx.notify();

        let (tx, rx) = crossbeam_channel::bounded(1);
        std::thread::spawn(move || {
            let res = crate::update::download_and_stage(&release);
            let _ = tx.send(res);
        });

        cx.spawn(async move |this, cx| {
            let res = loop {
                match rx.try_recv() {
                    Ok(r) => break r,
                    Err(crossbeam_channel::TryRecvError::Empty) => {
                        cx.background_executor()
                            .timer(Duration::from_millis(80))
                            .await;
                    }
                    Err(crossbeam_channel::TryRecvError::Disconnected) => {
                        break Err("update download worker stopped unexpectedly".to_owned());
                    }
                }
            };
            let should_quit = this
                .update(cx, |view, cx| match res {
                    Ok(staged) => {
                        if let Ok(mut guard) = view.managed_llama.lock()
                            && let Some(mut srv) = guard.take()
                        {
                            srv.stop();
                        }
                        match crate::update::spawn_detached_apply(&staged, &install_dir, true) {
                            Ok(()) => {
                                view.update_status = if view.ws.lang == Lang::PtBr {
                                    format!("Aplicando v{} e reiniciando...", staged.version)
                                } else {
                                    format!("Applying v{} and restarting...", staged.version)
                                };
                                cx.notify();
                                true
                            }
                            Err(e) => {
                                view.update_busy = false;
                                view.update_status.clone_from(&e);
                                view.set_error(e);
                                cx.notify();
                                false
                            }
                        }
                    }
                    Err(e) => {
                        view.update_busy = false;
                        let msg = if view.ws.lang == Lang::PtBr {
                            format!("Falha ao baixar/verificar atualização: {e}")
                        } else {
                            format!("Update download/verification failed: {e}")
                        };
                        view.update_status.clone_from(&msg);
                        view.set_error(msg);
                        cx.notify();
                        false
                    }
                })
                .unwrap_or(false);
            if should_quit {
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
    }

    pub(crate) fn open_github(&mut self, cx: &mut Context<Self>) {
        if let Err(e) = open_external_url(GITHUB_REPO_URL) {
            self.set_error(format!("Error: {e}"));
            cx.notify();
        }
    }

    pub(crate) fn open_releases(&mut self, cx: &mut Context<Self>) {
        if let Err(e) = open_external_url(GITHUB_RELEASES_URL) {
            self.set_error(format!("Error: {e}"));
            cx.notify();
        }
    }

    pub(crate) fn set_ai_setup_backend(
        &mut self,
        backend: crate::ai_setup::LlamaBackend,
        cx: &mut Context<Self>,
    ) {
        if self.ai_setup_busy {
            return;
        }
        self.ai_setup_backend = backend;
        cx.notify();
    }

    pub(crate) fn open_vlm_folder(&mut self, cx: &mut Context<Self>) {
        let target = self
            .ai_status
            .as_ref()
            .and_then(|s| s.local_bundle.as_ref())
            .and_then(|b| b.model_path.parent().and_then(Path::parent))
            .map(Path::to_path_buf)
            .or_else(|| crate::ai_setup::default_vlm_dir().ok());
        let Some(dir) = target else {
            self.set_error("Cannot resolve %LOCALAPPDATA%\\mediadiff\\vlm.".to_owned());
            cx.notify();
            return;
        };
        if let Err(e) = crate::ai_setup::open_vlm_folder(&dir) {
            self.set_error(e);
            cx.notify();
        }
    }

    pub(crate) fn cancel_ai_quick_setup(&mut self, cx: &mut Context<Self>) {
        if let Some(flag) = &self.ai_setup_cancel {
            flag.store(true, Ordering::Relaxed);
            self.ai_setup_status = if self.ws.lang == Lang::PtBr {
                "Cancelando download...".to_owned()
            } else {
                "Cancelling download...".to_owned()
            };
            cx.notify();
        }
    }

    pub(crate) fn start_ai_quick_setup(&mut self, cx: &mut Context<Self>) {
        if self.ai_setup_busy || self.busy_active() {
            return;
        }
        let vlm_dir = match crate::ai_setup::default_vlm_dir() {
            Ok(d) => d,
            Err(e) => {
                self.set_error(e);
                cx.notify();
                return;
            }
        };
        // Stop any running managed llama-server first so DLLs/files are not locked.
        if let Ok(mut guard) = self.managed_llama.lock()
            && let Some(mut srv) = guard.take()
        {
            srv.stop();
        }

        let lang = self.ws.lang;
        let opts = crate::ai_setup::QuickSetupOptions {
            vlm_dir,
            backend: self.ai_setup_backend,
            lang,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.ai_setup_cancel = Some(Arc::clone(&cancel));
        self.ai_setup_busy = true;
        self.ai_setup_indeterminate = true;
        self.ai_setup_progress = 0.0;
        self.clear_error();
        self.ai_setup_status = if lang == Lang::PtBr {
            "Iniciando configuração rápida do VLM local...".to_owned()
        } else {
            "Starting local VLM Quick Setup...".to_owned()
        };
        self.status_text.clone_from(&self.ai_setup_status);
        cx.notify();

        let prog_shared: Arc<Mutex<Option<crate::ai_setup::SetupProgress>>> =
            Arc::new(Mutex::new(None));
        let prog_writer = Arc::clone(&prog_shared);
        let (tx, rx) = crossbeam_channel::bounded(1);
        std::thread::spawn(move || {
            let res = crate::ai_setup::run_quick_setup(&opts, &cancel, |p| {
                if let Ok(mut g) = prog_writer.lock() {
                    *g = Some(p);
                }
            });
            let _ = tx.send(res);
        });

        cx.spawn(async move |this, cx| {
            let res = loop {
                if let Ok(Some(p)) = prog_shared.lock().map(|g| g.clone()) {
                    let _ = this.update(cx, |view, cx| {
                        if p.total_bytes > 0 {
                            let step_base = (p.step_index.saturating_sub(1)) as f32
                                / p.total_steps.max(1) as f32;
                            let step_frac = (p.downloaded_bytes as f32 / p.total_bytes as f32)
                                .clamp(0.0, 1.0)
                                / p.total_steps.max(1) as f32;
                            view.ai_setup_indeterminate = false;
                            view.ai_setup_progress = (step_base + step_frac).clamp(0.0, 1.0);
                        } else {
                            view.ai_setup_indeterminate = true;
                        }
                        view.ai_setup_status.clone_from(&p.message);
                        view.status_text = p.message;
                        cx.notify();
                    });
                }
                match rx.try_recv() {
                    Ok(r) => break r,
                    Err(crossbeam_channel::TryRecvError::Empty) => {
                        cx.background_executor()
                            .timer(Duration::from_millis(250))
                            .await;
                    }
                    Err(crossbeam_channel::TryRecvError::Disconnected) => {
                        break Err("VLM setup worker stopped unexpectedly".to_owned());
                    }
                }
            };
            let _ = this.update(cx, |view, cx| {
                view.ai_setup_busy = false;
                view.ai_setup_cancel = None;
                view.ai_setup_indeterminate = false;
                match res {
                    Ok(out) => {
                        view.ai_setup_progress = 1.0;
                        // Several models may share the folder: remember the one just installed.
                        view.ai_config.llama_server_bin = Some(out.server_bin.clone());
                        view.ai_config.model_path = Some(out.model_path.clone());
                        view.ai_config.mmproj_path = Some(out.mmproj_path.clone());
                        view.ai_config.model.clear();
                        let _ = crate::ai::save_config(
                            &crate::ai::default_config_path(),
                            &view.ai_config,
                        );
                        let model_name = out
                            .model_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("VLM");
                        let msg = if view.ws.lang == Lang::PtBr {
                            format!(
                                "VLM local pronto em {} ({model_name}). Clique em Iniciar VLM local ou Revisar com IA.",
                                out.vlm_dir.display()
                            )
                        } else {
                            format!(
                                "Local VLM ready in {} ({model_name}). Click Start local VLM or AI review.",
                                out.vlm_dir.display()
                            )
                        };
                        view.ai_setup_status.clone_from(&msg);
                        view.status_text = msg;
                        view.clear_error();
                        view.refresh_ai_status_async(cx);
                    }
                    Err(e) => {
                        view.ai_setup_status.clone_from(&e);
                        view.set_error(e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn set_compare_mode(&mut self, mode: CompareMode, cx: &mut Context<Self>) {
        if !matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            return;
        }
        self.ws.compare_mode = mode;
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    pub(crate) fn toggle_blink(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            return;
        }
        self.ws.compare_mode = match self.ws.compare_mode {
            CompareMode::BlinkA => CompareMode::BlinkB,
            _ => CompareMode::BlinkA,
        };
        self.schedule_comparer_refresh(cx);
        cx.notify();
    }

    pub(crate) fn toggle_diff_map(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            return;
        }
        let next = if self.ws.compare_mode == CompareMode::DiffMap {
            CompareMode::SideBySide
        } else {
            CompareMode::DiffMap
        };
        self.set_compare_mode(next, cx);
    }

    pub(crate) fn zoom_in(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            return;
        }
        self.ws.zoom.zoom_in();
        cx.notify();
    }

    pub(crate) fn zoom_out(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            return;
        }
        self.ws.zoom.zoom_out();
        cx.notify();
    }

    pub(crate) fn zoom_reset(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            return;
        }
        self.ws.zoom.reset();
        cx.notify();
    }

    pub(crate) fn pan_by(&mut self, dx: f32, dy: f32, cx: &mut Context<Self>) {
        if !matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            return;
        }
        self.ws.zoom.pan(dx, dy);
        cx.notify();
    }

    pub(crate) fn check_crop_active_alert(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() || self.active_tab != NavTab::Yellow {
            return;
        }
        let Some((alert_id, rep_a, rep_b, orient)) = self.ws.active_yellow_crop_pair() else {
            return;
        };
        let cached_a = self.ws.lru.get_cached(&rep_a);
        let cached_b = self.ws.lru.get_cached(&rep_b);
        let lang = self.ws.lang;
        self.busy_action = true;
        self.busy_visible = true;
        self.busy_indeterminate = true;
        self.busy_progress = 0.0;
        "...".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            "Verificando recorte (FFT/NCC)...".into()
        } else {
            "Checking crop (FFT/NCC)...".into()
        };
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let img_a = cached_a
                        .or_else(|| cmp::load_preview_from_disk(&rep_a))
                        .ok_or_else(|| "could not load alert images".to_owned())?;
                    let img_b = cached_b
                        .or_else(|| cmp::load_preview_from_disk(&rep_b))
                        .ok_or_else(|| "could not load alert images".to_owned())?;
                    let b_rot = verify::orient_rgba(&img_b, orient);
                    let a_larger = u64::from(img_a.width) * u64::from(img_a.height)
                        >= u64::from(b_rot.width) * u64::from(b_rot.height);
                    let crop = verify::register_crop(&img_a, &b_rot, true, a_larger);
                    Ok::<_, String>((alert_id, rep_a, rep_b, img_a, img_b, crop))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_action = false;
                view.busy_visible = false;
                match res {
                    Ok((alert_id, rep_a, rep_b, img_a, img_b, Some(cm))) => {
                        view.ws.lru.insert(&rep_a, img_a);
                        view.ws.lru.insert(&rep_b, img_b);
                        let is_still_selected = view
                            .ws
                            .active_yellow_crop_pair()
                            .is_some_and(|(cur_id, _, _, _)| cur_id == alert_id);
                        if is_still_selected {
                            if let Err(e) = view.ws.record_alert_crop(alert_id, cm) {
                                view.set_error(format!("Check crop: {e}"));
                            } else {
                                view.clear_error();
                                view.status_text = if lang == Lang::PtBr {
                                    format!(
                                        "Recorte detectado: NCC={:.3}, cobertura={:.0}%, caixa ({}, {}, {}x{}).",
                                        cm.ncc,
                                        cm.cover * 100.0,
                                        cm.bbox.0,
                                        cm.bbox.1,
                                        cm.bbox.2,
                                        cm.bbox.3
                                    )
                                } else {
                                    format!(
                                        "Crop detected: NCC={:.3}, coverage={:.0}%, box ({}, {}, {}x{}).",
                                        cm.ncc,
                                        cm.cover * 100.0,
                                        cm.bbox.0,
                                        cm.bbox.1,
                                        cm.bbox.2,
                                        cm.bbox.3
                                    )
                                };
                            }
                            view.render_zoomed_from_cache();
                        }
                    }
                    Ok((_, rep_a, rep_b, img_a, img_b, None)) => {
                        view.ws.lru.insert(&rep_a, img_a);
                        view.ws.lru.insert(&rep_b, img_b);
                        view.clear_error();
                        view.status_text = if lang == Lang::PtBr {
                            "Nenhum recorte confirmado pela correlação 2D FFT/NCC.".into()
                        } else {
                            "No crop match confirmed by 2D FFT/NCC registration.".into()
                        };
                    }
                    Err(e) => view.set_error(format!("Check crop: {e}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn open_session_dialog(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        self.dialog_open = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .add_filter("mediadiff session", &["sqlite", "db"])
                        .pick_file()
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.dialog_open = false;
                if let Some(path) = picked {
                    view.start_session_load(path, cx);
                } else {
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn pick_scan_folder_dialog(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        self.dialog_open = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { rfd::FileDialog::new().pick_folder() })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.dialog_open = false;
                if let Some(folder) = picked {
                    view.start_folder_scan(&folder, cx);
                } else {
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn pick_move_dest_dialog(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        self.dialog_open = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { rfd::FileDialog::new().pick_folder() })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.dialog_open = false;
                if let Some(dest) = picked {
                    view.execute_action(ActionKind::MoveTo { dest_root: dest }, cx);
                } else {
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn cancel_scan(&mut self, cx: &mut Context<Self>) {
        if let Some(flag) = &self.ws.scan_cancel {
            flag.store(true, Ordering::Relaxed);
            self.status_text = if self.ws.lang == Lang::PtBr {
                "Cancelando varredura...".into()
            } else {
                "Cancelling scan...".into()
            };
            cx.notify();
            return;
        }
        if let Some(flag) = &self.ai_cancel {
            flag.store(true, Ordering::Relaxed);
            self.status_text = if self.ws.lang == Lang::PtBr {
                "Cancelando revisão com IA (vereditos concluídos ficam salvos)...".into()
            } else {
                "Cancelling AI review (completed verdicts stay saved)...".into()
            };
            cx.notify();
        }
    }

    pub(crate) fn refresh_ai_status_async(&mut self, cx: &mut Context<Self>) {
        let cfg = self.ai_config.clone();
        cx.spawn(async move |this, cx| {
            let status = cx
                .background_executor()
                .spawn(async move { crate::ai::probe_server(&cfg) })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.ai_status = Some(status);
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn test_ai_connection(&mut self, cx: &mut Context<Self>) {
        let cfg = self.ai_config.clone();
        let lang = self.ws.lang;
        self.status_text = if lang == Lang::PtBr {
            format!("Testando conexão com {}...", cfg.endpoint)
        } else {
            format!("Testing connection to {}...", cfg.endpoint)
        };
        cx.notify();
        cx.spawn(async move |this, cx| {
            let status = cx
                .background_executor()
                .spawn(async move { crate::ai::probe_server(&cfg) })
                .await;
            let _ = this.update(cx, |view, cx| {
                if status.reachable {
                    view.clear_error();
                    let m = status.active_model.as_deref().unwrap_or("local VLM");
                    view.status_text = if lang == Lang::PtBr {
                        format!("Servidor IA conectado ({m} em {}).", status.endpoint)
                    } else {
                        format!("AI server connected ({m} at {}).", status.endpoint)
                    };
                } else {
                    view.status_text = if lang == Lang::PtBr {
                        format!(
                            "Servidor IA offline em {} ({}).",
                            status.endpoint, status.detail
                        )
                    } else {
                        format!(
                            "AI server offline at {} ({}).",
                            status.endpoint, status.detail
                        )
                    };
                }
                view.ai_status = Some(status);
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn set_ai_endpoint_preset(&mut self, endpoint: &str, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        endpoint.clone_into(&mut self.ai_config.endpoint);
        self.ai_config.model.clear();
        let _ = crate::ai::save_config(&crate::ai::default_config_path(), &self.ai_config);
        self.test_ai_connection(cx);
    }

    pub(crate) fn toggle_local_vlm(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let running = self.managed_llama.lock().is_ok_and(|g| g.is_some());
        let lang = self.ws.lang;
        if running {
            let handle = Arc::clone(&self.managed_llama);
            self.busy_action = true;
            self.status_text = if lang == Lang::PtBr {
                "Parando servidor VLM local...".into()
            } else {
                "Stopping local VLM server...".into()
            };
            cx.notify();
            cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .spawn(async move {
                        if let Ok(mut g) = handle.lock() {
                            let _ = g.take();
                        }
                    })
                    .await;
                let _ = this.update(cx, |view, cx| {
                    view.busy_action = false;
                    view.status_text = if lang == Lang::PtBr {
                        "Servidor VLM local parado.".into()
                    } else {
                        "Local VLM server stopped.".into()
                    };
                    view.refresh_ai_status_async(cx);
                    cx.notify();
                });
            })
            .detach();
            return;
        }

        let Some(bundle) = crate::ai::discover_local_vlm(&self.ai_config) else {
            self.set_error(if lang == Lang::PtBr {
                "Pacote llama-server.exe + GGUF + mmproj não encontrado em vlm\\.".into()
            } else {
                "Local llama-server.exe + GGUF + mmproj bundle not found in vlm\\.".into()
            });
            cx.notify();
            return;
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.ai_cancel = Some(Arc::clone(&cancel));
        self.busy_visible = true;
        self.busy_indeterminate = true;
        "...".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            "Iniciando VLM local na GPU (pode levar ~8–15 s)...".into()
        } else {
            "Starting local VLM on GPU (~8–15 s)...".into()
        };
        cx.notify();

        let handle = Arc::clone(&self.managed_llama);
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let srv = crate::ai::ManagedLlamaServer::start(&bundle, 18088, &cancel)
                        .map_err(|e| e.to_string())?;
                    let ep = srv.endpoint().to_owned();
                    let model = srv.model_name().to_owned();
                    if let Ok(mut g) = handle.lock() {
                        *g = Some(srv);
                    }
                    Ok::<_, String>((ep, model))
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.ai_cancel = None;
                view.busy_visible = false;
                match res {
                    Ok((ep, model)) => {
                        view.clear_error();
                        view.ai_config.endpoint = ep;
                        view.ai_config.model.clear();
                        let _ = crate::ai::save_config(
                            &crate::ai::default_config_path(),
                            &view.ai_config,
                        );
                        view.status_text = if lang == Lang::PtBr {
                            format!("VLM local pronto na GPU ({model}).")
                        } else {
                            format!("Local VLM ready on GPU ({model}).")
                        };
                    }
                    Err(msg) => {
                        view.status_text = if lang == Lang::PtBr {
                            "Revisão por IA falhou — verifique Opções → Revisão local por IA / VLM."
                                .to_owned()
                        } else {
                            "AI review failed — check Settings → Local AI / VLM review.".to_owned()
                        };
                        view.set_error(msg);
                    }
                }
                view.refresh_ai_status_async(cx);
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn start_ai_review_yellow(&mut self, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let target_cat = match self.ws.yellow_filter {
            Some(YellowCategory::Unrelated) | None => YellowCategory::Similar,
            Some(c) => c,
        };
        let targets = self.ws.collect_ai_review_targets(target_cat);
        let lang = self.ws.lang;
        if targets.is_empty() {
            self.status_text = if lang == Lang::PtBr {
                "Todos os alertas vivos desta categoria já foram revisados pela IA.".into()
            } else {
                "All live alerts in this category have already been reviewed by AI.".into()
            };
            cx.notify();
            return;
        }

        self.clear_error();
        let total = targets.len();
        let ids: Arc<HashSet<u64>> = Arc::new(targets.iter().map(|t| t.0).collect());
        let ids_done = Arc::clone(&ids);
        let cancel = Arc::new(AtomicBool::new(false));
        self.ai_cancel = Some(Arc::clone(&cancel));
        self.busy_visible = true;
        self.busy_indeterminate = true;
        self.busy_progress = 0.0;
        "0%".clone_into(&mut self.busy_percent);
        self.status_text = if lang == Lang::PtBr {
            format!("Preparando revisão IA de {total} pares...")
        } else {
            format!("Preparing AI review of {total} pairs...")
        };
        cx.notify();

        let cfg_init = self.ai_config.clone();
        let cache_path = self.ws.cache_path.clone();
        let managed_handle = Arc::clone(&self.managed_llama);
        let (tx, rx) = crossbeam_channel::unbounded::<(u64, crate::ai::AiVerdict)>();
        let rx_done = rx.clone();
        let prog_state: Arc<Mutex<(usize, usize, String)>> = Arc::new(Mutex::new((
            0,
            total,
            if lang == Lang::PtBr {
                "Conectando ao servidor VLM local...".into()
            } else {
                "Connecting to local VLM server...".into()
            },
        )));
        let done_flag = Arc::new(AtomicBool::new(false));
        let prog_poll = Arc::clone(&prog_state);
        let done_poll = Arc::clone(&done_flag);
        let cancel_bg = Arc::clone(&cancel);

        // UI poll loop: drains newly finished verdicts into workspace + SQLite session smoothly.
        cx.spawn(async move |this, cx| {
            // Grouping takes seconds on a very large session, so the lists follow in a small part of
            // the time only. The task below brings them up to date at the end.
            let mut any_cat_change = false;
            let mut next_regroup = Instant::now();
            while !done_poll.load(Ordering::Relaxed) {
                cx.background_executor()
                    .timer(Duration::from_millis(250))
                    .await;
                // The task below takes what is left and writes the summary.
                if done_poll.load(Ordering::Relaxed) {
                    break;
                }
                let mut batch = Vec::new();
                while let Ok(item) = rx.try_recv() {
                    batch.push(item);
                }
                let (done_n, tot_n, note) = prog_poll
                    .lock()
                    .map_or((0, total, String::new()), |g| g.clone());
                let _ = this.update(cx, |view, cx| {
                    for (aid, verdict) in &batch {
                        if let Ok(changed) = view.ws.apply_ai_verdict(*aid, verdict) {
                            any_cat_change |= changed;
                        }
                    }
                    let started = Instant::now();
                    if any_cat_change && started >= next_regroup {
                        any_cat_change = false;
                        view.ws.rebuild_yellow_groups_preserving_decisions();
                        // A pair may change queue, and the pending count is per queue.
                        view.refresh_cached_counts();
                        view.refresh_active_flat();
                        next_regroup = Instant::now() + started.elapsed() * 20;
                    }
                    if tot_n > 0 && done_n > 0 {
                        let frac = (done_n as f32 / tot_n as f32).clamp(0.0, 1.0);
                        view.busy_indeterminate = false;
                        view.busy_progress = frac;
                        view.busy_percent = format!("{:.0}%", frac * 100.0);
                    }
                    if !note.is_empty() {
                        view.status_text = note;
                    } else if done_n > 0 {
                        let [ignored_n, ..] = view.ws.ai_outcome_counts(&ids);
                        view.status_text = if lang == Lang::PtBr {
                            format!("IA: {done_n}/{tot_n} pares ({ignored_n} ignorados)...")
                        } else {
                            format!("AI: {done_n}/{tot_n} pairs ({ignored_n} ignored)...")
                        };
                    }
                    cx.notify();
                });
            }
        })
        .detach();

        cx.spawn(async move |this, cx| {
            let res: Result<(usize, usize, bool), String> = cx
                .background_executor()
                .spawn(async move {
                    let mut cfg = cfg_init;
                    let mut st = crate::ai::probe_server(&cfg);
                    if !st.reachable
                        && let Some(bundle) = st.local_bundle.clone()
                    {
                        if let Ok(mut g) = prog_state.lock() {
                            g.2 = if lang == Lang::PtBr {
                                "Iniciando VLM local na GPU (~8–15 s)...".into()
                            } else {
                                "Starting local VLM on GPU (~8–15 s)...".into()
                            };
                        }
                        let srv =
                            match crate::ai::ManagedLlamaServer::start(&bundle, 18088, &cancel_bg) {
                                Ok(s) => s,
                                Err(e) => {
                                    done_flag.store(true, Ordering::Relaxed);
                                    return Err(e.to_string());
                                }
                            };
                        srv.endpoint().clone_into(&mut cfg.endpoint);
                        cfg.model.clear();
                        if let Ok(mut g) = managed_handle.lock() {
                            *g = Some(srv);
                        }
                        st = crate::ai::probe_server(&cfg);
                    }
                    if !st.reachable {
                        done_flag.store(true, Ordering::Relaxed);
                        return Err(if lang == Lang::PtBr {
                            format!(
                                "Servidor IA inacessível em {}. Use Opções → Configuração rápida (1 clique) ou inicie Ollama/LM Studio.",
                                cfg.endpoint
                            )
                        } else {
                            format!(
                                "AI server unreachable at {}. Use Settings → Quick Setup (1-click local VLM) or start Ollama/LM Studio.",
                                cfg.endpoint
                            )
                        });
                    }
                    if cfg.model.trim().is_empty()
                        && let Some(m) = st.active_model
                    {
                        cfg.model = m;
                    }

                    let mut cache = crate::cache::Cache::open(&cache_path).ok();
                    let lang_code = lang.code();
                    let mut done_n = 0usize;
                    let mut cached_n = 0usize;
                    let mut cancelled = false;

                    for (aid, ha, hb, pa, pb, mode) in targets {
                        if cancel_bg.load(Ordering::Relaxed) {
                            cancelled = true;
                            break;
                        }
                        let verdict = if let Some(c) = cache.as_ref()
                            && !cfg.model.is_empty()
                            && let Ok(Some(hit)) = c.get_ai_verdict(
                                &ha,
                                &hb,
                                &cfg.model,
                                crate::ai::AI_PROMPT_VERSION,
                                lang_code,
                            ) {
                            cached_n += 1;
                            hit
                        } else {
                            match crate::ai::classify_pair(&cfg, &pa, &pb, mode, lang) {
                                Ok(v) => {
                                    if let Some(c) = cache.as_mut() {
                                        let _ = c.put_ai_verdict(&ha, &hb, lang_code, &v);
                                    }
                                    v
                                }
                                Err(e) => {
                                    if cancel_bg.load(Ordering::Relaxed) {
                                        cancelled = true;
                                        break;
                                    }
                                    done_flag.store(true, Ordering::Relaxed);
                                    return Err(e.to_string());
                                }
                            }
                        };
                        done_n += 1;
                        if let Ok(mut g) = prog_state.lock() {
                            g.0 = done_n;
                            g.2.clear();
                        }
                        let _ = tx.send((aid, verdict));
                    }
                    if let Some(c) = cache.as_ref() {
                        let _ = c.checkpoint();
                    }
                    done_flag.store(true, Ordering::Relaxed);
                    Ok((done_n, cached_n, cancelled))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.ai_cancel = None;
                view.busy_visible = false;
                // Verdicts the poll loop did not take, so that the summary counts every pair.
                while let Ok((aid, verdict)) = rx_done.try_recv() {
                    let _ = view.ws.apply_ai_verdict(aid, &verdict);
                }
                view.ws.rebuild_yellow_groups_preserving_decisions();
                view.refresh_cached_counts();
                view.refresh_active_flat();
                view.schedule_comparer_refresh(cx);
                match res {
                    Ok((done_n, cached_n, cancelled)) => {
                        view.clear_error();
                        let [ignored_n, var_n, sim_n] = view.ws.ai_outcome_counts(&ids_done);
                        view.status_text = if lang == Lang::PtBr {
                            format!(
                                "IA {}: {done_n} pares ({cached_n} do cache) — {ignored_n} ignorado(s), {var_n} variante(s), {sim_n} semelhante(s).",
                                if cancelled { "cancelada" } else { "concluída" }
                            )
                        } else {
                            format!(
                                "AI {}: {done_n} pairs ({cached_n} cached) — {ignored_n} ignored, {var_n} variant(s), {sim_n} similar.",
                                if cancelled { "cancelled" } else { "complete" }
                            )
                        };
                    }
                    Err(msg) => {
                        view.status_text = if lang == Lang::PtBr {
                            "Revisão por IA falhou — verifique Opções → Revisão local por IA / VLM."
                                .to_owned()
                        } else {
                            "AI review failed — check Settings → Local AI / VLM review.".to_owned()
                        };
                        view.set_error(msg);
                    }
                }
                view.refresh_ai_status_async(cx);
                cx.notify();
            });
        })
        .detach();
    }

    fn start_folder_scan(&mut self, folder: &Path, cx: &mut Context<Self>) {
        if self.busy_active() {
            return;
        }
        let cfg = self.ws.build_scan_job_config(folder.to_path_buf());
        if let Err(e) = engine::validate_scan_job(&cfg) {
            self.set_error(format!("Refused: {e}"));
            cx.notify();
            return;
        }
        self.clear_error();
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
                        view.set_error(msg);
                        view.refresh_settings_meta_async(cx);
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

        let load_prog: Arc<Mutex<(f32, &'static str, &'static str)>> = Arc::new(Mutex::new((
            0.15,
            "Abrindo banco SQLite da sessão...",
            "Opening SQLite session database...",
        )));
        let load_done = Arc::new(AtomicBool::new(false));
        let prog_poll = Arc::clone(&load_prog);
        let done_poll = Arc::clone(&load_done);

        cx.spawn(async move |this, cx| {
            while !done_poll.load(Ordering::Relaxed) {
                cx.background_executor()
                    .timer(Duration::from_millis(80))
                    .await;
                if done_poll.load(Ordering::Relaxed) {
                    break;
                }
                let (frac, pt, en) = prog_poll.lock().map_or((0.15, "", ""), |g| *g);
                let msg = if lang == Lang::PtBr { pt } else { en };
                let pct = format!("{:.0}%", (frac * 100.0).clamp(0.0, 100.0));
                let _ = this.update(cx, |view, cx| {
                    view.busy_progress = frac;
                    view.busy_percent = pct;
                    if !msg.is_empty() {
                        msg.clone_into(&mut view.status_text);
                    }
                    cx.notify();
                });
            }
        })
        .detach();

        cx.spawn(async move |this, cx| {
            let load_path = path.clone();
            let prog_cb = Arc::clone(&load_prog);
            let done_cb = Arc::clone(&load_done);
            let result = cx
                .background_executor()
                .spawn(async move {
                    let out = workspace::load_session_snapshot(&load_path, |frac, pt, en| {
                        if let Ok(mut g) = prog_cb.lock() {
                            *g = (frac, pt, en);
                        }
                    })
                    .map(Box::new);
                    done_cb.store(true, Ordering::Relaxed);
                    out
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.ws.loading_session = false;
                view.busy_visible = false;
                let warnings = std::mem::take(&mut view.ws.pending_scan_warnings);
                match result {
                    Ok(data) => match view.ws.apply_loaded_session(*data) {
                        Ok(()) => {
                            view.green_scroll.scroll_to_item(0, ScrollStrategy::Top);
                            view.yellow_scroll.scroll_to_item(0, ScrollStrategy::Top);
                            view.folder_scroll.scroll_to_item(0, ScrollStrategy::Top);
                            view.member_scroll.scroll_to_item(0, ScrollStrategy::Top);
                            view.refresh_cached_counts();
                            view.refresh_active_flat();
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
                            view.clear_error();
                            view.status_text = msg;
                            view.refresh_settings_meta_async(cx);
                            view.schedule_comparer_refresh(cx);
                        }
                        Err(e) => {
                            view.set_error(format!("Error: {e}"));
                        }
                    },
                    Err(e) => {
                        view.set_error(format!("Error: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Re-slices the currently cached preview images under `ws.zoom` and `ws.active_crop`
    /// without re-reading disk. Always assigns `left_img`, `right_img`, and `diff_img` so stale
    /// pixels from a previous selection can never remain visible under new captions.
    fn render_zoomed_from_cache(&mut self) {
        let is_green = match self.active_tab {
            NavTab::Green => true,
            NavTab::Yellow => false,
            _ => return,
        };
        let Some((info, _)) = self.ws.active_pair_info(is_green) else {
            self.left_img = None;
            self.right_img = None;
            self.diff_img = None;
            return;
        };
        self.left_caption = info.left_caption;
        self.right_caption = info.right_caption;
        self.compare_reason = info.reason;

        self.left_img = self.ws.lru.get_cached(&info.left_path).and_then(|a| {
            if !is_green
                && let Some(cm) = self.ws.active_crop
                && cm.a_is_larger
            {
                let boxed = cmp::draw_crop_box(&a, &cm);
                rgba_to_render_image(&boxed)
            } else {
                rgba_to_render_image(&a)
            }
        });
        self.right_img = self.ws.lru.get_cached(&info.right_path).and_then(|b| {
            let mut b_rot = verify::orient_rgba(&b, info.orient);
            if !is_green
                && let Some(cm) = self.ws.active_crop
                && !cm.a_is_larger
            {
                b_rot = cmp::draw_crop_box(&b_rot, &cm);
            }
            rgba_to_render_image(&b_rot)
        });
        self.diff_img = if self.ws.compare_mode == CompareMode::DiffMap {
            let diff_key = (
                path_key(&info.left_path),
                path_key(&info.right_path),
                info.orient,
            );
            self.ws
                .diff_cache
                .as_ref()
                .filter(|(k, _)| *k == diff_key)
                .map(|(_, d)| Arc::clone(d))
                .and_then(|d| rgba_to_render_image(&d))
        } else {
            None
        };
    }

    fn schedule_comparer_refresh(&mut self, cx: &mut Context<Self>) {
        // Always advance `preview_gen` first so any in-flight decode from a prior selection is
        // immediately superseded even when this selection hits cache or is empty.
        let req_id = self.preview_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let is_green = match self.active_tab {
            NavTab::Green => true,
            NavTab::Yellow => false,
            _ => {
                self.preview_loading = false;
                return;
            }
        };
        let Some((info, uncached_meta_paths)) = self.ws.active_pair_info(is_green) else {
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
        let need_images = img_a.is_none() || img_b.is_none() || need_diff;
        let need_meta = !uncached_meta_paths.is_empty();

        self.render_zoomed_from_cache();

        let neighbors: Vec<PathBuf> = self
            .ws
            .collect_neighbor_prefetch(is_green)
            .into_iter()
            .filter(|p| !self.ws.lru.contains(p))
            .collect();

        if !need_images && !need_meta && neighbors.is_empty() {
            self.preview_loading = false;
            return;
        }

        self.preview_loading = need_images;
        let prev_gen = Arc::clone(&self.preview_gen);
        let lp = info.left_path;
        let rp = info.right_path;
        let orient = info.orient;

        cx.spawn(async move |this, cx| {
            // Phase 1: decode active pair (+ diff heatmap if requested) and paint immediately.
            if need_images {
                let prev_gen_1 = Arc::clone(&prev_gen);
                let lp1 = lp.clone();
                let rp1 = rp.clone();
                let active_res = cx
                    .background_executor()
                    .spawn(async move {
                        if prev_gen_1.load(Ordering::Relaxed) != req_id {
                            return None;
                        }
                        let la = img_a.or_else(|| cmp::load_preview_from_disk(&lp1));
                        if prev_gen_1.load(Ordering::Relaxed) != req_id {
                            return None;
                        }
                        let lb = if let Some(b) = img_b {
                            Some(b)
                        } else if path_key(&lp1) == path_key(&rp1) {
                            la.clone()
                        } else {
                            cmp::load_preview_from_disk(&rp1)
                        };
                        if prev_gen_1.load(Ordering::Relaxed) != req_id {
                            return None;
                        }
                        let diff = if need_diff && let (Some(a), Some(b)) = (&la, &lb) {
                            Some(Arc::new(cmp::diff_heatmap(a, b, orient)))
                        } else {
                            None
                        };
                        Some((lp1, rp1, la, lb, diff))
                    })
                    .await;

                if let Some((lp1, rp1, la, lb, diff)) = active_res {
                    let _ = this.update(cx, |view, cx| {
                        if let Some(a) = la {
                            view.ws.lru.insert(&lp1, a);
                        }
                        if let Some(b) = lb {
                            view.ws.lru.insert(&rp1, b);
                        }
                        if let Some(d) = diff {
                            view.ws.diff_cache =
                                Some(((path_key(&lp1), path_key(&rp1), orient), d));
                        }
                        if view.preview_gen.load(Ordering::Relaxed) == req_id {
                            view.preview_loading = false;
                            view.render_zoomed_from_cache();
                            cx.notify();
                        }
                    });
                }
            }

            // Phase 2: inspect EXIF/ICC/XMP metadata and prefetch ±1 neighbor thumbnails.
            if !need_meta && neighbors.is_empty() {
                return;
            }
            type MetaRow = (String, Option<u64>, Option<u64>, Option<CopyMetadata>);
            let bg_res = cx
                .background_executor()
                .spawn(async move {
                    let mut meta_rows: Vec<MetaRow> = Vec::with_capacity(uncached_meta_paths.len());
                    for mp in uncached_meta_paths {
                        if prev_gen.load(Ordering::Relaxed) != req_id {
                            break;
                        }
                        let mt = workspace::file_mtime_secs(&mp);
                        let sz = std::fs::metadata(&mp).ok().map(|m| m.len());
                        let cm = header::inspect_file_metadata(&mp);
                        meta_rows.push((path_key(&mp), mt, sz, cm));
                    }
                    let mut prefetched: Vec<(PathBuf, Arc<RgbaImage>)> = Vec::new();
                    for np in neighbors {
                        if prev_gen.load(Ordering::Relaxed) != req_id {
                            break;
                        }
                        if let Some(img) = cmp::load_preview_from_disk(&np) {
                            prefetched.push((np, img));
                        }
                    }
                    (meta_rows, prefetched)
                })
                .await;

            let (meta_rows, prefetched) = bg_res;
            let _ = this.update(cx, |view, cx| {
                let had_meta = !meta_rows.is_empty();
                for (k, mt, sz, cm) in meta_rows {
                    view.ws.mtime_cache.insert(k.clone(), mt);
                    view.ws.file_size_cache.insert(k.clone(), sz);
                    view.ws.metadata_cache.insert(k, cm);
                }
                for (np, nimg) in prefetched {
                    view.ws.lru.insert(&np, nimg);
                }
                if had_meta && view.preview_gen.load(Ordering::Relaxed) == req_id {
                    view.refresh_cached_counts();
                    view.refresh_active_flat();
                    view.render_zoomed_from_cache();
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn render_sidebar(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let labels = i18n::labels(self.ws.lang);
        let tab = self.active_tab;
        let collapsed = self.sidebar_collapsed;

        let muted_fg = cx.theme().muted_foreground;
        let count = move |n: usize| {
            move |_: &mut Window, _: &mut App| {
                div().text_xs().text_color(muted_fg).child(n.to_string())
            }
        };
        let mut main_menu = SidebarMenu::new().child(
            SidebarMenuItem::new(labels.tab_green)
                .id("nav-green")
                .icon(QueueIcon::Equal)
                .active(tab == NavTab::Green)
                .suffix(count(self.ws.green_groups.len()))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.select_tab(NavTab::Green, cx);
                })),
        );
        let counts = self.ws.yellow_category_counts();
        let open_queue = self.ws.yellow_filter.filter(|_| tab == NavTab::Yellow);
        for (id, label, icon, queue, n) in [
            (
                "nav-near",
                labels.badge_near_identical,
                QueueIcon::EqualApproximately,
                YellowCategory::NearIdentical,
                counts[0],
            ),
            (
                "nav-variant",
                labels.badge_variant,
                QueueIcon::Layers2,
                YellowCategory::Variant,
                counts[1],
            ),
            (
                "nav-similar",
                labels.badge_similar,
                QueueIcon::Images,
                YellowCategory::Similar,
                counts[2],
            ),
            (
                "nav-ignored",
                labels.badge_unrelated,
                QueueIcon::BotOff,
                YellowCategory::Unrelated,
                counts[3],
            ),
        ] {
            let active = open_queue == Some(queue);
            // Only the AI review fills this queue.
            if queue == YellowCategory::Unrelated && n == 0 && !active {
                continue;
            }
            main_menu = main_menu.child(
                SidebarMenuItem::new(label)
                    .id(id)
                    .icon(icon)
                    .active(active)
                    .suffix(count(n))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.open_yellow_queue(queue, cx);
                    })),
            );
        }
        let main_menu = main_menu.child(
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
            .accessibility_label(labels.toggle_sidebar)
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
        let scanning = self.ws.scan_cancel.is_some() || self.ai_cancel.is_some();
        let has_greens = !self.ws.green_groups.is_empty();
        let (pending_files, _) = if self.active_tab == NavTab::Yellow {
            self.cached_yellow_pending
        } else {
            self.cached_pending
        };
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
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.cancel_scan(cx);
                    })),
            );
        }

        if matches!(self.active_tab, NavTab::Green | NavTab::Yellow) {
            left = left.child(div().w(px(1.0)).h(px(20.0)).bg(theme.border));
            if self.active_tab == NavTab::Green {
                left = left.child(
                    Button::new("cmd-auto-best")
                        .small()
                        .label(labels.btn_auto_best)
                        .disabled(busy || !has_greens)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.auto_select_best(cx);
                        })),
                );
            } else {
                let target_cat = self
                    .ws
                    .yellow_filter
                    .unwrap_or(YellowCategory::NearIdentical);
                let cat_counts = self.ws.yellow_category_counts();
                let cat_count = match target_cat {
                    YellowCategory::NearIdentical => cat_counts[0],
                    YellowCategory::Variant => cat_counts[1],
                    YellowCategory::Similar => cat_counts[2],
                    YellowCategory::Unrelated => cat_counts[3],
                };
                let ai_count = if target_cat == YellowCategory::Similar {
                    cat_count + self.ws.borderline_variant_count()
                } else {
                    cat_count
                };
                // The ignored queue has no bulk command: it is only there to be checked.
                if target_cat != YellowCategory::Unrelated {
                    left = left
                        .child(
                            Button::new("cmd-ai-review")
                                .small()
                                .primary()
                                .label(labels.btn_ai_review)
                                .disabled(busy || ai_count == 0)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.start_ai_review_yellow(cx);
                                })),
                        )
                        .child(
                            Button::new("cmd-auto-yellow-best")
                                .small()
                                .label(labels.btn_auto_best)
                                .disabled(busy || cat_count == 0)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.auto_select_yellow_best(cx);
                                })),
                        );
                }
            }
            if pending_files > 0 {
                left = left.child(
                    Button::new("cmd-clear-selection")
                        .small()
                        .label(labels.btn_clear_selection)
                        .disabled(busy)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.clear_active_selection(cx);
                        })),
                );
            }
            left = left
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
    }

    fn render_footer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let labels = i18n::labels(self.ws.lang);
        let theme = cx.theme();
        let (pending_files, pending_bytes) = if self.active_tab == NavTab::Yellow {
            self.cached_yellow_pending
        } else {
            self.cached_pending
        };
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

        let danger_fg = theme.danger;
        let muted_bg = theme.muted;

        v_flex()
            .gap_1()
            .children(self.error_banner.clone().map(|err_msg| {
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_2()
                    .px_3()
                    .py_1p5()
                    .rounded_md()
                    .bg(muted_bg)
                    .border_1()
                    .border_color(danger_fg)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(danger_fg)
                            .child(err_msg),
                    )
                    .child(
                        Button::new("dismiss-error-banner")
                            .xsmall()
                            .ghost()
                            .icon(IconName::Close)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.clear_error();
                                cx.notify();
                            })),
                    )
            }))
            .child(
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
                                    .text_color(if self.error_banner.is_some() {
                                        danger_fg
                                    } else {
                                        theme.muted_foreground
                                    })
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
                    })),
            )
    }
}

impl Render for WorkspaceView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bg = cx.theme().background;
        let fg = cx.theme().foreground;
        let content = match self.active_tab {
            NavTab::Green => h_flex()
                .items_stretch()
                .flex_1()
                .min_h_0()
                .gap_2()
                .child(lists::render_green_list(self, cx))
                .child(comparer::render_comparer_pane(self, cx))
                .into_any_element(),
            NavTab::Yellow => h_flex()
                .items_stretch()
                .flex_1()
                .min_h_0()
                .gap_2()
                .child(lists::render_yellow_list(self, cx))
                .child(comparer::render_comparer_pane(self, cx))
                .into_any_element(),
            NavTab::Folders => lists::render_folders_page(self, cx).into_any_element(),
            NavTab::History => lists::render_history_page(self, cx).into_any_element(),
            NavTab::Settings => settings::render_settings_page(self, cx).into_any_element(),
        };

        h_flex()
            .items_stretch()
            .key_context(KEY_CONTEXT)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|this, _: &SelectPrev, _, cx| {
                this.step_selection(-1, cx);
            }))
            .on_action(cx.listener(|this, _: &SelectNext, _, cx| {
                this.step_selection(1, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleBlink, _, cx| {
                this.toggle_blink(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleDiffMap, _, cx| {
                this.toggle_diff_map(cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomIn, _, cx| {
                this.zoom_in(cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomOut, _, cx| {
                this.zoom_out(cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomReset, _, cx| {
                this.zoom_reset(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleReviewed, _, cx| {
                this.toggle_reviewed(cx);
            }))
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
/// Returns an error if the window fails to initialize.
pub fn run_ui(opts: &UiOptions) -> Result<(), Box<dyn std::error::Error>> {
    let launch = opts.clone();
    let init_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let init_err_cb = Arc::clone(&init_err);
    gpui_kit::application()
        .with_assets(gpui_kit::assets::AllAssets)
        .run(move |cx| {
            gpui_kit::init(cx);
            theme::apply_dark_theme(cx);
            bind_keys(cx);

            let bounds = Bounds::centered(None, size(px(1380.0), px(840.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(980.0), px(640.0))),
                titlebar: Some(TitlebarOptions {
                    title: Some(SharedString::from(i18n::labels(launch.lang).app_title)),
                    ..TitlebarOptions::default()
                }),
                ..WindowOptions::default()
            };
            let opts_for_window = launch;
            let err_slot = Arc::clone(&init_err_cb);
            let open_task = gpui_kit::open_window(options, cx, move |window, cx| {
                cx.new(|cx| WorkspaceView::new(&opts_for_window, window, cx))
            });
            cx.spawn(async move |cx| {
                if let Err(e) = open_task.await {
                    if let Ok(mut g) = err_slot.lock() {
                        *g = Some(e.to_string());
                    }
                    cx.update(|cx| cx.quit());
                }
            })
            .detach();
        });
    if let Ok(mut g) = init_err.lock()
        && let Some(msg) = g.take()
    {
        return Err(msg.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use gpui_kit::TestAppContext;

    use super::*;
    use crate::exact::Copy;
    use crate::features::GreenAttrs;
    use crate::format::Kind;
    use crate::groups::{GreenGroupKind, GreenMember, GreenRelation};
    use crate::session::{ReviewSession, StoredGreenGroup, StoredYellowAlert};
    use crate::workspace::{LoadedSessionData, YellowGroups};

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

    #[gpui_kit::test]
    fn headless_gpui_workspace_navigation_survivor_downgrade_and_settings(cx: &mut TestAppContext) {
        let dir = crate::testdir::TestDir::new("gpui-headless");
        let sess_path = dir.join("session.sqlite");
        drop(ReviewSession::open(&sess_path).unwrap());

        cx.update(|cx| {
            gpui_kit::init(cx);
            theme::apply_dark_theme(cx);
            bind_keys(cx);
        });

        let opts = UiOptions {
            initial_session: None,
            cache_path: dir.join("cache.sqlite"),
            model_path: None,
            lang: Lang::En,
        };
        let (view, cx) = cx.add_window_view(|window, cx| WorkspaceView::new(&opts, window, cx));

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
        let yellow_alerts = vec![
            StoredYellowAlert {
                id: 10,
                class: "near_identical".into(),
                hash_a_hex: "00".repeat(32),
                hash_b_hex: "11".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\A\near_a.png"),
                rep_b: PathBuf::from(r"F:\lib\B\near_b.jpg"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.96),
                phash_best8: 2,
                cell_err: Some(0.0050),
                cell_bias: Some(0.0048),
                frame_mean: Some(0.003),
                frame_p99: Some(0.02),
                frame_max: Some(0.05),
                frame_glob_bias: Some(0.002),
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: None,
                geom_inliers: None,
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["visual_diff(cell_err=0.0050,bias=0.0048)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
            StoredYellowAlert {
                id: 11,
                class: "variant".into(),
                hash_a_hex: "22".repeat(32),
                hash_b_hex: "33".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\A\var_v1.png"),
                rep_b: PathBuf::from(r"F:\lib\B\var_v2.png"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.92),
                phash_best8: 6,
                cell_err: Some(0.1681),
                cell_bias: Some(0.1588),
                frame_mean: Some(0.012),
                frame_p99: Some(0.35),
                frame_max: Some(0.60),
                frame_glob_bias: Some(0.010),
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: None,
                geom_inliers: None,
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["local_variant(cell_err=0.1681,mean=0.0120)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
            StoredYellowAlert {
                id: 12,
                class: "variant".into(),
                hash_a_hex: "22".repeat(32),
                hash_b_hex: "44".repeat(32),
                rep_a: PathBuf::from(r"F:\lib\A\var_v1.png"),
                rep_b: PathBuf::from(r"F:\lib\B\var_v3.png"),
                orient: 0,
                blocking_attrs: Vec::new(),
                sscd_cosine: Some(0.91),
                phash_best8: 7,
                cell_err: Some(0.1900),
                cell_bias: Some(0.0400),
                frame_mean: Some(0.015),
                frame_p99: Some(0.40),
                frame_max: Some(0.65),
                frame_glob_bias: Some(0.012),
                tone_mean: None,
                tone_p99: None,
                tone_max: None,
                tone_cell_err: None,
                frame_grad_cos: None,
                geom_inliers: None,
                geom_same: None,
                ai_class: None,
                ai_confidence: None,
                ai_reason: None,
                ai_model: None,
                crop_ncc: None,
                crop_cover: None,
                reasons: vec!["local_variant(cell_err=0.1900,mean=0.0150)".into()],
                from_unmerged_green: false,
                reviewed: false,
            },
        ];

        // Load synthetic session directly into the GPUI view entity and render a frame.
        view.update(cx, |this, cx| {
            this.ws
                .apply_loaded_session(LoadedSessionData {
                    path: sess_path.clone(),
                    roots: vec![PathBuf::from(r"F:\lib")],
                    stored_greens,
                    green_groups,
                    yellow_groups: YellowGroups::new(&yellow_alerts),
                    yellow_alerts,
                    decisions: HashMap::new(),
                    disposed_keys: HashSet::new(),
                    folder_pairs,
                    batches: Vec::new(),
                    old_green_rules: false,
                })
                .unwrap();
            this.refresh_cached_counts();
            this.refresh_active_flat();
            assert_eq!(this.ws.selected_green, Some(0));

            // 1. Step navigation & reviewed toggle.
            this.step_selection(1, cx);
            assert_eq!(this.ws.selected_green, Some(1));
            this.toggle_reviewed(cx);
            assert!(this.ws.stored_greens[1].reviewed);
            this.step_selection(-1, cx);
            assert_eq!(this.ws.selected_green, Some(0));

            // 2. Survivor guard: discarding member 1 succeeds; discarding member 0 too is refused.
            this.set_member_decision(1, Decision::Discard, cx);
            assert_eq!(this.ws.pending_discard_counts().0, 1);
            this.set_member_decision(0, Decision::Discard, cx);
            assert_eq!(this.ws.pending_discard_counts().0, 1);

            // 3. Comparer modes & zoom/pan.
            this.toggle_blink(cx);
            assert_eq!(this.ws.compare_mode, CompareMode::BlinkA);
            this.toggle_blink(cx);
            assert_eq!(this.ws.compare_mode, CompareMode::BlinkB);
            this.toggle_diff_map(cx);
            assert_eq!(this.ws.compare_mode, CompareMode::DiffMap);
            this.zoom_in(cx);
            assert!(this.ws.zoom.zoom > 1.0);
            this.pan_by(0.1, 0.1, cx);
            this.zoom_reset(cx);
            assert!((this.ws.zoom.zoom - 1.0).abs() < 0.01);

            // 4. Yellow alerts tab: category filters, multi-image grouping, member decisions,
            // survivor guard, and strict isolation from Green decisions.
            this.open_yellow_queue(YellowCategory::NearIdentical, cx);
            assert_eq!(this.active_tab, NavTab::Yellow);
            assert_eq!(this.ws.yellow_groups.len(), 2);
            assert_eq!(this.ws.yellow_category_counts(), [1, 1, 0, 0]);
            this.set_yellow_filter(Some(YellowCategory::Unrelated), cx);
            assert_eq!(this.ws.filtered_yellow_indices.len(), 0);
            this.set_yellow_filter(Some(YellowCategory::Variant), cx);
            assert_eq!(this.ws.filtered_yellow_indices.len(), 1);
            assert_eq!(this.active_yellow_flat.len(), 3);
            this.select_member_compare(2, cx);
            assert_eq!(this.ws.selected_yellow_member, 2);
            // Right-click sets `[A]` freely (`B` vs `C`), and left-clicking the current `[A]`
            // swaps `[A]` and `[B]` so the comparer never collapses onto `A == B`.
            this.select_member_compare_a(1, cx);
            assert_eq!(this.ws.selected_yellow_left_member, 1);
            assert_eq!(this.ws.selected_yellow_member, 2);
            this.select_member_compare(1, cx);
            assert_eq!(this.ws.selected_yellow_left_member, 2);
            assert_eq!(this.ws.selected_yellow_member, 1);
            this.set_member_decision(1, Decision::Discard, cx);
            this.set_member_decision(2, Decision::Discard, cx);
            assert_eq!(this.ws.pending_yellow_discard_counts().0, 2);
            // Discarding the last survivor in the Yellow group must be blocked.
            this.set_member_decision(0, Decision::Discard, cx);
            assert_eq!(this.ws.pending_yellow_discard_counts().0, 2);
            // Green pending count remains untouched by Yellow decisions.
            assert_eq!(this.ws.pending_discard_counts().0, 1);
            // Marks stay with their queue: another queue neither counts nor disposes of them.
            this.open_yellow_queue(YellowCategory::NearIdentical, cx);
            assert_eq!(this.cached_yellow_pending.0, 0);
            assert!(
                this.ws
                    .prepare_yellow_action_plan(ActionKind::RecycleBin)
                    .is_err()
            );
            this.open_yellow_queue(YellowCategory::Variant, cx);
            assert_eq!(this.cached_yellow_pending.0, 2);
            assert!(
                this.ws
                    .prepare_yellow_action_plan(ActionKind::RecycleBin)
                    .is_ok()
            );
            this.open_yellow_queue(YellowCategory::NearIdentical, cx);
            this.select_yellow_alert(0, cx);
            this.toggle_reviewed(cx);
            assert!(this.ws.yellow_alerts[0].reviewed);

            // 5. Folder A x B tab: downgrade warning blocks apply until confirmed.
            this.select_tab(NavTab::Folders, cx);
            this.select_folder_pair(0, cx);
            this.set_folder_keep_a(false, cx);
            assert!(
                !this
                    .ws
                    .folder_preview
                    .as_ref()
                    .unwrap()
                    .downgrades
                    .is_empty()
            );
            this.apply_folder_rule(cx);
            assert!(!this.ws.folder_downgrade_confirmed);
            this.confirm_folder_downgrade(cx);
            assert!(this.ws.folder_downgrade_confirmed);
            this.apply_folder_rule(cx);

            // 6. History & Settings tabs: language switch, cache clear, update notice.
            this.select_tab(NavTab::History, cx);
            this.select_tab(NavTab::Settings, cx);
            this.set_language(Lang::PtBr, cx);
            assert_eq!(this.ws.lang, Lang::PtBr);
            this.set_language(Lang::En, cx);
            assert_eq!(this.ws.lang, Lang::En);
            this.set_ai_setup_backend(crate::ai_setup::LlamaBackend::Vulkan, cx);
            assert_eq!(this.ai_setup_backend, crate::ai_setup::LlamaBackend::Vulkan);
            this.clear_cache(cx);
            this.apply_update_check_result(
                Ok(crate::update::UpdateCheck::Available {
                    current: crate::update::SemVer::parse("1.1.0").unwrap(),
                    release: crate::update::ReleaseInfo {
                        tag_name: "v1.2.0".to_owned(),
                        version: crate::update::SemVer::parse("1.2.0").unwrap(),
                        html_url: "https://github.com/Guilherme-Weber/mediadiff/releases/tag/v1.2.0"
                            .to_owned(),
                        zip_name: "mediadiff-1.2.0-x86_64-pc-windows-msvc.zip".to_owned(),
                        zip_url: "https://github.com/Guilherme-Weber/mediadiff/releases/download/v1.2.0/mediadiff-1.2.0-x86_64-pc-windows-msvc.zip".to_owned(),
                        zip_size: 90_000_000,
                        checksums_url: "https://github.com/Guilherme-Weber/mediadiff/releases/download/v1.2.0/SHA256SUMS.txt".to_owned(),
                    },
                }),
                cx,
            );
            assert!(this.available_update.is_some());
            assert!(this.update_status.contains("v1.2.0"));
        });

        // Verify rendering across all 5 tabs never panics in headless GPUI.
        for tab in [
            NavTab::Green,
            NavTab::Yellow,
            NavTab::Folders,
            NavTab::History,
            NavTab::Settings,
        ] {
            view.update(cx, |this, cx| this.select_tab(tab, cx));
            cx.update(|window, cx| window.draw(cx).clear(cx));
        }

        // Verify stale preview images are cleared on cache miss and comparer actions are guarded
        // off Green/Yellow tabs, plus downgrade confirmation resets when recomputing folder preview.
        view.update(cx, |this, cx| {
            this.select_tab(NavTab::Green, cx);
            let dummy = Arc::new(RgbaImage {
                width: 4,
                height: 4,
                rgba: vec![255u8; 4 * 4 * 4],
            });
            this.ws.lru.insert(Path::new(r"F:\lib\A\one.png"), dummy);
            this.select_green_group(0, cx);
            this.render_zoomed_from_cache();
            assert!(this.left_img.is_some());
            assert!(this.right_img.is_none());

            // Switching to group 1 (uncached) must clear `left_img` instead of keeping group 0's image.
            this.select_green_group(1, cx);
            this.render_zoomed_from_cache();
            assert!(this.left_img.is_none());
            assert!(this.right_img.is_none());

            // Comparer shortcuts must be ignored when on non-comparer tabs (Settings).
            let mode_before = this.ws.compare_mode;
            this.select_tab(NavTab::Settings, cx);
            this.toggle_blink(cx);
            assert_eq!(this.ws.compare_mode, mode_before);

            // Recomputing folder preview must reset `folder_downgrade_confirmed`.
            this.select_tab(NavTab::Folders, cx);
            this.select_folder_pair(0, cx);
            this.set_folder_keep_a(false, cx);
            this.confirm_folder_downgrade(cx);
            assert!(this.ws.folder_downgrade_confirmed);
            let _ = this.ws.recompute_folder_preview();
            assert!(!this.ws.folder_downgrade_confirmed);

            // The view outlives `dir`: close the database so that the folder can be removed.
            this.ws.session = None;
        });
    }

    #[gpui_kit::test]
    fn ai_review_summary_counts_final_queues_and_stays_on_screen(cx: &mut TestAppContext) {
        use std::io::{Read as _, Write as _};

        let dir = crate::testdir::TestDir::new("gpui-ai-review");
        let cache_path = dir.join("cache.sqlite");

        // Two pairs the VLM calls unrelated. The app follows it on the first; the second has strong
        // geometry (ADR 0005) and stays in Similar.
        let alert = |id: u64, class: &str, cell_err: Option<f32>, inliers: Option<u32>| {
            serde_json::from_value::<StoredYellowAlert>(serde_json::json!({
                "id": id,
                "class": class,
                "hash_a_hex": format!("{id:064x}"),
                "hash_b_hex": format!("{:064x}", id + 100),
                "rep_a": format!(r"F:\lib\{id}_a.png"),
                "rep_b": format!(r"F:\lib\{id}_b.png"),
                "orient": 0,
                "blocking_attrs": [],
                "phash_best8": 40,
                "cell_err": cell_err,
                "frame_grad_cos": 0.20,
                "geom_inliers": inliers,
                "reasons": [],
                "from_unmerged_green": false,
                "reviewed": false,
            }))
            .unwrap()
        };
        let alerts = vec![
            alert(1, "similar", None, None),
            alert(2, "variant", Some(0.55), Some(180)),
        ];
        let mut cache = crate::cache::Cache::open(&cache_path).unwrap();
        for al in &alerts {
            let verdict = crate::ai::AiVerdict {
                class: crate::ai::AiClass::Unrelated,
                confidence: 0.99,
                reason: "Two cards".into(),
                model: "mock-vlm".into(),
                prompt_version: crate::ai::AI_PROMPT_VERSION,
            };
            cache
                .put_ai_verdict(&al.hash_a_hex, &al.hash_b_hex, Lang::En.code(), &verdict)
                .unwrap();
        }
        drop(cache);

        // Answers the connection probe; the verdicts come from the cache.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let _ = stream.read(&mut [0; 1024]);
                let body = r#"{"data":[{"id":"mock-vlm"}]}"#;
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });

        cx.update(|cx| {
            gpui_kit::init(cx);
            theme::apply_dark_theme(cx);
        });
        let opts = UiOptions {
            initial_session: None,
            cache_path,
            model_path: None,
            lang: Lang::En,
        };
        let (view, cx) = cx.add_window_view(|window, cx| WorkspaceView::new(&opts, window, cx));
        view.update(cx, |this, cx| {
            this.ws.yellow_alerts = alerts;
            this.ai_config.endpoint = endpoint;
            this.ai_config.model = "mock-vlm".into();
            this.start_ai_review_yellow(cx);
        });
        cx.run_until_parked();
        // The poll loop wakes once more after the review ends: the summary must survive it.
        cx.executor().advance_clock(Duration::from_secs(1));
        cx.run_until_parked();

        view.update(cx, |this, _| {
            assert_eq!(this.ws.yellow_category_counts(), [0, 0, 1, 1]);
            assert_eq!(
                this.status_text,
                "AI complete: 2 pairs (2 cached) — 1 ignored, 0 variant(s), 1 similar."
            );
        });
    }
}
