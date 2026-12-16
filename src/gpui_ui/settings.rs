//! Settings page for the GPUI Kit front end (Language, SQLite cache clear, Updates, About).

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Icon, IconName, Selectable as _, Sizable as _,
    StyledExt as _, h_flex, v_flex,
};
use gpui_kit::{
    Context, InteractiveElement as _, IntoElement, ParentElement as _, Styled as _, div,
};

use crate::i18n::{self, Lang};
use crate::workspace::GITHUB_REPO_URL;

use super::WorkspaceView;

/// Renders a Settings section card using semantic `cx.theme()` tokens.
fn settings_card(cx: &Context<WorkspaceView>) -> gpui_kit::Div {
    let theme = cx.theme();
    v_flex()
        .p_4()
        .gap_2()
        .rounded_md()
        .bg(theme.group_box)
        .border_1()
        .border_color(theme.border)
}

/// Renders the Settings tab (tab 4): language, SQLite scan cache, updates, About + GitHub, and
/// keyboard shortcuts.
pub fn render_settings_page(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let lang = view.ws.lang;
    let labels = i18n::labels(lang);
    let theme = cx.theme();
    let fg = theme.foreground;
    let muted_fg = theme.muted_foreground;
    let accent = theme.primary;
    let busy = view.busy_active();

    let cache_stats_line = if !view.cache_stats.exists {
        if lang == Lang::PtBr {
            "Cache ainda não criado.".to_owned()
        } else {
            "Cache file not created yet.".to_owned()
        }
    } else if lang == Lang::PtBr {
        format!(
            "{} • {} arquivo(s) • {} feature(s)/embedding(s)",
            i18n::format_bytes(view.cache_stats.size_bytes),
            view.cache_stats.file_rows,
            view.cache_stats.feature_rows
        )
    } else {
        format!(
            "{} • {} file row(s) • {} feature/embedding row(s)",
            i18n::format_bytes(view.cache_stats.size_bytes),
            view.cache_stats.file_rows,
            view.cache_stats.feature_rows
        )
    };

    let model_line = if lang == Lang::PtBr {
        format!("Modelo SSCD: {}", view.model_status)
    } else {
        format!("SSCD model: {}", view.model_status)
    };

    let session_line = view.ws.session_path.as_ref().map(|p| {
        if lang == Lang::PtBr {
            format!("Sessão ativa: {}", p.display())
        } else {
            format!("Active session: {}", p.display())
        }
    });

    let updates_body = if view.update_status.is_empty() {
        labels.settings_updates_note.to_owned()
    } else {
        view.update_status.clone()
    };

    v_flex()
        .id("settings-page-scroll")
        .flex_1()
        .min_h_0()
        .p_2()
        .gap_3()
        .overflow_y_scrollbar()
        .child(
            div()
                .text_lg()
                .font_semibold()
                .text_color(fg)
                .child(labels.tab_settings),
        )
        // Language card
        .child(
            settings_card(cx)
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(Icon::new(IconName::Globe).small().text_color(accent))
                        .child(
                            div()
                                .text_sm()
                                .font_semibold()
                                .text_color(fg)
                                .child(labels.settings_language_title),
                        ),
                )
                .child(
                    h_flex()
                        .gap_2()
                        .child(
                            Button::new("settings-lang-en")
                                .small()
                                .label("English (EN)")
                                .selected(lang == Lang::En)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.set_language_in_window(Lang::En, Some(window), cx);
                                })),
                        )
                        .child(
                            Button::new("settings-lang-pt")
                                .small()
                                .label("Português (PT-BR)")
                                .selected(lang == Lang::PtBr)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.set_language_in_window(Lang::PtBr, Some(window), cx);
                                })),
                        ),
                ),
        )
        // SQLite scan cache card
        .child(
            settings_card(cx).child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        v_flex()
                            .flex_1()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        Icon::new(IconName::HardDrive).small().text_color(accent),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_semibold()
                                            .text_color(fg)
                                            .child(labels.settings_cache_title),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child(view.cache_stats.path.display().to_string()),
                            )
                            .child(div().text_xs().text_color(muted_fg).child(cache_stats_line)),
                    )
                    .child(
                        Button::new("settings-clear-cache")
                            .small()
                            .label(labels.btn_clear_cache)
                            .disabled(busy)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.clear_cache(cx);
                            })),
                    ),
            ),
        )
        // Updates card
        .child(
            settings_card(cx).child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        v_flex()
                            .flex_1()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        Icon::new(IconName::RefreshCw).small().text_color(accent),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_semibold()
                                            .text_color(fg)
                                            .child(labels.settings_updates_title),
                                    ),
                            )
                            .child(div().text_xs().text_color(muted_fg).child(updates_body)),
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .child(
                                Button::new("settings-check-updates")
                                    .small()
                                    .label(labels.btn_check_updates)
                                    .disabled(busy)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.check_updates(cx);
                                    })),
                            )
                            .child(
                                Button::new("settings-open-releases")
                                    .small()
                                    .icon(IconName::ExternalLink)
                                    .label(labels.btn_open_releases)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.open_releases(cx);
                                    })),
                            ),
                    ),
            ),
        )
        // About & GitHub card
        .child(
            settings_card(cx).child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        v_flex()
                            .flex_1()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(Icon::new(IconName::Info).small().text_color(accent))
                                    .child(div().text_sm().font_semibold().text_color(fg).child(
                                        format!(
                                            "{}  (v{})",
                                            labels.settings_about_title,
                                            env!("CARGO_PKG_VERSION")
                                        ),
                                    )),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child(labels.settings_about_desc),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(accent)
                                    .child(format!("GitHub: {GITHUB_REPO_URL}")),
                            )
                            .child(div().text_xs().text_color(muted_fg).child(model_line))
                            .children(
                                session_line.map(|s| div().text_xs().text_color(muted_fg).child(s)),
                            ),
                    )
                    .child(
                        Button::new("settings-open-github")
                            .small()
                            .primary()
                            .icon(IconName::Github)
                            .label(labels.btn_open_github)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_github(cx);
                            })),
                    ),
            ),
        )
        // Shortcuts card
        .child(
            settings_card(cx)
                .child(
                    div()
                        .text_sm()
                        .font_semibold()
                        .text_color(fg)
                        .child(labels.settings_shortcuts_title),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(muted_fg)
                        .child(labels.shortcuts_hint),
                ),
        )
}
