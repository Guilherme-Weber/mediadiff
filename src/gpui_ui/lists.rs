//! Virtualized lists (`uniform_list`) for Green Duplicates, Yellow Alerts, Folder A x Folder B,
//! and History / Undo backed directly by [`crate::workspace::ReviewWorkspace`] with zero row
//! cloning.

use std::ops::Range;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Selectable as _, Sizable as _, StyledExt as _, h_flex,
    v_flex,
};
use gpui_kit::{
    Context, InteractiveElement as _, IntoElement, ParentElement as _, SharedString,
    StatefulInteractiveElement as _, Styled as _, div, px, uniform_list,
};

use crate::actions::ActionKind;
use crate::groups::GreenGroupKind;
use crate::i18n::{self, Lang};
use crate::paths::path_key;
use crate::session::{Decision, YellowCategory};

use super::WorkspaceView;

/// Virtualized left list of confirmed Green duplicate groups (tab 0).
pub fn render_green_list(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let count = view.ws.green_groups.len();
    let labels = i18n::labels(view.ws.lang);
    let theme = cx.theme();
    let card_bg = theme.group_box;
    let border = theme.border;
    let muted_fg = theme.muted_foreground;

    let body = if count == 0 {
        div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .p_4()
            .text_xs()
            .text_color(muted_fg)
            .child(labels.status_no_groups)
            .into_any_element()
    } else {
        div()
            .relative()
            .size_full()
            .child(
                uniform_list(
                    "gpui-green-groups",
                    count,
                    cx.processor(move |this, range: Range<usize>, _window, cx| {
                        let l = i18n::labels(this.ws.lang);
                        let theme = cx.theme();
                        let active_bg = theme.list_active;
                        let active_border = theme.list_active_border;
                        let item_bg = theme.colors.list;
                        let border_c = theme.border;
                        let accent = theme.primary;
                        let success = theme.success;
                        let danger = theme.danger;
                        let fg = theme.foreground;
                        let muted = theme.muted_foreground;
                        let sel = this.ws.selected_green;

                        let mut out = Vec::with_capacity(range.len());
                        for ix in range {
                            let Some(g) = this.ws.green_groups.get(ix) else {
                                continue;
                            };
                            let reviewed =
                                this.ws.stored_greens.get(ix).is_some_and(|sg| sg.reviewed);
                            let title = g
                                .members
                                .first()
                                .and_then(|m| m.copies.first())
                                .and_then(|c| c.paths.first())
                                .and_then(|p| p.file_name())
                                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                            let mut disc = 0usize;
                            let mut kept = 0usize;
                            for m in &g.members {
                                for c in &m.copies {
                                    if let Some(p) = c.paths.first() {
                                        let pk = path_key(p);
                                        if !this.ws.disposed_keys.contains(&pk) {
                                            match this.ws.decisions.get(&(g.id, pk)) {
                                                Some(Decision::Discard) => disc += 1,
                                                Some(Decision::Keep) => kept += 1,
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            }
                            let kind_lbl = match g.kind {
                                GreenGroupKind::Exact => l.badge_exact,
                                GreenGroupKind::SamePixels => l.badge_same_pixels,
                                GreenGroupKind::Reencoded => l.badge_reencoded,
                            };
                            let subtitle = if disc > 0 {
                                if this.ws.lang == Lang::PtBr {
                                    format!(
                                        "{} cópias  •  {kept} manter / {disc} descartar",
                                        g.physical_copies()
                                    )
                                } else {
                                    format!(
                                        "{} copies  •  {kept} keep / {disc} discard",
                                        g.physical_copies()
                                    )
                                }
                            } else if this.ws.lang == Lang::PtBr {
                                format!("{} cópias físicas", g.physical_copies())
                            } else {
                                format!("{} physical copies", g.physical_copies())
                            };
                            let is_sel = sel == Some(ix);
                            let extra = format!(
                                "{}{}",
                                i18n::format_bytes(g.extra_bytes()),
                                if reviewed { "  ✓" } else { "" }
                            );

                            out.push(
                                div()
                                    .id(("green-group", g.id))
                                    .h(px(68.0))
                                    .px_2()
                                    .py_1p5()
                                    .mb_1()
                                    .rounded_sm()
                                    .bg(if is_sel { active_bg } else { item_bg })
                                    .border_1()
                                    .border_color(if is_sel { active_border } else { border_c })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_green_group(ix, cx);
                                    }))
                                    .child(
                                        v_flex()
                                            .gap_0p5()
                                            .child(
                                                h_flex()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_semibold()
                                                            .text_color(accent)
                                                            .child(format!(
                                                                "#{}  [{kind_lbl}]",
                                                                g.id
                                                            )),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(if disc > 0 {
                                                                danger
                                                            } else if reviewed {
                                                                success
                                                            } else {
                                                                muted
                                                            })
                                                            .child(extra),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(fg)
                                                    .truncate()
                                                    .child(title),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(if disc > 0 {
                                                        danger
                                                    } else {
                                                        muted
                                                    })
                                                    .truncate()
                                                    .child(subtitle),
                                            ),
                                    ),
                            );
                        }
                        out
                    }),
                )
                .track_scroll(&view.green_scroll)
                .size_full(),
            )
            .vertical_scrollbar(&view.green_scroll)
            .into_any_element()
    };

    v_flex()
        .w(px(340.0))
        .h_full()
        .p_2()
        .rounded_md()
        .bg(card_bg)
        .border_1()
        .border_color(border)
        .child(body)
}

/// Virtualized left list of isolated Yellow visual alert groups with category filters (tab 1).
pub fn render_yellow_list(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let count = view.ws.filtered_yellow_indices.len();
    let cat_counts = view.ws.yellow_category_counts();
    let active_total = cat_counts[0] + cat_counts[1] + cat_counts[2];
    let active_filter = view.ws.yellow_filter;
    let labels = i18n::labels(view.ws.lang);
    let theme = cx.theme();
    let card_bg = theme.group_box;
    let border = theme.border;
    let warn = theme.warning;
    let muted_bg = theme.muted;
    let muted_fg = theme.muted_foreground;

    let mut filter_bar = h_flex()
        .flex_wrap()
        .gap_1()
        .child(
            Button::new("yellow-filter-all")
                .xsmall()
                .label(format!("{} ({active_total})", labels.filter_all))
                .selected(active_filter.is_none())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_yellow_filter(None, cx);
                })),
        )
        .child(
            Button::new("yellow-filter-near")
                .xsmall()
                .label(format!(
                    "{} ({})",
                    labels.badge_near_identical, cat_counts[0]
                ))
                .selected(active_filter == Some(YellowCategory::NearIdentical))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_yellow_filter(Some(YellowCategory::NearIdentical), cx);
                })),
        )
        .child(
            Button::new("yellow-filter-variant")
                .xsmall()
                .label(format!("{} ({})", labels.badge_variant, cat_counts[1]))
                .selected(active_filter == Some(YellowCategory::Variant))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_yellow_filter(Some(YellowCategory::Variant), cx);
                })),
        )
        .child(
            Button::new("yellow-filter-similar")
                .xsmall()
                .label(format!("{} ({})", labels.badge_similar, cat_counts[2]))
                .selected(active_filter == Some(YellowCategory::Similar))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_yellow_filter(Some(YellowCategory::Similar), cx);
                })),
        );
    if cat_counts[3] > 0 || active_filter == Some(YellowCategory::Unrelated) {
        filter_bar = filter_bar.child(
            Button::new("yellow-filter-unrelated")
                .xsmall()
                .label(format!("{} ({})", labels.badge_unrelated, cat_counts[3]))
                .selected(active_filter == Some(YellowCategory::Unrelated))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_yellow_filter(Some(YellowCategory::Unrelated), cx);
                })),
        );
    }

    let body = if count == 0 {
        div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .p_4()
            .text_xs()
            .text_color(muted_fg)
            .child(labels.status_no_alerts)
            .into_any_element()
    } else {
        div()
            .relative()
            .size_full()
            .child(
                uniform_list(
                    "gpui-yellow-alerts",
                    count,
                    cx.processor(move |this, range: Range<usize>, _window, cx| {
                        let l = i18n::labels(this.ws.lang);
                        let theme = cx.theme();
                        let active_bg = theme.list_active;
                        let active_border = theme.warning;
                        let item_bg = theme.colors.list;
                        let border_c = theme.border;
                        let accent = theme.primary;
                        let success = theme.success;
                        let danger = theme.danger;
                        let fg = theme.foreground;
                        let muted = theme.muted_foreground;
                        let sel = this.ws.selected_yellow;

                        let mut out = Vec::with_capacity(range.len());
                        for ix in range {
                            let Some(&gi) = this.ws.filtered_yellow_indices.get(ix) else {
                                continue;
                            };
                            let Some(g) = this.ws.yellow_groups.get(gi) else {
                                continue;
                            };
                            let na = g
                                .members
                                .first()
                                .and_then(|m| m.path.file_name())
                                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                            let nb = g
                                .members
                                .get(1)
                                .and_then(|m| m.path.file_name())
                                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                            let extra_count = g.members.len().saturating_sub(1);
                            let headline = if g.members.len() > 2 {
                                if this.ws.lang == Lang::PtBr {
                                    format!("{na}  (+{extra_count} imagens)")
                                } else {
                                    format!("{na}  (+{extra_count} images)")
                                }
                            } else {
                                format!("{na}  ↔  {nb}")
                            };
                            let mut disc = 0usize;
                            for m in &g.members {
                                let pk = path_key(&m.path);
                                if !this.ws.disposed_keys.contains(&pk)
                                    && this.ws.yellow_decisions.get(&(g.id, pk))
                                        == Some(&Decision::Discard)
                                {
                                    disc += 1;
                                }
                            }
                            let (cls, cls_color) = match g.category {
                                YellowCategory::NearIdentical => (l.badge_near_identical, accent),
                                YellowCategory::Variant => (l.badge_variant, danger),
                                YellowCategory::Similar => (l.badge_similar, muted),
                                YellowCategory::Unrelated => (l.badge_unrelated, muted),
                            };
                            let reason = g
                                .members
                                .get(1)
                                .map_or_else(String::new, |m| m.reasons.join(", "));
                            let right_meta = if disc > 0 {
                                format!("-{disc}{}", if g.reviewed { " ✓" } else { "" })
                            } else if g.members.len() > 2 {
                                format!(
                                    "{}×{}",
                                    g.members.len(),
                                    if g.reviewed { " ✓" } else { "" }
                                )
                            } else if g.reviewed {
                                "✓".to_owned()
                            } else {
                                String::new()
                            };
                            let is_sel = sel == Some(ix);

                            out.push(
                                div()
                                    .id(("yellow-group", g.id))
                                    .h(px(68.0))
                                    .px_2()
                                    .py_1p5()
                                    .mb_1()
                                    .rounded_sm()
                                    .bg(if is_sel { active_bg } else { item_bg })
                                    .border_1()
                                    .border_color(if is_sel { active_border } else { border_c })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_yellow_alert(ix, cx);
                                    }))
                                    .child(
                                        v_flex()
                                            .gap_0p5()
                                            .child(
                                                h_flex()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_semibold()
                                                            .text_color(cls_color)
                                                            .child(format!("#{}  [{cls}]", g.id)),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_semibold()
                                                            .text_color(if disc > 0 {
                                                                danger
                                                            } else if g.reviewed {
                                                                success
                                                            } else {
                                                                muted
                                                            })
                                                            .child(right_meta),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(fg)
                                                    .truncate()
                                                    .child(headline),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(muted)
                                                    .truncate()
                                                    .child(reason),
                                            ),
                                    ),
                            );
                        }
                        out
                    }),
                )
                .track_scroll(&view.yellow_scroll)
                .size_full(),
            )
            .vertical_scrollbar(&view.yellow_scroll)
            .into_any_element()
    };

    v_flex()
        .w(px(340.0))
        .h_full()
        .p_2()
        .gap_2()
        .rounded_md()
        .bg(card_bg)
        .border_1()
        .border_color(border)
        .child(
            div()
                .px_2()
                .py_1()
                .rounded_sm()
                .bg(muted_bg)
                .border_1()
                .border_color(warn)
                .text_xs()
                .text_color(warn)
                .child(labels.yellow_isolation_note),
        )
        .child(filter_bar)
        .child(div().flex_1().min_h_0().child(body))
}

/// Folder A x Folder B rule preview and downgrade gate (tab 2).
pub fn render_folders_page(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let lang = view.ws.lang;
    let labels = i18n::labels(lang);
    let theme = cx.theme();
    let card_bg = theme.group_box;
    let border = theme.border;
    let fg = theme.foreground;
    let muted_fg = theme.muted_foreground;
    let warn = theme.warning;
    let muted_bg = theme.muted;

    let count = view.ws.folder_pairs.len();
    let left_panel = if count == 0 {
        div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .p_4()
            .text_xs()
            .text_color(muted_fg)
            .child(labels.status_no_folder_pairs)
            .into_any_element()
    } else {
        div()
            .relative()
            .size_full()
            .child(
                uniform_list(
                    "gpui-folder-pairs",
                    count,
                    cx.processor(move |this, range: Range<usize>, _window, cx| {
                        let theme = cx.theme();
                        let active_bg = theme.list_active;
                        let active_border = theme.list_active_border;
                        let item_bg = theme.colors.list;
                        let border_c = theme.border;
                        let fg_c = theme.foreground;
                        let muted = theme.muted_foreground;
                        let accent = theme.primary;
                        let sel = this.ws.selected_folder_pair;
                        let grp_lbl = if this.ws.lang == Lang::PtBr {
                            "grupos"
                        } else {
                            "groups"
                        };

                        let mut out = Vec::with_capacity(range.len());
                        for ix in range {
                            let Some(fp) = this.ws.folder_pairs.get(ix) else {
                                continue;
                            };
                            let is_sel = sel == Some(ix);
                            let summary = format!(
                                "{} {grp_lbl}  •  A→{}  |  B→{}",
                                fp.shared_green_groups,
                                i18n::format_bytes(fp.reclaimable_bytes_if_keep_a),
                                i18n::format_bytes(fp.reclaimable_bytes_if_keep_b)
                            );
                            let pair_id = SharedString::from(format!(
                                "folder-pair-{}|{}",
                                fp.folder_a.display(),
                                fp.folder_b.display()
                            ));
                            out.push(
                                div()
                                    .id(pair_id)
                                    .h(px(72.0))
                                    .px_2()
                                    .py_1p5()
                                    .mb_1()
                                    .rounded_sm()
                                    .bg(if is_sel { active_bg } else { item_bg })
                                    .border_1()
                                    .border_color(if is_sel { active_border } else { border_c })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_folder_pair(ix, cx);
                                    }))
                                    .child(
                                        v_flex()
                                            .gap_0p5()
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(fg_c)
                                                    .truncate()
                                                    .child(format!("A: {}", fp.folder_a.display())),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(muted)
                                                    .truncate()
                                                    .child(format!("B: {}", fp.folder_b.display())),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(accent)
                                                    .truncate()
                                                    .child(summary),
                                            ),
                                    ),
                            );
                        }
                        out
                    }),
                )
                .track_scroll(&view.folder_scroll)
                .size_full(),
            )
            .vertical_scrollbar(&view.folder_scroll)
            .into_any_element()
    };

    let (preview_text, downgrade_warning, has_downgrade) = build_folder_preview_strings(view, lang);
    let can_apply = view.ws.selected_folder_pair.is_some()
        && (!has_downgrade || view.ws.folder_downgrade_confirmed);

    h_flex()
        .items_stretch()
        .flex_1()
        .min_h_0()
        .gap_2()
        .child(
            div()
                .w(px(440.0))
                .h_full()
                .p_2()
                .rounded_md()
                .bg(card_bg)
                .border_1()
                .border_color(border)
                .child(left_panel),
        )
        .child(
            v_flex()
                .id("folders-detail-scroll")
                .flex_1()
                .h_full()
                .min_h_0()
                .p_4()
                .gap_3()
                .rounded_md()
                .bg(card_bg)
                .border_1()
                .border_color(border)
                .overflow_y_scrollbar()
                .child(
                    h_flex()
                        .gap_2()
                        .child(
                            Button::new("folder-keep-a")
                                .small()
                                .label(labels.keep_a_discard_b)
                                .selected(view.ws.folder_keep_a)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_folder_keep_a(true, cx);
                                })),
                        )
                        .child(
                            Button::new("folder-keep-b")
                                .small()
                                .label(labels.keep_b_discard_a)
                                .selected(!view.ws.folder_keep_a)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_folder_keep_a(false, cx);
                                })),
                        ),
                )
                .child(div().text_sm().text_color(fg).child(preview_text))
                .children(has_downgrade.then(|| {
                    v_flex()
                        .p_3()
                        .gap_2()
                        .rounded_sm()
                        .bg(muted_bg)
                        .border_1()
                        .border_color(warn)
                        .child(div().text_xs().text_color(warn).child(downgrade_warning))
                        .child(
                            Button::new("folder-confirm-downgrade")
                                .small()
                                .label(labels.btn_confirm_downgrade)
                                .selected(view.ws.folder_downgrade_confirmed)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.confirm_folder_downgrade(cx);
                                })),
                        )
                }))
                .child(
                    Button::new("folder-apply-rule")
                        .small()
                        .primary()
                        .label(labels.btn_apply_folder_rule)
                        .disabled(!can_apply)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_folder_rule(cx);
                        })),
                ),
        )
}

fn build_folder_preview_strings(view: &WorkspaceView, lang: Lang) -> (String, String, bool) {
    let Some(idx) = view.ws.selected_folder_pair else {
        return (String::new(), String::new(), false);
    };
    let Some(fp) = view.ws.folder_pairs.get(idx) else {
        return (String::new(), String::new(), false);
    };
    let Some(prev) = &view.ws.folder_preview else {
        return (String::new(), String::new(), false);
    };
    let (keep, disc) = if view.ws.folder_keep_a {
        (&fp.folder_a, &fp.folder_b)
    } else {
        (&fp.folder_b, &fp.folder_a)
    };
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
        return (text, String::new(), false);
    }
    let l = i18n::labels(lang);
    let grp_word = if lang == Lang::PtBr {
        "grupo(s)"
    } else {
        "group(s)"
    };
    let item_prefix = if lang == Lang::PtBr { "Grupo" } else { "Group" };
    let mut lines = vec![format!(
        "{} ({} {grp_word}):",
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
            "• {item_prefix} #{}: {} ({})",
            dg.group_id,
            dg.kept_path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            rs.join(", ")
        ));
    }
    if prev.downgrades.len() > 5 {
        let extra = prev.downgrades.len() - 5;
        lines.push(if lang == Lang::PtBr {
            format!("... +{extra} mais")
        } else {
            format!("... +{extra} more")
        });
    }
    (text, lines.join("\n"), true)
}

/// History / Undo batch list (tab 3).
pub fn render_history_page(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let lang = view.ws.lang;
    let labels = i18n::labels(lang);
    let theme = cx.theme();
    let card_bg = theme.group_box;
    let item_bg = theme.colors.list;
    let border = theme.border;
    let fg = theme.foreground;
    let muted_fg = theme.muted_foreground;

    let mut body = v_flex()
        .id("history-page-scroll")
        .flex_1()
        .min_h_0()
        .p_4()
        .gap_3()
        .rounded_md()
        .bg(card_bg)
        .border_1()
        .border_color(border)
        .overflow_y_scrollbar()
        .child(
            div()
                .text_lg()
                .font_semibold()
                .text_color(fg)
                .child(labels.tab_history),
        );

    if view.ws.batches.is_empty() {
        body = body.child(
            div()
                .text_sm()
                .text_color(muted_fg)
                .child(labels.status_no_batches),
        );
    } else {
        let mut rows = v_flex().gap_2();
        for b in &view.ws.batches {
            let (action_lbl, can_undo) = match &b.action {
                ActionKind::RecycleBin => (
                    if lang == Lang::PtBr {
                        "Lixeira".to_owned()
                    } else {
                        "Recycle Bin".to_owned()
                    },
                    false,
                ),
                ActionKind::MoveTo { dest_root } => (
                    format!("{} {}", labels.action_move_prefix, dest_root.display()),
                    b.manifest_path.is_some(),
                ),
            };
            let summary = if lang == Lang::PtBr {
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
            let undone_suffix = if b.undone {
                if lang == Lang::PtBr {
                    "  (desfeito)"
                } else {
                    "  (undone)"
                }
            } else {
                ""
            };
            let bid = b.batch_id.clone();
            let bid_for_id = bid.clone();
            rows = rows.child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .p_3()
                    .rounded_sm()
                    .bg(item_bg)
                    .border_1()
                    .border_color(border)
                    .child(
                        v_flex()
                            .gap_0p5()
                            .child(
                                div()
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(fg)
                                    .child(format!("{bid}  [{action_lbl}]{undone_suffix}")),
                            )
                            .child(div().text_xs().text_color(muted_fg).child(summary)),
                    )
                    .child(
                        Button::new(SharedString::from(format!("undo-batch-{bid_for_id}")))
                            .small()
                            .label(labels.btn_undo_batch)
                            .disabled(!can_undo || b.undone)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.undo_batch(&bid, cx);
                            })),
                    ),
            );
        }
        body = body.child(rows);
    }

    body
}
