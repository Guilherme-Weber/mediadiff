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
use crate::session::Decision;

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
                        let warn = theme.warning;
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
                            for m in &g.members {
                                for c in &m.copies {
                                    if let Some(p) = c.paths.first()
                                        && this.ws.decisions.get(&(g.id, path_key(p)))
                                            == Some(&Decision::Discard)
                                    {
                                        disc += 1;
                                    }
                                }
                            }
                            let kind_lbl = match g.kind {
                                GreenGroupKind::Exact => l.badge_exact,
                                GreenGroupKind::SamePixels => l.badge_same_pixels,
                                GreenGroupKind::Reencoded => l.badge_reencoded,
                            };
                            let subtitle = if this.ws.lang == Lang::PtBr {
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
                                    .h(px(58.0))
                                    .px_2()
                                    .py_1()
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
                                                                warn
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
                                                    .text_color(muted)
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

/// Virtualized left list of isolated Yellow visual alerts (tab 1).
pub fn render_yellow_list(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let count = view.ws.yellow_alerts.len();
    let labels = i18n::labels(view.ws.lang);
    let theme = cx.theme();
    let card_bg = theme.group_box;
    let border = theme.border;
    let warn = theme.warning;
    let muted_bg = theme.muted;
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
                        let warn_c = theme.warning;
                        let accent = theme.primary;
                        let fg = theme.foreground;
                        let muted = theme.muted_foreground;
                        let sel = this.ws.selected_yellow;

                        let mut out = Vec::with_capacity(range.len());
                        for ix in range {
                            let Some(al) = this.ws.yellow_alerts.get(ix) else {
                                continue;
                            };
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
                            let is_sel = sel == Some(ix);

                            out.push(
                                div()
                                    .id(("yellow-alert", al.id))
                                    .h(px(58.0))
                                    .px_2()
                                    .py_1()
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
                                                            .text_color(warn_c)
                                                            .child(format!("#{}  [{cls}]", al.id)),
                                                    )
                                                    .child(
                                                        div().text_xs().text_color(accent).child(
                                                            if al.reviewed { "✓" } else { "" },
                                                        ),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(fg)
                                                    .truncate()
                                                    .child(format!("{na}  ↔  {nb}")),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(muted)
                                                    .truncate()
                                                    .child(al.reasons.join(", ")),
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
                                    .h(px(64.0))
                                    .px_2()
                                    .py_1()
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
