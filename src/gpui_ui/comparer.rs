//! GPU image comparer pane: Side-by-Side (strict 50/50), Blink A/B (click-to-swap without
//! conflicting with drag pan), Diff map, Check crop (Yellow alerts), mouse-wheel zoom,
//! synchronized drag pan, and virtualized Green group member rows.

use std::ops::Range;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress as UiProgress;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Selectable as _, Sizable as _, StyledExt as _, h_flex,
    v_flex,
};
use gpui_kit::{
    Context, ImageSource, InteractiveElement as _, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ObjectFit, ParentElement as _, RenderImage, ScrollEvent,
    SharedString, StatefulInteractiveElement as _, Styled as _, StyledImage as _, div, img, px,
    relative, uniform_list,
};

use crate::comparer::{CompareMode, ZoomState};
use crate::i18n;
use crate::paths::path_key;
use crate::session::Decision;

use super::{NavTab, WorkspaceView};

/// Renders an image inside a clipped viewport well using GPU-native scale/translate transforms
/// (`ZoomState::gpu_quad_transform`) so pan and zoom never re-slice pixels or re-upload textures.
fn zoomed_image_well(tex: Option<std::sync::Arc<RenderImage>>, zoom: ZoomState) -> gpui_kit::Div {
    let (scale, left_frac, top_frac) = zoom.gpu_quad_transform();
    if scale <= 1.01 {
        div()
            .flex_1()
            .min_h_0()
            .flex()
            .items_center()
            .justify_center()
            .children(tex.map(|ri| {
                img(ImageSource::Render(ri))
                    .size_full()
                    .object_fit(ObjectFit::Contain)
            }))
    } else {
        div()
            .flex_1()
            .min_h_0()
            .relative()
            .overflow_hidden()
            .children(tex.map(|ri| {
                div()
                    .absolute()
                    .left(relative(left_frac))
                    .top(relative(top_frac))
                    .w(relative(scale))
                    .h(relative(scale))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        img(ImageSource::Render(ri))
                            .size_full()
                            .object_fit(ObjectFit::Contain),
                    )
            }))
    }
}

/// Renders the right-hand comparer workspace (toolbar, viewport, reason bar, and Green member list).
pub fn render_comparer_pane(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let labels = i18n::labels(view.ws.lang);
    let theme = cx.theme();
    let mode = view.ws.compare_mode;
    let bg_card = theme.group_box;
    let bg_well = theme.muted;
    let border = theme.border;
    let muted_fg = theme.muted_foreground;
    let accent = theme.primary;
    let warn = theme.warning;
    let zoom_label = format!("{:.0}%", view.ws.zoom.zoom * 100.0);
    let is_yellow = view.active_tab == NavTab::Yellow;

    let mut left_tools = h_flex()
        .flex_wrap()
        .min_w_0()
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
        );

    if is_yellow {
        left_tools = left_tools.child(
            Button::new("btn-check-crop")
                .small()
                .label(labels.btn_check_crop)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.check_crop_active_alert(cx);
                })),
        );
    }

    let ab_hint = if view.ws.lang == crate::i18n::Lang::PtBr {
        "Esq.: B · Dir.: A"
    } else {
        "Left: B · Right: A"
    };
    let toolbar = h_flex()
        .flex_wrap()
        .justify_between()
        .items_center()
        .gap_2()
        .child(left_tools)
        .child(
            h_flex()
                .items_center()
                .gap_2()
                .child(div().text_xs().text_color(muted_fg).child(ab_hint))
                .child(
                    h_flex()
                        .gap_1()
                        .child(
                            Button::new("zoom-out")
                                .small()
                                .label(labels.zoom_out)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.zoom_out(cx);
                                })),
                        )
                        .child(
                            Button::new("zoom-reset")
                                .small()
                                .label(zoom_label)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.zoom_reset(cx);
                                })),
                        )
                        .child(
                            Button::new("zoom-in")
                                .small()
                                .label(labels.zoom_in)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.zoom_in(cx);
                                })),
                        )
                        .child(
                            Button::new("btn-reviewed")
                                .small()
                                .label(labels.btn_reviewed)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_reviewed(cx);
                                })),
                        ),
                ),
        );

    let viewport = match mode {
        CompareMode::SideBySide => h_flex()
            .id("sbs-viewport")
            .flex_1()
            .min_h_0()
            .p_2()
            .gap_2()
            .rounded_sm()
            .bg(bg_well)
            .border_1()
            .border_color(border)
            .on_scroll(cx.listener(on_viewport_scroll))
            .on_mouse_down(MouseButton::Left, cx.listener(on_viewport_mouse_down))
            .on_mouse_move(cx.listener(on_viewport_mouse_move))
            .on_mouse_up(MouseButton::Left, cx.listener(on_viewport_mouse_up))
            .child(
                v_flex()
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .gap_1()
                    .child(zoomed_image_well(view.left_img.clone(), view.ws.zoom))
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1p5()
                            .child(
                                div()
                                    .px_1p5()
                                    .py_0p5()
                                    .rounded_xs()
                                    .bg(bg_card)
                                    .border_1()
                                    .border_color(accent)
                                    .text_xs()
                                    .font_semibold()
                                    .text_color(accent)
                                    .child("A"),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .truncate()
                                    .child(view.left_caption.clone()),
                            ),
                    ),
            )
            .child(div().w(px(1.0)).h_full().bg(border))
            .child(
                v_flex()
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .gap_1()
                    .child(zoomed_image_well(view.right_img.clone(), view.ws.zoom))
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1p5()
                            .child(
                                div()
                                    .px_1p5()
                                    .py_0p5()
                                    .rounded_xs()
                                    .bg(bg_card)
                                    .border_1()
                                    .border_color(warn)
                                    .text_xs()
                                    .font_semibold()
                                    .text_color(warn)
                                    .child("B"),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .truncate()
                                    .child(view.right_caption.clone()),
                            ),
                    ),
            )
            .into_any_element(),
        CompareMode::BlinkA | CompareMode::BlinkB => {
            let is_a = mode == CompareMode::BlinkA;
            let active_tex = if is_a {
                view.left_img.clone()
            } else {
                view.right_img.clone()
            };
            let caption = if is_a {
                format!("[A ⇄ B] {}", view.left_caption)
            } else {
                format!("[B ⇄ A] {}", view.right_caption)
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
                .on_scroll(cx.listener(on_viewport_scroll))
                .on_mouse_down(MouseButton::Left, cx.listener(on_viewport_mouse_down))
                .on_mouse_move(cx.listener(on_viewport_mouse_move))
                .on_mouse_up(MouseButton::Left, cx.listener(on_blink_mouse_up))
                .child(zoomed_image_well(active_tex, view.ws.zoom))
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
            .id("diff-viewport")
            .flex_1()
            .min_h_0()
            .p_2()
            .gap_1()
            .rounded_sm()
            .bg(bg_well)
            .border_1()
            .border_color(border)
            .on_scroll(cx.listener(on_viewport_scroll))
            .on_mouse_down(MouseButton::Left, cx.listener(on_viewport_mouse_down))
            .on_mouse_move(cx.listener(on_viewport_mouse_move))
            .on_mouse_up(MouseButton::Left, cx.listener(on_viewport_mouse_up))
            .child(zoomed_image_well(view.diff_img.clone(), view.ws.zoom))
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
            view.preview_loading
                .then(|| UiProgress::new("preview-loading").xsmall().loading(true)),
        )
        .child(viewport)
        .child(
            div()
                .text_xs()
                .text_color(muted_fg)
                .truncate()
                .child(view.compare_reason.clone()),
        );

    let member_count = match view.active_tab {
        NavTab::Green if view.ws.selected_green.is_some() => view.active_flat_copies.len(),
        NavTab::Yellow if view.ws.active_yellow_group().is_some() => view.active_yellow_flat.len(),
        _ => 0,
    };

    if member_count > 0 {
        let member_list = div()
            .relative()
            .size_full()
            .child(
                uniform_list(
                    "gpui-active-members",
                    member_count,
                    cx.processor(move |this, range: Range<usize>, _window, cx| {
                        let is_green_tab = this.active_tab == NavTab::Green;
                        let Some(gid) = (if is_green_tab {
                            this.ws
                                .selected_green
                                .and_then(|gi| this.ws.green_groups.get(gi))
                                .map(|g| g.id)
                        } else {
                            this.ws.active_yellow_group().map(|g| g.id)
                        }) else {
                            return Vec::new();
                        };
                        let slots = if is_green_tab {
                            &this.active_flat_copies
                        } else {
                            &this.active_yellow_flat
                        };
                        let (active_left, active_sel) = if is_green_tab {
                            (this.ws.selected_left_member, this.ws.selected_member)
                        } else {
                            (
                                this.ws.selected_yellow_left_member,
                                this.ws.selected_yellow_member,
                            )
                        };
                        let l = i18n::labels(this.ws.lang);
                        let theme = cx.theme();
                        let active_bg = theme.list_active;
                        let transparent = theme.transparent;
                        let accent = theme.primary;
                        let warn_c = theme.warning;
                        let success = theme.success;
                        let danger = theme.danger;
                        let card_bg = theme.group_box;
                        let fg = theme.foreground;
                        let muted = theme.muted_foreground;

                        let mut rows = Vec::with_capacity(range.len());
                        for midx in range {
                            let Some(slot) = slots.get(midx) else {
                                continue;
                            };
                            let pk = path_key(&slot.path);
                            let disposed = this.ws.disposed_keys.contains(&pk);
                            let dec = if is_green_tab {
                                this.ws.decisions.get(&(gid, pk.clone())).copied()
                            } else {
                                this.ws.yellow_decisions.get(&(gid, pk.clone())).copied()
                            }
                            .unwrap_or(Decision::Undecided);
                            let other_tab_discard = if is_green_tab {
                                this.ws.is_discarded_in_yellow(&pk)
                            } else {
                                this.ws.is_discarded_in_green(&pk)
                            };
                            let is_sel = midx == active_sel;
                            let is_left = midx == active_left;
                            let prefix = if is_green_tab { "g" } else { "y" };
                            let row_id =
                                SharedString::from(format!("member-row-{prefix}-{gid}-{pk}"));
                            let keep_id =
                                SharedString::from(format!("member-keep-{prefix}-{gid}-{pk}"));
                            let disc_id =
                                SharedString::from(format!("member-disc-{prefix}-{gid}-{pk}"));

                            let stripe_color = if disposed {
                                muted
                            } else {
                                match dec {
                                    Decision::Keep => success,
                                    Decision::Discard => danger,
                                    Decision::Undecided => transparent,
                                }
                            };
                            // The filled button already shows this copy's own decision.
                            let status_pill: Option<(&'static str, _)> = if disposed {
                                Some((l.pill_disposed, muted))
                            } else if dec == Decision::Undecided && other_tab_discard {
                                Some((l.pill_discard, warn_c))
                            } else {
                                None
                            };
                            let slot_tag: Option<(&'static str, _)> = if is_left {
                                Some(("A", accent))
                            } else if is_sel {
                                Some(("B", warn_c))
                            } else {
                                None
                            };
                            let next_keep = if dec == Decision::Keep {
                                Decision::Undecided
                            } else {
                                Decision::Keep
                            };
                            let next_disc = if dec == Decision::Discard {
                                Decision::Undecided
                            } else {
                                Decision::Discard
                            };

                            let mut keep_btn = Button::new(keep_id)
                                .small()
                                .min_w(px(88.0))
                                .label(l.btn_keep)
                                .disabled(disposed)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.set_member_decision(midx, next_keep, cx);
                                }));
                            if !disposed && dec == Decision::Keep {
                                keep_btn = keep_btn.success();
                            }

                            let mut disc_btn = Button::new(disc_id)
                                .small()
                                .min_w(px(88.0))
                                .label(l.btn_discard)
                                .disabled(disposed)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.set_member_decision(midx, next_disc, cx);
                                }));
                            if !disposed && dec == Decision::Discard {
                                disc_btn = disc_btn.danger();
                            }

                            let info_area = h_flex()
                                .id(row_id)
                                .flex_1()
                                .h_full()
                                .min_w_0()
                                .overflow_hidden()
                                .items_center()
                                .gap_2()
                                .child(div().w(px(3.0)).h(px(24.0)).rounded_xs().bg(stripe_color))
                                .children(slot_tag.map(|(tag, col)| {
                                    div()
                                        .px_1p5()
                                        .py_0p5()
                                        .rounded_xs()
                                        .bg(card_bg)
                                        .border_1()
                                        .border_color(col)
                                        .text_xs()
                                        .font_semibold()
                                        .text_color(col)
                                        .child(tag)
                                }))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(if disposed {
                                            muted
                                        } else if slot.is_reference {
                                            accent
                                        } else {
                                            muted
                                        })
                                        .child(format!("[{}]", slot.relation)),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w(px(80.0))
                                        .text_xs()
                                        .text_color(if disposed || dec == Decision::Discard {
                                            muted
                                        } else {
                                            fg
                                        })
                                        .truncate()
                                        // The end of a path is the file name.
                                        .text_ellipsis_middle()
                                        .child(slot.path.display().to_string()),
                                )
                                .child(
                                    div()
                                        .min_w_0()
                                        .truncate()
                                        .text_xs()
                                        .text_color(muted)
                                        .child(slot.meta.clone()),
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_member_compare(midx, cx);
                                }))
                                .on_mouse_down(
                                    MouseButton::Right,
                                    cx.listener(move |this, _, _, cx| {
                                        this.select_member_compare_a(midx, cx);
                                    }),
                                );

                            rows.push(
                                h_flex()
                                    .w_full()
                                    .h(px(40.0))
                                    .items_center()
                                    .pl_2()
                                    // Keeps the buttons clear of the scrollbar.
                                    .pr_4()
                                    .gap_2()
                                    .rounded_sm()
                                    .bg(if is_sel || is_left {
                                        active_bg
                                    } else {
                                        transparent
                                    })
                                    .border_1()
                                    .border_color(if is_left {
                                        accent
                                    } else if is_sel {
                                        warn_c
                                    } else {
                                        transparent
                                    })
                                    .child(info_area)
                                    .child(
                                        h_flex()
                                            .flex_shrink_0()
                                            .items_center()
                                            .gap_1p5()
                                            .children(status_pill.map(|(pill_txt, col)| {
                                                div()
                                                    .px_1p5()
                                                    .py_0p5()
                                                    .rounded_xs()
                                                    .bg(card_bg)
                                                    .border_1()
                                                    .border_color(col)
                                                    .text_xs()
                                                    .font_semibold()
                                                    .text_color(col)
                                                    .child(pill_txt)
                                            }))
                                            .child(keep_btn)
                                            .child(disc_btn),
                                    ),
                            );
                        }
                        rows
                    }),
                )
                .track_scroll(&view.member_scroll)
                .size_full(),
            )
            .vertical_scrollbar(&view.member_scroll);

        pane = pane.child(
            div()
                .h(px(176.0))
                .p_1()
                .rounded_sm()
                .bg(bg_well)
                .border_1()
                .border_color(border)
                .child(member_list),
        );
    }

    pane
}

fn on_viewport_scroll(
    this: &mut WorkspaceView,
    event: &ScrollEvent,
    _window: &mut gpui_kit::Window,
    cx: &mut Context<WorkspaceView>,
) {
    let dy = f32::from(event.delta.pixel_delta(px(24.0)).y);
    if dy > 0.0 {
        this.zoom_in(cx);
    } else if dy < 0.0 {
        this.zoom_out(cx);
    }
}

fn on_viewport_mouse_down(
    this: &mut WorkspaceView,
    event: &MouseDownEvent,
    _window: &mut gpui_kit::Window,
    _cx: &mut Context<WorkspaceView>,
) {
    this.pan_dragging = true;
    this.pan_did_drag = false;
    this.pan_last_pos = Some(event.position);
}

fn on_viewport_mouse_move(
    this: &mut WorkspaceView,
    event: &MouseMoveEvent,
    _window: &mut gpui_kit::Window,
    cx: &mut Context<WorkspaceView>,
) {
    if !this.pan_dragging {
        return;
    }
    if event.pressed_button != Some(MouseButton::Left) {
        this.pan_dragging = false;
        this.pan_last_pos = None;
        return;
    }
    if let Some(prev) = this.pan_last_pos {
        let dx_px = f32::from(prev.x - event.position.x);
        let dy_px = f32::from(prev.y - event.position.y);
        if dx_px.abs() > 2.0 || dy_px.abs() > 2.0 {
            this.pan_did_drag = true;
            this.pan_last_pos = Some(event.position);
            // Normalize pan step against a nominal 512 px viewport width so drag speed feels
            // consistent at every zoom level.
            this.pan_by(dx_px / 512.0, dy_px / 512.0, cx);
        }
    }
}

fn on_viewport_mouse_up(
    this: &mut WorkspaceView,
    _event: &MouseUpEvent,
    _window: &mut gpui_kit::Window,
    _cx: &mut Context<WorkspaceView>,
) {
    this.pan_dragging = false;
    this.pan_last_pos = None;
}

fn on_blink_mouse_up(
    this: &mut WorkspaceView,
    _event: &MouseUpEvent,
    _window: &mut gpui_kit::Window,
    cx: &mut Context<WorkspaceView>,
) {
    let was_drag = this.pan_did_drag;
    this.pan_dragging = false;
    this.pan_did_drag = false;
    this.pan_last_pos = None;
    if !was_drag {
        this.toggle_blink(cx);
    }
}
