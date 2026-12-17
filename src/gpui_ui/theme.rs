//! Theme setup for the GPUI Kit desktop front end (ADR 0002).
//!
//! Applies the Windows 11 Dark Fluent palette shared with `mediaopti` (`#202020` window canvas,
//! `#2B2B2B` elevated cards, `#1C1C1C` inset wells, `#60CDFF` accent, `#6CCB5F` keep/success,
//! `#FCE100` caution/yellow, `#FF99A4` discard/critical) onto `cx.theme()` so all UI widgets
//! resolve colors semantically without inline hex literals.

use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::{App, Hsla, px, rgb, rgba};

fn hex(v: u32) -> Hsla {
    rgb(v).into()
}

fn hexa(v: u32) -> Hsla {
    rgba(v).into()
}

/// Activates the `mediaopti` Windows 11 Dark Fluent palette on application startup.
pub fn apply_dark_theme(cx: &mut App) {
    Theme::change(ThemeMode::Dark, None, cx);
    Theme::update(cx, |theme| {
        theme.radius = px(8.0);
        theme.radius_lg = px(8.0);

        let c = &mut theme.colors;
        // Core surfaces (mediaopti Windows 11 dark tokens)
        c.background = hex(0x202020);
        c.sidebar = hex(0x202020);
        c.sidebar_border = hex(0x333333);
        c.sidebar_foreground = hex(0xFFFFFF);
        c.sidebar_accent = hexa(0xFFFFFF12);
        c.sidebar_accent_foreground = hex(0xFFFFFF);
        c.sidebar_primary = hex(0x60CDFF);
        c.sidebar_primary_foreground = hex(0x111111);
        c.group_box = hex(0x2B2B2B);
        c.group_box_foreground = hex(0xFFFFFF);
        c.muted = hex(0x1C1C1C);
        c.muted_foreground = hexa(0xFFFFFFA8);
        c.border = hex(0x383838);
        c.window_border = hex(0x383838);
        c.title_bar = hex(0x202020);
        c.title_bar_border = hex(0x333333);
        c.status_bar = hex(0x202020);
        c.status_bar_border = hex(0x333333);
        c.popover = hex(0x2B2B2B);
        c.popover_foreground = hex(0xFFFFFF);
        c.input = hex(0x1C1C1C);

        // Text
        c.foreground = hex(0xFFFFFF);

        // Lists
        c.list = hex(0x252525);
        c.list_even = hex(0x282828);
        c.list_hover = hex(0x323232);
        c.list_active = hex(0x27353D);
        c.list_active_border = hex(0x60CDFF);
        c.list_highlight_foreground = hex(0x60CDFF);

        // Primary accent (#60CDFF / hover #99EBFF)
        c.primary = hex(0x60CDFF);
        c.primary_hover = hex(0x99EBFF);
        c.primary_active = hex(0x4CC2FF);
        c.primary_foreground = hex(0x111111);
        c.accent = hexa(0xFFFFFF12);
        c.accent_foreground = hex(0xFFFFFF);
        c.link = hex(0x60CDFF);
        c.link_hover = hex(0x99EBFF);
        c.link_active = hex(0x4CC2FF);
        c.progress_bar = hex(0x60CDFF);
        c.ring = hex(0x60CDFF);

        // Secondary & neutral buttons
        c.secondary = hex(0x333333);
        c.secondary_hover = hex(0x3D3D3D);
        c.secondary_active = hex(0x2A2A2A);
        c.secondary_foreground = hex(0xFFFFFF);
        c.button = hex(0x333333);
        c.button_hover = hex(0x3D3D3D);
        c.button_active = hex(0x2A2A2A);
        c.button_foreground = hex(0xFFFFFF);
        c.button_primary = hex(0x60CDFF);
        c.button_primary_hover = hex(0x99EBFF);
        c.button_primary_active = hex(0x4CC2FF);
        c.button_primary_foreground = hex(0x111111);

        // Semantic tones: Keep/Success (#6CCB5F), Caution/Yellow (#FCE100), Discard/Critical (#FF99A4)
        c.success = hex(0x6CCB5F);
        c.success_hover = hex(0x82D677);
        c.success_active = hex(0x5BBF4E);
        c.success_foreground = hex(0x111111);
        c.button_success = hex(0x6CCB5F);
        c.button_success_hover = hex(0x82D677);
        c.button_success_active = hex(0x5BBF4E);
        c.button_success_foreground = hex(0x111111);

        c.warning = hex(0xFCE100);
        c.warning_hover = hex(0xFDE94D);
        c.warning_active = hex(0xE0C800);
        c.warning_foreground = hex(0x111111);
        c.button_warning = hex(0xFCE100);
        c.button_warning_hover = hex(0xFDE94D);
        c.button_warning_active = hex(0xE0C800);
        c.button_warning_foreground = hex(0x111111);

        c.danger = hex(0xFF99A4);
        c.danger_hover = hex(0xFFB3BC);
        c.danger_active = hex(0xE67E8A);
        c.danger_foreground = hex(0x111111);
        c.button_danger = hex(0xD95360);
        c.button_danger_hover = hex(0xE56975);
        c.button_danger_active = hex(0xC24350);
        c.button_danger_foreground = hex(0xFFFFFF);

        c.info = hex(0x60CDFF);
        c.info_hover = hex(0x99EBFF);
        c.info_active = hex(0x4CC2FF);
        c.info_foreground = hex(0x111111);

        // Scrollbars
        c.scrollbar = hexa(0x00000000);
        c.scrollbar_thumb = hexa(0xFFFFFF40);
        c.scrollbar_thumb_hover = hexa(0xFFFFFF66);
    });
}
