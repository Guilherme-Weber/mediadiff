//! Theme setup for the GPUI Kit desktop front end (ADR 0002).
//!
//! All UI surfaces resolve colors semantically through `cx.theme()` rather than embedding raw hex
//! literals at component call sites.

use gpui_kit::App;
use gpui_kit::component::{Theme, ThemeMode};

/// Activates the built-in GPUI Kit dark theme on application startup.
pub fn apply_dark_theme(cx: &mut App) {
    Theme::change(ThemeMode::Dark, None, cx);
}
