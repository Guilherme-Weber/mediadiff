//! mediadiff: finds duplicate images in a folder (the same picture in another format,
//! compression or size) with as few false positives as possible.
//!
//! Everything testable lives here; `main.rs` is a thin shell.

#![deny(unsafe_code)]

pub mod actions;
pub mod cache;
pub mod comparer;
pub mod decode;
pub mod embed;
pub mod engine;
pub mod exact;
pub mod features;
pub mod format;
#[cfg(feature = "ui-gpui")]
pub mod gpui_ui;
pub mod groups;
#[cfg(feature = "ui-slint")]
pub mod gui;
pub mod header;
pub mod i18n;
pub mod knn;
pub mod paths;
pub mod phash;
pub mod read;
#[cfg(windows)]
pub mod recycle;
pub mod report;
pub mod scan;
pub mod session;
pub mod verify;
#[cfg(windows)]
pub mod wic;
#[cfg(windows)]
pub mod win;
pub mod workspace;
