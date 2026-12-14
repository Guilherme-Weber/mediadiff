//! mediadiff: finds duplicate images in a folder (the same picture in another format,
//! compression or size) with as few false positives as possible.
//!
//! Everything testable lives here; `main.rs` is a thin shell.

#![deny(unsafe_code)]

pub mod cache;
pub mod engine;
pub mod exact;
pub mod format;
pub mod paths;
pub mod read;
pub mod report;
pub mod scan;
#[cfg(windows)]
pub mod win;
