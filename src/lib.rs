//! mediadiff: finds duplicate images in a folder (the same picture in another format,
//! compression or size) with as few false positives as possible.
//!
//! Everything testable lives here; `main.rs` is a thin shell.

#![deny(unsafe_code)]

pub mod format;
pub mod paths;
pub mod scan;
