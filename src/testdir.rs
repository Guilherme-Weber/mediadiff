//! Temp folder of one test, removed when the test ends (also when it panics). Tests only.

use std::ops::Deref;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TestDir(PathBuf);

impl TestDir {
    pub(crate) fn new(tag: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("mediadiff-test-{tag}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Deref for TestDir {
    type Target = PathBuf;

    fn deref(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        #[expect(
            clippy::disallowed_methods,
            reason = "removes the test's own temp folder"
        )]
        let removed = std::fs::remove_dir_all(&self.0);
        // A file still open keeps the folder on Windows: fail instead of leaving it behind.
        if !std::thread::panicking() {
            removed.unwrap();
        }
    }
}
