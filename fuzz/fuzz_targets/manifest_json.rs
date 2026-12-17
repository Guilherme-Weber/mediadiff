#![no_main]

use std::io;
use std::path::{Component, Path, PathBuf};

use libfuzzer_sys::fuzz_target;
use mediadiff::actions::{self, ActionBackend, ActionKind, VolumeQuota};

struct CheckingNoopBackend {
    allow_moves: bool,
}

impl ActionBackend for CheckingNoopBackend {
    fn recycle_bin_quota(&self, _path: &Path) -> io::Result<VolumeQuota> {
        Ok(VolumeQuota {
            supported: false,
            available_bytes: 0,
        })
    }

    fn verify_file_hash(&self, _path: &Path) -> io::Result<Option<(u64, [u8; 32])>> {
        Ok(None)
    }

    fn send_to_recycle_bin(&self, _path: &Path) -> io::Result<()> {
        Ok(())
    }

    fn move_safe(&self, _src: &Path, dst: &Path, _expected_hash: &[u8; 32]) -> io::Result<PathBuf> {
        Ok(dst.to_path_buf())
    }

    fn restore_exact(&self, dst: &Path, src: &Path, _expected_hash: &[u8; 32]) -> io::Result<bool> {
        assert!(
            self.allow_moves,
            "restore_exact called for non-MoveTo manifest"
        );
        assert!(dst.is_absolute() && src.is_absolute());
        assert!(!dst.components().any(|c| matches!(c, Component::ParentDir)));
        assert!(!src.components().any(|c| matches!(c, Component::ParentDir)));
        Ok(false)
    }

    fn remove_empty_parents(&self, _start_dir: &Path, _stop_at: &Path) {}
}

fuzz_target!(|data: &[u8]| {
    if let Ok(manifest) = actions::parse_manifest_bytes(data) {
        let allow_moves =
            matches!(manifest.action, ActionKind::MoveTo { .. }) && !manifest.roots.is_empty();
        let backend = CheckingNoopBackend { allow_moves };
        let _ = actions::undo_manifest(&backend, &manifest);
    }
});
