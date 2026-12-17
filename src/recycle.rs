//! Windows Shell & FileSystem helpers for Stage 5 safe actions:
//! - Volume Recycle Bin support & quota query (`GetDriveTypeW`, `SHQueryRecycleBinW`,
//!   `GetVolumeNameForVolumeMountPointW`, `RegGetValueW`, `GetDiskFreeSpaceExW`).
//! - Safe Recycle Bin send via COM `IFileOperation` with `FOFX_RECYCLEONDELETE` (refuses
//!   silent fallback to permanent deletion).
//! - Atomic same-volume move without overwrite (`MoveFileW` — fails with `ERROR_ALREADY_EXISTS`
//!   if the target exists and `ERROR_NOT_SAME_DEVICE` across volumes).
//!
//! All `unsafe` FFI calls are isolated here with per-block `// SAFETY:` comments.
#![expect(
    unsafe_code,
    reason = "Windows Shell IFileOperation, Recycle Bin quota, and MoveFileW FFI"
)]

use std::io;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

use windows::Win32::Foundation::{
    ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS, ERROR_NOT_SAME_DEVICE, RPC_E_CHANGED_MODE,
};
use windows::Win32::Storage::FileSystem::{
    GetDiskFreeSpaceExW, GetDriveTypeW, GetVolumeNameForVolumeMountPointW, MoveFileW,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW,
};
use windows::Win32::UI::Shell::{
    FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT, FOFX_RECYCLEONDELETE,
    FileOperation, IFileOperation, IShellItem, SHCreateItemFromParsingName, SHQUERYRBINFO,
    SHQueryRecycleBinW,
};
use windows::core::PCWSTR;

/// Windows `DRIVE_FIXED` constant returned by `GetDriveTypeW`.
const DRIVE_FIXED: u32 = 3;

/// Recycle Bin capacity & support status for one Windows volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecycleBinStatus {
    /// True only on local fixed volumes that support the Recycle Bin (false on network shares,
    /// removable media, CD-ROM, or when `NukeOnDelete` is enabled for the volume).
    pub supported: bool,
    /// Bytes currently held in this volume's Recycle Bin.
    pub used_bytes: u64,
    /// Configured or Windows-default maximum capacity of this volume's Recycle Bin in bytes.
    pub max_bytes: u64,
    /// Remaining Recycle Bin quota (`max_bytes.saturating_sub(used_bytes)`).
    pub available_bytes: u64,
}

/// Outcome of [`move_no_overwrite`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicMoveOutcome {
    Moved,
    AlreadyExists,
    CrossDevice,
}

fn to_wide_null(path: &Path) -> Vec<u16> {
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    wide.push(0);
    wide
}

fn wide_str(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Extracts the Windows root mount path with trailing backslash (e.g. `F:\`) from an absolute path.
/// Returns `None` for UNC network paths (`\\server\share`) or relative paths.
#[must_use]
pub fn local_volume_root(path: &Path) -> Option<String> {
    let s = path.to_string_lossy();
    let trimmed = s.strip_prefix(r"\\?\").unwrap_or(&s);
    if trimmed.starts_with(r"\\") {
        return None;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = bytes[0].to_ascii_uppercase() as char;
        return Some(format!("{drive}:\\"));
    }
    None
}

/// Queries Recycle Bin support, current usage, and quota on the volume holding `path`.
///
/// Network shares (`\\server\share`) and non-fixed drives return `supported = false`.
///
/// # Errors
/// Returns `io::Error` if the volume status cannot be queried on a local fixed drive.
pub fn recycle_bin_status(path: &Path) -> io::Result<RecycleBinStatus> {
    let Some(root_str) = local_volume_root(path) else {
        return Ok(RecycleBinStatus {
            supported: false,
            used_bytes: 0,
            max_bytes: 0,
            available_bytes: 0,
        });
    };
    let root_w = wide_str(&root_str);

    // SAFETY: `root_w` is a valid NUL-terminated UTF-16 string.
    let drive_type = unsafe { GetDriveTypeW(PCWSTR(root_w.as_ptr())) };
    if drive_type != DRIVE_FIXED {
        return Ok(RecycleBinStatus {
            supported: false,
            used_bytes: 0,
            max_bytes: 0,
            available_bytes: 0,
        });
    }

    // Query current Recycle Bin usage on this volume.
    let mut info = SHQUERYRBINFO {
        cbSize: u32::try_from(size_of::<SHQUERYRBINFO>()).unwrap_or(0),
        ..SHQUERYRBINFO::default()
    };
    // SAFETY: `root_w` is NUL-terminated and `info.cbSize` is initialized to the struct size.
    unsafe { SHQueryRecycleBinW(PCWSTR(root_w.as_ptr()), &raw mut info) }
        .map_err(|e| io::Error::other(format!("SHQueryRecycleBinW({root_str}): {e}")))?;
    let used_bytes = u64::try_from(info.i64Size).unwrap_or(0);

    // Query total and free bytes on the volume.
    let mut free_avail = 0u64;
    let mut total_bytes = 0u64;
    let mut total_free = 0u64;
    // SAFETY: `root_w` is NUL-terminated and all output pointers are valid stack locals.
    unsafe {
        GetDiskFreeSpaceExW(
            PCWSTR(root_w.as_ptr()),
            Some(&raw mut free_avail),
            Some(&raw mut total_bytes),
            Some(&raw mut total_free),
        )
    }
    .map_err(|e| io::Error::other(format!("GetDiskFreeSpaceExW({root_str}): {e}")))?;

    // Check Group Policy `NoRecycleFiles` (disables Recycle Bin globally across volumes).
    let policy_subkey = wide_str(r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer");
    let no_recycle_val = wide_str("NoRecycleFiles");
    let policy_disabled = read_reg_dword(HKEY_CURRENT_USER, &policy_subkey, &no_recycle_val)
        .is_some_and(|v| v != 0)
        || read_reg_dword(HKEY_LOCAL_MACHINE, &policy_subkey, &no_recycle_val)
            .is_some_and(|v| v != 0);

    // Check Explorer's per-volume Recycle Bin registry settings (`NukeOnDelete`, `MaxCapacity`).
    let (nuke_on_delete, reg_max_mib) = query_bitbucket_registry(&root_w);
    if policy_disabled || nuke_on_delete {
        return Ok(RecycleBinStatus {
            supported: false,
            used_bytes,
            max_bytes: 0,
            available_bytes: 0,
        });
    }

    let max_bytes = match reg_max_mib {
        Some(mib) => u64::from(mib).saturating_mul(1024 * 1024),
        None => default_windows_recycle_quota(total_bytes),
    };
    // Same-volume recycling is a metadata rename into `$Recycle.Bin`, so volume free space does
    // not bound the batch size beyond the configured Recycle Bin quota.
    let available_bytes = max_bytes.saturating_sub(used_bytes);

    Ok(RecycleBinStatus {
        supported: true,
        used_bytes,
        max_bytes,
        available_bytes,
    })
}

/// Windows Vista+ default Recycle Bin capacity heuristic when Explorer has not written an explicit
/// `MaxCapacity` DWORD: 10% of the first 40 GiB plus 5% of volume capacity above 40 GiB.
#[must_use]
pub const fn default_windows_recycle_quota(volume_bytes: u64) -> u64 {
    const FORTY_GIB: u64 = 40 * 1024 * 1024 * 1024;
    if volume_bytes <= FORTY_GIB {
        volume_bytes / 10
    } else {
        (FORTY_GIB / 10) + ((volume_bytes - FORTY_GIB) / 20)
    }
}

fn query_bitbucket_registry(root_w: &[u16]) -> (bool, Option<u32>) {
    let mut vol_buf = [0u16; 64];
    // SAFETY: `root_w` is NUL-terminated and `vol_buf` is a writable UTF-16 buffer of length 64.
    let ok = unsafe { GetVolumeNameForVolumeMountPointW(PCWSTR(root_w.as_ptr()), &mut vol_buf) };
    if ok.is_err() {
        return (false, None);
    }
    let len = vol_buf
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(vol_buf.len());
    let vol_str = String::from_utf16_lossy(&vol_buf[..len]);
    // Extract `{GUID}` from `\\?\Volume{GUID}\`.
    let Some(start) = vol_str.find('{') else {
        return (false, None);
    };
    let Some(end) = vol_str[start..].find('}') else {
        return (false, None);
    };
    let guid = &vol_str[start..=start + end];
    let subkey = wide_str(&format!(
        r"Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket\Volume\{guid}"
    ));

    let nuke = read_reg_dword(HKEY_CURRENT_USER, &subkey, &wide_str("NukeOnDelete"))
        .is_some_and(|v| v != 0);
    let max_mib = read_reg_dword(HKEY_CURRENT_USER, &subkey, &wide_str("MaxCapacity"));
    (nuke, max_mib)
}

fn read_reg_dword(hive: HKEY, subkey: &[u16], value: &[u16]) -> Option<u32> {
    let mut data: u32 = 0;
    let mut size: u32 = u32::try_from(size_of::<u32>()).ok()?;
    // SAFETY: `subkey` and `value` are NUL-terminated UTF-16; `data` is a 4-byte aligned DWORD.
    let status = unsafe {
        RegGetValueW(
            hive,
            PCWSTR(subkey.as_ptr()),
            PCWSTR(value.as_ptr()),
            RRF_RT_REG_DWORD,
            None,
            Some((&raw mut data).cast()),
            Some(&raw mut size),
        )
    };
    status.is_ok().then_some(data)
}

/// Sends `path` to the Windows Recycle Bin using COM `IFileOperation` with `FOFX_RECYCLEONDELETE`.
///
/// Unlike `SHFileOperationW`, `FOFX_RECYCLEONDELETE` refuses to fall back to permanent deletion
/// if the Recycle Bin cannot accept the file.
///
/// # Errors
/// Returns `io::Error` if COM initialization, item creation, or the Recycle Bin operation fails.
pub fn send_to_recycle_bin(path: &Path) -> io::Result<()> {
    let abs = std::path::absolute(path)?;
    // `SHCreateItemFromParsingName` rejects verbatim `\\?\` paths on some Windows builds when
    // the stripped path fits within `MAX_PATH - 1` (259 UTF-16 code units).
    let mut wide = to_wide_null(&abs);
    let prefix: [u16; 4] = [
        u16::from(b'\\'),
        u16::from(b'\\'),
        u16::from(b'?'),
        u16::from(b'\\'),
    ];
    if wide.starts_with(&prefix) && wide.len() - 4 <= 260 {
        wide.drain(..4);
    }

    // SAFETY: `CoInitializeEx` initializes COM STA for this thread; balanced with `CoUninitialize`
    // only when `CoInitializeEx` succeeded. If this thread is already MTA (`RPC_E_CHANGED_MODE`),
    // run `IFileOperation` on a dedicated STA thread so Shell COM never runs on an MTA thread.
    let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    if hr == RPC_E_CHANGED_MODE {
        return std::thread::spawn(move || send_to_recycle_bin_sta(&wide))
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("Recycle Bin STA helper thread panicked")));
    }
    if hr.is_err() {
        return Err(io::Error::other(format!("CoInitializeEx failed: {hr:?}")));
    }

    struct ComGuard;
    impl Drop for ComGuard {
        fn drop(&mut self) {
            // SAFETY: `_guard` is declared before `op` and `item`; Rust drops locals in reverse
            // declaration order, so all COM interfaces are released before `CoUninitialize`.
            unsafe { CoUninitialize() };
        }
    }
    let _guard = ComGuard;
    perform_recycle_bin_op(&wide)
}

fn send_to_recycle_bin_sta(wide: &[u16]) -> io::Result<()> {
    // SAFETY: Fresh helper thread has no COM apartment yet; `CoInitializeEx` initializes STA and
    // `ComGuard` balances it after all COM interfaces drop.
    let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    if hr.is_err() {
        return Err(io::Error::other(format!(
            "CoInitializeEx (STA helper) failed: {hr:?}"
        )));
    }
    struct ComGuard;
    impl Drop for ComGuard {
        fn drop(&mut self) {
            // SAFETY: Balanced with `CoInitializeEx` above after COM objects drop.
            unsafe { CoUninitialize() };
        }
    }
    let _guard = ComGuard;
    perform_recycle_bin_op(wide)
}

fn perform_recycle_bin_op(wide: &[u16]) -> io::Result<()> {
    // SAFETY: Caller initialized an STA COM apartment on this thread; `FileOperation` is the
    // standard Windows Shell CLSID.
    let op: IFileOperation = unsafe { CoCreateInstance(&FileOperation, None, CLSCTX_ALL) }
        .map_err(|e| io::Error::other(format!("CoCreateInstance(FileOperation): {e}")))?;

    let flags =
        FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_NOERRORUI | FOF_SILENT | FOFX_RECYCLEONDELETE;
    // SAFETY: `op` is a valid `IFileOperation` instance.
    unsafe { op.SetOperationFlags(flags) }
        .map_err(|e| io::Error::other(format!("IFileOperation::SetOperationFlags: {e}")))?;

    // SAFETY: `wide` is a valid NUL-terminated UTF-16 path; `IShellItem` is requested.
    let item: IShellItem = unsafe { SHCreateItemFromParsingName(PCWSTR(wide.as_ptr()), None) }
        .map_err(|e| io::Error::other(format!("SHCreateItemFromParsingName: {e}")))?;

    // SAFETY: `op` and `item` are valid COM objects; no progress sink needed.
    unsafe { op.DeleteItem(&item, None) }
        .map_err(|e| io::Error::other(format!("IFileOperation::DeleteItem: {e}")))?;

    // SAFETY: `op` has one queued delete-to-recycle-bin operation.
    unsafe { op.PerformOperations() }
        .map_err(|e| io::Error::other(format!("IFileOperation::PerformOperations: {e}")))?;

    // SAFETY: queries whether any operation was aborted before completion.
    let aborted = unsafe { op.GetAnyOperationsAborted() }
        .map_err(|e| io::Error::other(format!("IFileOperation::GetAnyOperationsAborted: {e}")))?;
    if aborted.as_bool() {
        return Err(io::Error::other(
            "Recycle Bin operation was aborted (file was not permanently deleted)",
        ));
    }
    Ok(())
}

/// Atomically moves `src` to `dst` on the same volume without overwriting an existing file.
///
/// Returns `AtomicMoveOutcome::AlreadyExists` if `dst` already exists, or
/// `AtomicMoveOutcome::CrossDevice` if `src` and `dst` reside on different volumes (so the caller
/// must copy into a `create_new` file, verify BLAKE3, and then remove `src`).
///
/// # Errors
/// Returns `io::Error` for any other filesystem failure (permissions, missing source, etc.).
pub fn move_no_overwrite(src: &Path, dst: &Path) -> io::Result<AtomicMoveOutcome> {
    let src_w = to_wide_null(src);
    let dst_w = to_wide_null(dst);
    // SAFETY: both `src_w` and `dst_w` are valid NUL-terminated UTF-16 strings; `MoveFileW`
    // never replaces an existing destination file.
    let res = unsafe { MoveFileW(PCWSTR(src_w.as_ptr()), PCWSTR(dst_w.as_ptr())) };
    match res {
        Ok(()) => Ok(AtomicMoveOutcome::Moved),
        Err(e) => {
            let hr = e.code();
            if hr == ERROR_ALREADY_EXISTS.to_hresult() || hr == ERROR_FILE_EXISTS.to_hresult() {
                Ok(AtomicMoveOutcome::AlreadyExists)
            } else if hr == ERROR_NOT_SAME_DEVICE.to_hresult() {
                Ok(AtomicMoveOutcome::CrossDevice)
            } else {
                Err(io::Error::from(e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_root_handles_drive_and_rejects_unc() {
        assert_eq!(
            local_volume_root(Path::new(r"f:\USER\a.png")).as_deref(),
            Some(r"F:\")
        );
        assert_eq!(
            local_volume_root(Path::new(r"\\?\D:\mediadiff-test\a.png")).as_deref(),
            Some(r"D:\")
        );
        assert_eq!(local_volume_root(Path::new(r"\\server\share\a.png")), None);
        assert_eq!(local_volume_root(Path::new("relative.png")), None);
    }

    #[test]
    fn windows_default_quota_heuristic_matches_formula() {
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(default_windows_recycle_quota(20 * gib), 2 * gib);
        assert_eq!(default_windows_recycle_quota(40 * gib), 4 * gib);
        assert_eq!(default_windows_recycle_quota(100 * gib), 7 * gib);
    }

    #[test]
    fn move_no_overwrite_refuses_existing_target() {
        let dir = std::env::temp_dir().join(format!("mediadiff-move-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("src.bin");
        let dst = dir.join("dst.bin");
        {
            use std::io::Write;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&src)
                .unwrap()
                .write_all(b"hello")
                .unwrap();
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&dst)
                .unwrap()
                .write_all(b"existing")
                .unwrap();
        }
        assert_eq!(
            move_no_overwrite(&src, &dst).unwrap(),
            AtomicMoveOutcome::AlreadyExists
        );
        assert_eq!(std::fs::read(&dst).unwrap(), b"existing");
        let dst2 = dir.join("dst2.bin");
        assert_eq!(
            move_no_overwrite(&src, &dst2).unwrap(),
            AtomicMoveOutcome::Moved
        );
        assert_eq!(std::fs::read(&dst2).unwrap(), b"hello");

        #[expect(
            clippy::disallowed_methods,
            reason = "removes the test's own temp folder"
        )]
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
