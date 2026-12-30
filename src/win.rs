//! Windows-only OS helpers that `std` does not expose: directory listings with the file id
//! of each entry, the volume serial and file id of an open file, and detaching an owned console
//! window when launched via double-click, ending a child process together with this one, and
//! loading a library from a full path.
//!
//! The `unsafe` calls are `GetFileInformationByHandleEx` (records parsed from plain bytes with
//! bounds checks in [`parse_extd_dir_info`]), `GetConsoleProcessList`/`FreeConsole` (used only
//! when this process is the sole owner of its console), the job object calls, and
//! `LoadLibraryExW`.
#![expect(
    unsafe_code,
    reason = "GetFileInformationByHandleEx, GetConsoleProcessList, FreeConsole, job objects, and LoadLibraryExW have no safe bindings in std"
)]

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::process::Child;

use windows_sys::Win32::Foundation::{
    ERROR_INVALID_FUNCTION, ERROR_INVALID_PARAMETER, ERROR_NO_MORE_FILES, ERROR_NOT_SUPPORTED,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_BACKUP_SEMANTICS, FILE_ID_INFO, FileIdExtdDirectoryInfo,
    FileIdExtdDirectoryRestartInfo, FileIdInfo, GetFileInformationByHandleEx,
};
use windows_sys::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};

use crate::scan::{ATTR_DIRECTORY, EntryInfo, EntryKind, FileKey, is_link};

/// Size of the listing buffer: one call returns as many records as fit.
const LIST_BUF: usize = LIST_BUF_U32 as usize;

const LIST_BUF_U32: u32 = 64 * 1024;

/// The listing buffer, aligned for the `LARGE_INTEGER` fields of the records.
#[repr(C, align(8))]
struct ListBuf([u8; LIST_BUF]);

/// Loads the library at `path` for the rest of the process. Later loads by file name alone, such
/// as the imports of another library, then find this one.
///
/// # Errors
/// When `path` is not absolute or Windows refuses the library.
pub fn preload_library(path: &Path) -> io::Result<()> {
    if !path.is_absolute() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `wide` ends in a null and lives past the call; the reserved handle is null. Loading
    // runs the entry point of a library that the caller trusts. The module is never freed.
    let module = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            LOAD_WITH_ALTERED_SEARCH_PATH,
        )
    };
    if module.is_null() {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Puts `child` in a job that Windows ends when the returned handle closes, which also happens
/// when this process crashes or is killed and no destructor runs.
///
/// # Errors
/// When Windows refuses to create the job or to put the child in it.
pub fn kill_with_this_process(child: &Child) -> io::Result<OwnedHandle> {
    // SAFETY: both arguments may be null: default security (not inheritable) and no name.
    let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a valid handle just created, and nothing else owns it.
    let job = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    let size = u32::try_from(size_of_val(&info)).map_err(io::Error::other)?;
    // SAFETY: `job` is open; `info` is the struct this class reads, of exactly `size` bytes.
    let ok = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            (&raw const info).cast(),
            size,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `job` is open, and the process handle is open for the lifetime of `child`.
    let ok = unsafe { AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(job)
}

/// The volume serial and file id of an open file or folder. `None` when the volume does not
/// give them (FAT, some network shares).
#[must_use]
pub fn file_key(file: &File) -> Option<FileKey> {
    let mut info = FILE_ID_INFO::default();
    let size = u32::try_from(size_of::<FILE_ID_INFO>()).ok()?;
    // SAFETY: the handle is open for the lifetime of `file`; `info` is a FILE_ID_INFO of exactly
    // `size` bytes, the layout this information class writes.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&raw mut info).cast(),
            size,
        )
    };
    (ok != 0).then(|| FileKey {
        volume: info.VolumeSerialNumber,
        id: u128::from_le_bytes(info.FileId.Identifier),
    })
}

/// Lists `dir` with the file id of every entry. `Ok(None)` when the volume does not support
/// this listing (the caller falls back to `std::fs::read_dir`). `.` and `..` are left out.
///
/// # Errors
/// When the folder cannot be opened or listed.
pub fn list_dir(dir: &Path) -> io::Result<Option<Vec<EntryInfo>>> {
    let handle = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(dir)?;
    let Some(key) = file_key(&handle) else {
        return Ok(None);
    };
    let mut buf = Box::new(ListBuf([0; LIST_BUF]));
    let mut out = Vec::new();
    let mut first = true;
    loop {
        let class = if first {
            FileIdExtdDirectoryRestartInfo
        } else {
            FileIdExtdDirectoryInfo
        };
        // SAFETY: `buf` is a live, 8-aligned, writable buffer of LIST_BUF bytes owned by this
        // frame, and LIST_BUF is the size passed; the handle is open until `handle` drops.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                handle.as_raw_handle(),
                class,
                buf.0.as_mut_ptr().cast(),
                LIST_BUF_U32,
            )
        };
        if ok == 0 {
            let err = io::Error::last_os_error();
            let code = err.raw_os_error().and_then(|c| u32::try_from(c).ok());
            match code {
                Some(ERROR_NO_MORE_FILES) => break,
                Some(ERROR_INVALID_PARAMETER | ERROR_NOT_SUPPORTED | ERROR_INVALID_FUNCTION)
                    if first =>
                {
                    return Ok(None);
                }
                _ => return Err(err),
            }
        }
        first = false;
        parse_extd_dir_info(&buf.0, dir, key.volume, &mut out);
    }
    Ok(Some(out))
}

/// Offsets in a `FILE_ID_EXTD_DIR_INFO` record (checked against `windows-sys` in a test).
mod off {
    pub const NEXT: usize = 0;
    pub const LAST_WRITE: usize = 24;
    pub const END_OF_FILE: usize = 40;
    pub const ATTRIBUTES: usize = 56;
    pub const NAME_LEN: usize = 60;
    pub const REPARSE_TAG: usize = 68;
    pub const FILE_ID: usize = 72;
    pub const NAME: usize = 88;
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn i64_at(b: &[u8], at: usize) -> Option<i64> {
    Some(i64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Appends the entries of one `FileIdExtdDirectoryInfo` buffer to `out`. A record that does not
/// fit in `buf` ends the parse.
pub fn parse_extd_dir_info(buf: &[u8], dir: &Path, volume: u64, out: &mut Vec<EntryInfo>) {
    let mut at = 0usize;
    loop {
        let Some(rec) = buf.get(at..) else { return };
        let (Some(next), Some(mtime), Some(size), Some(attributes), Some(name_len), Some(tag)) = (
            u32_at(rec, off::NEXT),
            i64_at(rec, off::LAST_WRITE),
            i64_at(rec, off::END_OF_FILE),
            u32_at(rec, off::ATTRIBUTES),
            u32_at(rec, off::NAME_LEN),
            u32_at(rec, off::REPARSE_TAG),
        ) else {
            return;
        };
        let Some(id) = rec
            .get(off::FILE_ID..off::FILE_ID + 16)
            .and_then(|b| <[u8; 16]>::try_from(b).ok())
        else {
            return;
        };
        let Some(name) = usize::try_from(name_len)
            .ok()
            .and_then(|n| rec.get(off::NAME..off::NAME.checked_add(n)?))
        else {
            return;
        };
        let wide: Vec<u16> = name
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let name = OsString::from_wide(&wide);
        if name != "." && name != ".." {
            let kind = if is_link(attributes, tag) {
                EntryKind::Link
            } else if attributes & ATTR_DIRECTORY != 0 {
                EntryKind::Dir
            } else {
                EntryKind::File
            };
            out.push(EntryInfo {
                path: dir.join(name),
                kind,
                size: u64::try_from(size).unwrap_or(0),
                mtime,
                attributes,
                file_key: Some(FileKey {
                    volume,
                    id: u128::from_le_bytes(id),
                }),
            });
        }
        if next == 0 {
            return;
        }
        let Some(n) = usize::try_from(next).ok().and_then(|n| at.checked_add(n)) else {
            return;
        };
        at = n;
    }
}

/// Detaches the console window when `mediadiff.exe` is the sole process attached to it (i.e.
/// double-clicked from Windows Explorer rather than launched from an interactive shell).
pub fn detach_owned_console() {
    let mut pids = [0u32; 2];
    // SAFETY: `pids` is a writable stack buffer of length 2 matching the `dwProcessCount` argument.
    let count = unsafe { GetConsoleProcessList(pids.as_mut_ptr(), 2) };
    if count == 1 {
        // SAFETY: safe Win32 call detaching this process from its auto-created console window.
        unsafe {
            FreeConsole();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use windows_sys::Win32::Storage::FileSystem::FILE_ID_EXTD_DIR_INFO;

    #[test]
    fn closing_the_job_ends_the_child() {
        use std::time::{Duration, Instant};
        let mut child = std::process::Command::new("ping")
            .args(["-n", "60", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let job = kill_with_this_process(&child).unwrap();
        assert!(child.try_wait().unwrap().is_none());
        drop(job);
        let deadline = Instant::now() + Duration::from_secs(10);
        while child.try_wait().unwrap().is_none() {
            assert!(Instant::now() < deadline, "the child outlived its job");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn offsets_match_the_windows_struct() {
        use std::mem::offset_of;
        assert_eq!(
            offset_of!(FILE_ID_EXTD_DIR_INFO, NextEntryOffset),
            off::NEXT
        );
        assert_eq!(
            offset_of!(FILE_ID_EXTD_DIR_INFO, LastWriteTime),
            off::LAST_WRITE
        );
        assert_eq!(
            offset_of!(FILE_ID_EXTD_DIR_INFO, EndOfFile),
            off::END_OF_FILE
        );
        assert_eq!(
            offset_of!(FILE_ID_EXTD_DIR_INFO, FileAttributes),
            off::ATTRIBUTES
        );
        assert_eq!(
            offset_of!(FILE_ID_EXTD_DIR_INFO, FileNameLength),
            off::NAME_LEN
        );
        assert_eq!(
            offset_of!(FILE_ID_EXTD_DIR_INFO, ReparsePointTag),
            off::REPARSE_TAG
        );
        assert_eq!(offset_of!(FILE_ID_EXTD_DIR_INFO, FileId), off::FILE_ID);
        assert_eq!(offset_of!(FILE_ID_EXTD_DIR_INFO, FileName), off::NAME);
    }

    fn record(name: &str, attributes: u32, size: i64, id: u128, next: u32) -> Vec<u8> {
        let wide: Vec<u8> = name.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let mut r = vec![0u8; off::NAME];
        r[off::NEXT..off::NEXT + 4].copy_from_slice(&next.to_le_bytes());
        r[off::LAST_WRITE..off::LAST_WRITE + 8].copy_from_slice(&7i64.to_le_bytes());
        r[off::END_OF_FILE..off::END_OF_FILE + 8].copy_from_slice(&size.to_le_bytes());
        r[off::ATTRIBUTES..off::ATTRIBUTES + 4].copy_from_slice(&attributes.to_le_bytes());
        let len = u32::try_from(wide.len()).unwrap();
        r[off::NAME_LEN..off::NAME_LEN + 4].copy_from_slice(&len.to_le_bytes());
        r[off::FILE_ID..off::FILE_ID + 16].copy_from_slice(&id.to_le_bytes());
        r.extend_from_slice(&wide);
        while !r.len().is_multiple_of(8) {
            r.push(0);
        }
        r
    }

    fn with_tag(mut r: Vec<u8>, tag: u32) -> Vec<u8> {
        r[off::REPARSE_TAG..off::REPARSE_TAG + 4].copy_from_slice(&tag.to_le_bytes());
        r
    }

    #[test]
    fn only_name_surrogates_are_links() {
        use crate::scan::ATTR_REPARSE;
        let mut buf = Vec::new();
        for (name, attrs, tag) in [
            ("wof.png", ATTR_REPARSE, 0x8000_0017),
            ("symlink.png", ATTR_REPARSE, 0xA000_000C),
            ("cloud", ATTR_DIRECTORY | ATTR_REPARSE, 0x9000_601A),
            ("junction", ATTR_DIRECTORY | ATTR_REPARSE, 0xA000_0003),
        ] {
            let r = record(name, attrs, 1, 1, 0);
            let len = u32::try_from(r.len()).unwrap();
            buf.extend_from_slice(&with_tag(record(name, attrs, 1, 1, len), tag));
        }
        let mut out = Vec::new();
        parse_extd_dir_info(&buf, Path::new("x"), 0, &mut out);
        let kinds: Vec<EntryKind> = out.iter().map(|e| e.kind).collect();
        assert_eq!(
            kinds,
            [
                EntryKind::File,
                EntryKind::Link,
                EntryKind::Dir,
                EntryKind::Link
            ]
        );
    }

    #[test]
    fn parses_a_chain_of_records() {
        let mut buf = Vec::new();
        let a = record(".", ATTR_DIRECTORY, 0, 1, 0);
        let a = record(".", ATTR_DIRECTORY, 0, 1, u32::try_from(a.len()).unwrap());
        buf.extend_from_slice(&a);
        let b = record("foto é.jpg", 0x20, 1234, 99, 0);
        let b = record(
            "foto é.jpg",
            0x20,
            1234,
            99,
            u32::try_from(b.len()).unwrap(),
        );
        buf.extend_from_slice(&b);
        buf.extend_from_slice(&with_tag(
            record(
                "junction",
                ATTR_DIRECTORY | crate::scan::ATTR_REPARSE,
                0,
                5,
                0,
            ),
            0xA000_0003,
        ));
        let mut out = Vec::new();
        parse_extd_dir_info(&buf, Path::new(r"F:\lib"), 42, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].path, Path::new(r"F:\lib\foto é.jpg"));
        assert_eq!(out[0].kind, EntryKind::File);
        assert_eq!(out[0].size, 1234);
        assert_eq!(out[0].mtime, 7);
        assert_eq!(out[0].file_key, Some(FileKey { volume: 42, id: 99 }));
        assert_eq!(out[1].kind, EntryKind::Link);
    }

    #[test]
    fn a_library_loads_only_from_a_full_path() {
        assert!(preload_library(Path::new("version.dll")).is_err());
        let system =
            std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32");
        preload_library(&system.join("version.dll")).unwrap();
        assert!(preload_library(&system.join("no-such-library.dll")).is_err());
    }

    #[test]
    fn a_cut_record_ends_the_parse() {
        let r = record("abc.png", 0, 1, 1, 0);
        // Up to the last byte of the name (the rest is padding).
        for cut in 0..off::NAME + 14 {
            let mut out = Vec::new();
            parse_extd_dir_info(&r[..cut], Path::new("x"), 0, &mut out);
            assert!(out.is_empty(), "cut at {cut}");
        }
    }

    #[test]
    fn listing_matches_std_and_file_key_matches_open_handle() {
        let dir = crate::testdir::TestDir::new("win");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let file = dir.join("a.bin");
        {
            use std::io::Write;
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&file)
                .unwrap();
            f.write_all(b"hello").unwrap();
        }
        let listed = list_dir(&dir).unwrap().expect("NTFS gives file ids");
        let a = listed.iter().find(|e| e.path == file).unwrap();
        assert_eq!(a.size, 5);
        assert_eq!(a.kind, EntryKind::File);
        let opened = File::open(&file).unwrap();
        assert_eq!(a.file_key, file_key(&opened));
        let std_mtime = crate::scan::filetime(opened.metadata().unwrap().modified().ok());
        assert_eq!(a.mtime, std_mtime);
        assert!(
            listed
                .iter()
                .any(|e| e.path == dir.join("sub") && e.kind == EntryKind::Dir)
        );
        drop(opened);
    }

    proptest! {
        #[test]
        fn parser_never_panics(data in proptest::collection::vec(any::<u8>(), 0..400)) {
            let mut out = Vec::new();
            parse_extd_dir_info(&data, Path::new("x"), 0, &mut out);
        }
    }
}
