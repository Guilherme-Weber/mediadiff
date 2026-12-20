//! Self-update against GitHub Releases with strict HTTPS host allowlisting, pure-Rust SHA-256
//! verification against `SHA256SUMS.txt`, and safe in-place replacement on Windows that preserves
//! user `models/`, `vlm/`, sessions, and SQLite caches.
//!
//! Uses zero external HTTP/TLS crates (`#![deny(unsafe_code)]`) by invoking Windows' built-in
//! `%SystemRoot%\System32\curl.exe` (Schannel native TLS) and `%SystemRoot%\System32\tar.exe`.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::i18n::Lang;

/// GitHub API endpoint for the latest published release.
pub const LATEST_RELEASE_API_URL: &str =
    "https://api.github.com/repos/Guilherme-Weber/mediadiff/releases/latest";

/// Current crate version embedded at compile time.
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

const ASSET_SUFFIX: &str = "-x86_64-pc-windows-msvc.zip";
const CHECKSUMS_ASSET_NAME: &str = "SHA256SUMS.txt";
const MAX_JSON_BYTES: u64 = 512 * 1024;
const MAX_CHECKSUMS_BYTES: u64 = 64 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Parsed `(major, minor, patch)` semantic version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl SemVer {
    /// Parses `"1.2.0"` or `"v1.2.0"`. Rejects pre-release/build suffixes so pre-releases are
    /// never treated as stable updates.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim().strip_prefix('v').unwrap_or(raw.trim());
        let mut parts = s.split('.');
        let major = parts.next()?.parse::<u32>().ok()?;
        let minor = parts.next()?.parse::<u32>().ok()?;
        let patch = parts.next()?.parse::<u32>().ok()?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            major,
            minor,
            patch,
        })
    }
}

impl std::fmt::Display for SemVer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Metadata for a downloadable GitHub Release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub version: SemVer,
    pub html_url: String,
    pub zip_name: String,
    pub zip_url: String,
    pub zip_size: u64,
    pub checksums_url: String,
}

/// Outcome of querying GitHub Releases against [`CURRENT_VERSION`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCheck {
    UpToDate {
        current: SemVer,
        latest: SemVer,
    },
    Available {
        current: SemVer,
        release: ReleaseInfo,
    },
}

/// Result of downloading, SHA-256 verifying, and extracting an update into a temporary staging dir.
#[derive(Debug, Clone)]
pub struct StagedUpdate {
    pub version: SemVer,
    pub staging_root: PathBuf,
    pub payload_dir: PathBuf,
    pub sha256_hex: String,
}

/// Formats a user-facing summary of an [`UpdateCheck`] in `lang`.
#[must_use]
pub fn format_check_status(check: &UpdateCheck, lang: Lang) -> String {
    match check {
        UpdateCheck::UpToDate { current, .. } => {
            if lang == Lang::PtBr {
                format!("Você já está na versão mais recente (v{current}).")
            } else {
                format!("Up to date (v{current}).")
            }
        }
        UpdateCheck::Available { current, release } => {
            let mib = release.zip_size as f64 / (1024.0 * 1024.0);
            if lang == Lang::PtBr {
                format!(
                    "Atualização disponível: v{} (atual: v{current}, {mib:.1} MiB). Clique em Baixar e instalar para atualizar preservando models/, vlm/ e sessões.",
                    release.version
                )
            } else {
                format!(
                    "Update available: v{} (current: v{current}, {mib:.1} MiB). Click Download & install to update while preserving models/, vlm/, and sessions.",
                    release.version
                )
            }
        }
    }
}

/// Validates that `url` is strictly HTTPS on an allowed GitHub host with no credentials or
/// control characters.
pub fn validate_github_url(url: &str, api_only: bool) -> Result<(), String> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err("URL contains invalid control or whitespace characters".to_owned());
    }
    let Some(rest) = url.strip_prefix("https://") else {
        return Err("Only HTTPS URLs are permitted for updates".to_owned());
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err("Invalid HTTPS authority in update URL".to_owned());
    }
    let host = authority
        .strip_suffix(":443")
        .unwrap_or(authority)
        .to_ascii_lowercase();
    let allowed = if api_only {
        host == "api.github.com"
    } else {
        matches!(
            host.as_str(),
            "github.com" | "objects.githubusercontent.com" | "release-assets.githubusercontent.com"
        )
    };
    if !allowed {
        return Err(format!("Refused untrusted update host '{host}'"));
    }
    Ok(())
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

/// Parses GitHub's `/releases/latest` JSON payload into a validated [`ReleaseInfo`].
pub fn parse_release_json(raw: &[u8]) -> Result<ReleaseInfo, String> {
    let gh: GhRelease =
        serde_json::from_slice(raw).map_err(|e| format!("Invalid GitHub release JSON: {e}"))?;
    if gh.draft || gh.prerelease {
        return Err("Latest GitHub release is a draft or pre-release".to_owned());
    }
    let version = SemVer::parse(&gh.tag_name)
        .ok_or_else(|| format!("Unrecognized release tag '{}'", gh.tag_name))?;
    let zip = gh
        .assets
        .iter()
        .find(|a| a.name.starts_with("mediadiff-") && a.name.ends_with(ASSET_SUFFIX))
        .ok_or_else(|| "Release is missing the Windows x64 portable .zip asset".to_owned())?;
    let sums = gh
        .assets
        .iter()
        .find(|a| a.name == CHECKSUMS_ASSET_NAME)
        .ok_or_else(|| "Release is missing SHA256SUMS.txt".to_owned())?;

    validate_github_url(&zip.browser_download_url, false)?;
    validate_github_url(&sums.browser_download_url, false)?;
    if !gh.html_url.is_empty() {
        validate_github_url(&gh.html_url, false)?;
    }

    Ok(ReleaseInfo {
        tag_name: gh.tag_name,
        version,
        html_url: gh.html_url,
        zip_name: zip.name.clone(),
        zip_url: zip.browser_download_url.clone(),
        zip_size: zip.size,
        checksums_url: sums.browser_download_url.clone(),
    })
}

/// Extracts the expected lowercase 64-hex SHA-256 digest for `asset_name` from `SHA256SUMS.txt`.
pub fn parse_sha256sums(contents: &str, asset_name: &str) -> Result<String, String> {
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(hash) = parts.next() else {
            continue;
        };
        let Some(name_raw) = parts.next() else {
            continue;
        };
        let name = name_raw
            .trim_start_matches('*')
            .trim_start_matches("./")
            .trim_start_matches(".\\");
        if name == asset_name {
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("Malformed SHA-256 digest for '{asset_name}'"));
            }
            return Ok(hash.to_ascii_lowercase());
        }
    }
    Err(format!(
        "Asset '{asset_name}' not found in {CHECKSUMS_ASSET_NAME}"
    ))
}

/// Checks GitHub Releases (`latest`) against `current_version`.
pub fn check_latest_release(current_version: &str) -> Result<UpdateCheck, String> {
    let current = SemVer::parse(current_version)
        .ok_or_else(|| format!("Invalid current version '{current_version}'"))?;
    validate_github_url(LATEST_RELEASE_API_URL, true)?;
    let raw = curl_fetch_bytes(LATEST_RELEASE_API_URL, MAX_JSON_BYTES, true)?;
    let release = parse_release_json(&raw)?;
    if release.version > current {
        Ok(UpdateCheck::Available { current, release })
    } else {
        Ok(UpdateCheck::UpToDate {
            current,
            latest: release.version,
        })
    }
}

/// Validates that `install_dir` is a writable portable installation directory (and not a Cargo
/// `target/` build directory).
pub fn validate_install_dir(install_dir: &Path) -> Result<(), String> {
    // Refuse overwriting Cargo build directories (`target/debug`, `cargo-target/release`, etc.).
    let has_deps_dir = install_dir
        .join("deps")
        .try_exists()
        .map_err(|e| format!("Cannot inspect install folder: {e}"))?;
    let has_directml = install_dir
        .join("DirectML.dll")
        .try_exists()
        .map_err(|e| format!("Cannot inspect install folder: {e}"))?;
    if has_deps_dir && !has_directml {
        return Err(
            "Running from a Cargo build directory; install updates only on packaged portable builds."
                .to_owned(),
        );
    }

    // Probe write access before downloading 85+ MiB.
    let probe = install_dir.join(format!(
        ".mediadiff-write-probe-{}-{}",
        std::process::id(),
        unique_nonce()
    ));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map_err(|e| {
            format!(
                "Install folder '{}' is not writable ({e}). Run from a user-writable folder or download manually from GitHub Releases.",
                install_dir.display()
            )
        })?;
    drop(file);
    #[expect(
        clippy::disallowed_methods,
        reason = "clean up self-created temporary write-permission probe file"
    )]
    let _ = fs::remove_file(&probe);
    Ok(())
}

/// Downloads `release.zip_url` and `SHA256SUMS.txt`, verifies the SHA-256 digest in pure Rust, and
/// extracts + validates the archive into a fresh temporary staging folder.
pub fn download_and_stage(release: &ReleaseInfo) -> Result<StagedUpdate, String> {
    validate_github_url(&release.zip_url, false)?;
    validate_github_url(&release.checksums_url, false)?;

    let sums_bytes = curl_fetch_bytes(&release.checksums_url, MAX_CHECKSUMS_BYTES, false)?;
    let sums_text = String::from_utf8(sums_bytes)
        .map_err(|_| format!("{CHECKSUMS_ASSET_NAME} is not valid UTF-8"))?;
    let expected_sha = parse_sha256sums(&sums_text, &release.zip_name)?;

    let staging_root = std::env::temp_dir().join(format!(
        "mediadiff-update-{}-{}",
        std::process::id(),
        unique_nonce()
    ));
    fs::create_dir_all(&staging_root)
        .map_err(|e| format!("Failed to create staging directory: {e}"))?;

    let result = (|| {
        let zip_path = staging_root.join(&release.zip_name);
        curl_download_file(&release.zip_url, &zip_path, MAX_ARCHIVE_BYTES)?;

        let actual_sha = sha256_file(&zip_path)
            .map_err(|e| format!("Failed to compute SHA-256 of downloaded archive: {e}"))?;
        if actual_sha != expected_sha {
            return Err(format!(
                "SHA-256 mismatch for {}: expected {expected_sha}, got {actual_sha}",
                release.zip_name
            ));
        }

        let extract_dir = staging_root.join("extracted");
        fs::create_dir_all(&extract_dir)
            .map_err(|e| format!("Failed to create extraction directory: {e}"))?;
        extract_zip(&zip_path, &extract_dir)?;

        let payload_dir = locate_and_validate_payload(&extract_dir)?;
        Ok(StagedUpdate {
            version: release.version,
            staging_root: staging_root.clone(),
            payload_dir,
            sha256_hex: actual_sha,
        })
    })();

    if result.is_err() {
        cleanup_dir(&staging_root);
    }
    result
}

/// Spawns a hidden detached PowerShell helper that waits for `current_pid` to exit, copies all
/// staged release files into `install_dir` (preserving `models/`, `vlm/`, and user files), removes
/// `staged.staging_root`, and optionally relaunches `mediadiff.exe`.
#[cfg(windows)]
pub fn spawn_detached_apply(
    staged: &StagedUpdate,
    install_dir: &Path,
    relaunch: bool,
) -> Result<(), String> {
    use std::os::windows::process::CommandExt;

    validate_install_dir(install_dir)?;

    let script_path = staged.staging_root.join("apply-update.ps1");
    let script_body = build_apply_script(
        std::process::id(),
        &staged.payload_dir,
        install_dir,
        &staged.staging_root,
        relaunch,
    );
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&script_path)
        .map_err(|e| format!("Failed to write update helper script: {e}"))?;
    f.write_all(script_body.as_bytes())
        .map_err(|e| format!("Failed to populate update helper script: {e}"))?;
    drop(f);

    let ps = system32_tool(r"WindowsPowerShell\v1.0\powershell.exe")?;
    Command::new(ps)
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script_path)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("Failed to launch update helper: {e}"))?;
    Ok(())
}

/// Non-Windows stub (mediadiff targets Windows x64).
#[cfg(not(windows))]
pub fn spawn_detached_apply(
    _staged: &StagedUpdate,
    _install_dir: &Path,
    _relaunch: bool,
) -> Result<(), String> {
    Err("Self-update apply is only supported on Windows".to_owned())
}

fn ps_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn build_apply_script(
    wait_pid: u32,
    payload_dir: &Path,
    install_dir: &Path,
    staging_root: &Path,
    relaunch: bool,
) -> String {
    let payload_q = ps_single_quote(&payload_dir.to_string_lossy());
    let install_q = ps_single_quote(&install_dir.to_string_lossy());
    let staging_q = ps_single_quote(&staging_root.to_string_lossy());
    let exe_q = ps_single_quote(&install_dir.join("mediadiff.exe").to_string_lossy());
    let relaunch_block = if relaunch {
        format!("Start-Process -FilePath {exe_q} -WorkingDirectory {install_q}\n")
    } else {
        String::new()
    };

    format!(
        "$ErrorActionPreference = 'Stop'\n\
         try {{ Wait-Process -Id {wait_pid} -Timeout 30 -ErrorAction SilentlyContinue }} catch {{}}\n\
         Start-Sleep -Milliseconds 300\n\
         $src = {payload_q}\n\
         $dst = {install_q}\n\
         $items = Get-ChildItem -LiteralPath $src -Force\n\
         foreach ($item in $items) {{\n\
             if ($item.PSIsContainer) {{\n\
                 if ($item.Name -ieq 'models' -or $item.Name -ieq 'vlm') {{ continue }}\n\
                 continue\n\
             }}\n\
             $target = Join-Path $dst $item.Name\n\
             $copied = $false\n\
             for ($i = 0; $i -lt 15; $i++) {{\n\
                 try {{\n\
                     Copy-Item -LiteralPath $item.FullName -Destination $target -Force\n\
                     $copied = $true\n\
                     break\n\
                 }} catch {{\n\
                     Start-Sleep -Milliseconds 300\n\
                 }}\n\
             }}\n\
             if (-not $copied) {{ exit 1 }}\n\
         }}\n\
         {relaunch_block}\
         try {{ Remove-Item -LiteralPath {staging_q} -Recurse -Force -ErrorAction SilentlyContinue }} catch {{}}\n"
    )
}

pub(crate) fn system32_tool(rel: &str) -> Result<PathBuf, String> {
    let root =
        std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    let tool = root.join("System32").join(rel);
    if !tool
        .try_exists()
        .map_err(|e| format!("Failed to locate system tool '{rel}': {e}"))?
    {
        return Err(format!(
            "Required Windows tool not found: {}",
            tool.display()
        ));
    }
    Ok(tool)
}

fn curl_fetch_bytes(url: &str, max_bytes: u64, github_api: bool) -> Result<Vec<u8>, String> {
    let curl = system32_tool("curl.exe")?;
    let mut cmd = Command::new(curl);
    cmd.args([
        "--silent",
        "--show-error",
        "--fail",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "--connect-timeout",
        "15",
        "--max-time",
        "30",
        "--max-filesize",
        &max_bytes.to_string(),
        "--user-agent",
        concat!("mediadiff/", env!("CARGO_PKG_VERSION")),
    ]);
    if github_api {
        cmd.args(["--header", "Accept: application/vnd.github+json"]);
    }
    cmd.arg(url);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run curl.exe: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(if err.is_empty() {
            format!("HTTP request failed with status {}", out.status)
        } else {
            format!("HTTP request failed: {err}")
        });
    }
    if out.stdout.len() as u64 > max_bytes {
        return Err("Response exceeded maximum permitted size".to_owned());
    }
    Ok(out.stdout)
}

fn curl_download_file(url: &str, dest: &Path, max_bytes: u64) -> Result<(), String> {
    let curl = system32_tool("curl.exe")?;
    let mut cmd = Command::new(curl);
    cmd.args([
        "--silent",
        "--show-error",
        "--fail",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "--connect-timeout",
        "15",
        "--max-time",
        "300",
        "--max-filesize",
        &max_bytes.to_string(),
        "--user-agent",
        concat!("mediadiff/", env!("CARGO_PKG_VERSION")),
        "--output",
    ]);
    cmd.arg(dest).arg(url);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run curl.exe: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(if err.is_empty() {
            format!("Download failed with status {}", out.status)
        } else {
            format!("Download failed: {err}")
        });
    }
    let meta = fs::metadata(dest).map_err(|e| format!("Downloaded archive unreadable: {e}"))?;
    if meta.len() == 0 || meta.len() > max_bytes {
        return Err("Downloaded archive size is out of bounds".to_owned());
    }
    Ok(())
}

pub(crate) fn extract_zip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let tar = system32_tool("tar.exe")?;
    let mut cmd = Command::new(tar);
    cmd.arg("-xf").arg(zip_path).arg("-C").arg(dest_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run tar.exe: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(format!("Failed to extract update archive: {err}"));
    }
    Ok(())
}

fn locate_and_validate_payload(extract_dir: &Path) -> Result<PathBuf, String> {
    // Reject symlinks/reparse points anywhere in the extracted tree first.
    verify_no_reparse_points(extract_dir)?;

    let direct_exe = extract_dir.join("mediadiff.exe");
    let payload_dir = if direct_exe.try_exists().unwrap_or(false) {
        extract_dir.to_path_buf()
    } else {
        let mut dirs = Vec::new();
        for entry in fs::read_dir(extract_dir)
            .map_err(|e| format!("Cannot inspect extracted archive: {e}"))?
        {
            let entry = entry.map_err(|e| format!("Archive entry error: {e}"))?;
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path);
            }
        }
        if dirs.len() != 1 {
            return Err("Unexpected archive layout: expected a single release folder".to_owned());
        }
        dirs.remove(0)
    };

    for required in ["mediadiff.exe", "DirectML.dll"] {
        let p = payload_dir.join(required);
        if !p.is_file() {
            return Err(format!(
                "Update archive is missing required file '{required}'"
            ));
        }
    }
    for entry in
        fs::read_dir(&payload_dir).map_err(|e| format!("Cannot read payload folder: {e}"))?
    {
        let entry = entry.map_err(|e| format!("Payload entry error: {e}"))?;
        let name = entry.file_name();
        let rel = Path::new(&name);
        if rel.components().any(|c| !matches!(c, Component::Normal(_))) {
            return Err("Archive contains unsafe path component".to_owned());
        }
    }
    Ok(payload_dir)
}

pub(crate) fn verify_no_reparse_points(dir: &Path) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("Cannot inspect staging folder: {e}"))? {
        let entry = entry.map_err(|e| format!("Staging entry error: {e}"))?;
        let path = entry.path();
        let meta =
            fs::symlink_metadata(&path).map_err(|e| format!("Metadata error in staging: {e}"))?;
        if meta.file_type().is_symlink() {
            return Err("Update archive contains a symbolic link".to_owned());
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                return Err("Update archive contains a reparse point".to_owned());
            }
        }
        if meta.is_dir() {
            verify_no_reparse_points(&path)?;
        }
    }
    Ok(())
}

fn cleanup_dir(dir: &Path) {
    #[expect(
        clippy::disallowed_methods,
        reason = "clean up self-created temporary update staging directory on failure"
    )]
    let _ = fs::remove_dir_all(dir);
}

fn unique_nonce() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 (zero unsafe, zero external crates)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        let pad_zeros = if self.buf_len <= 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        let zeros = [0u8; 64];
        let mut rem = pad_zeros;
        while rem > 0 {
            let step = rem.min(64);
            self.update(&zeros[..step]);
            rem -= step;
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }
}

/// Computes the lowercase hex SHA-256 digest of a byte slice.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

/// Computes the lowercase hex SHA-256 digest of a file streamed in 64 KiB chunks.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut reader = BufReader::with_capacity(64 * 1024, File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 1,000,000 x 'a' (multi-block streaming test)
        let mut h = Sha256::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        assert_eq!(
            h.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn semver_parsing_and_ordering() {
        let v110 = SemVer::parse("v1.1.0").unwrap();
        let v120 = SemVer::parse("1.2.0").unwrap();
        let v200 = SemVer::parse("v2.0.0").unwrap();
        assert!(v110 < v120 && v120 < v200);
        assert!(SemVer::parse("v1.2.0-rc.1").is_none());
        assert!(SemVer::parse("1.2").is_none());
        assert!(SemVer::parse("1.2.3.4").is_none());
    }

    #[test]
    fn github_url_allowlist_blocks_http_userinfo_and_foreign_hosts() {
        assert!(validate_github_url(LATEST_RELEASE_API_URL, true).is_ok());
        assert!(validate_github_url(
            "https://github.com/Guilherme-Weber/mediadiff/releases/download/v1.2.0/mediadiff-1.2.0-x86_64-pc-windows-msvc.zip",
            false
        ).is_ok());
        assert!(
            validate_github_url("https://objects.githubusercontent.com/some/path", false).is_ok()
        );
        assert!(validate_github_url("http://github.com/a", false).is_err());
        assert!(validate_github_url("file:///C:/Windows/win.ini", false).is_err());
        assert!(validate_github_url("https://github.com@evil.example/zip", false).is_err());
        assert!(validate_github_url("https://evil.example/mediadiff.zip", false).is_err());
        assert!(validate_github_url("https://github.com/a\n--output x", false).is_err());
    }

    #[test]
    fn parse_release_and_sha256sums_validate_assets() {
        let json = br#"{
            "tag_name": "v1.2.0",
            "draft": false,
            "prerelease": false,
            "html_url": "https://github.com/Guilherme-Weber/mediadiff/releases/tag/v1.2.0",
            "assets": [
                {
                    "name": "mediadiff-1.2.0-x86_64-pc-windows-msvc.zip",
                    "browser_download_url": "https://github.com/Guilherme-Weber/mediadiff/releases/download/v1.2.0/mediadiff-1.2.0-x86_64-pc-windows-msvc.zip",
                    "size": 90122666
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": "https://github.com/Guilherme-Weber/mediadiff/releases/download/v1.2.0/SHA256SUMS.txt",
                    "size": 109
                }
            ]
        }"#;
        let info = parse_release_json(json).unwrap();
        assert_eq!(info.version, SemVer::parse("1.2.0").unwrap());
        assert_eq!(info.zip_name, "mediadiff-1.2.0-x86_64-pc-windows-msvc.zip");

        let sums = "78D6855D67334143340CD11FF7BBCECB0A8C5C0258AF3E271943549304CEC186  mediadiff-1.2.0-x86_64-pc-windows-msvc.zip\n";
        assert_eq!(
            parse_sha256sums(sums, &info.zip_name).unwrap(),
            "78d6855d67334143340cd11ff7bbcecb0a8c5c0258af3e271943549304cec186"
        );
        assert!(parse_sha256sums(sums, "other.zip").is_err());
        assert!(
            parse_sha256sums(
                "deadbeef  mediadiff-1.2.0-x86_64-pc-windows-msvc.zip",
                &info.zip_name
            )
            .is_err()
        );
    }

    #[test]
    fn install_dir_guard_rejects_cargo_target_and_accepts_portable_dir() {
        let base = std::env::temp_dir().join(format!(
            "mediadiff-update-test-{}-{}",
            std::process::id(),
            unique_nonce()
        ));
        let dev_dir = base.join("dev");
        fs::create_dir_all(dev_dir.join("deps")).unwrap();
        assert!(validate_install_dir(&dev_dir).is_err());

        let portable_dir = base.join("portable");
        fs::create_dir_all(&portable_dir).unwrap();
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(portable_dir.join("DirectML.dll"))
            .unwrap();
        assert!(validate_install_dir(&portable_dir).is_ok());

        let script = build_apply_script(4242, &base.join("payload"), &portable_dir, &base, true);
        assert!(script.contains("Wait-Process -Id 4242"));
        assert!(script.contains("$item.Name -ieq 'models' -or $item.Name -ieq 'vlm'"));
        assert!(script.contains("Start-Process -FilePath"));

        cleanup_dir(&base);
    }

    #[test]
    #[ignore = "requires live HTTPS access to GitHub Releases"]
    fn live_github_download_verify_and_stage_round_trip() {
        let check = check_latest_release("0.0.1").expect("latest release check failed");
        let UpdateCheck::Available { release, .. } = check else {
            panic!("expected newer release than 0.0.1");
        };
        let staged = download_and_stage(&release).expect("download_and_stage failed");
        assert!(staged.payload_dir.join("mediadiff.exe").is_file());
        assert!(staged.payload_dir.join("DirectML.dll").is_file());
        assert_eq!(staged.sha256_hex.len(), 64);
        cleanup_dir(&staged.staging_root);
    }
}
