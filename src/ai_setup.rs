//! One-click local VLM Quick Setup for **Settings → Local AI / VLM review** (`ADR 0003`).
//!
//! Downloads official `ggml-org/llama.cpp` Windows x64 binaries (`CUDA` or `Vulkan`) and pinned
//! Hugging Face model weights into `%LOCALAPPDATA%\mediadiff\vlm\` (`llama-server\` +
//! `models\`) with zero new Cargo dependencies (`System32\curl.exe` + `System32\tar.exe`),
//! resumable `.part` downloads (`-C -`), live byte progress, clean cancellation, and pure-Rust
//! SHA-256 verification against pinned Hugging Face LFS OIDs and GitHub asset digests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Deserialize;

use crate::i18n::Lang;
use crate::update::{extract_zip, sha256_file, system32_tool, verify_no_reparse_points};

/// GitHub API endpoint returning recent `ggml-org/llama.cpp` releases.
pub const LLAMA_CPP_RELEASES_API: &str =
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10";

/// A pinned Hugging Face file: `(download folder URL, filename, exact byte length, SHA-256)`.
pub type HfFile = (&'static str, &'static str, u64, &'static str);

/// Pinned to a commit: this repository replaces its files in place.
const QWEN_URL: &str = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5";
const QWEN_MODEL: HfFile = (
    QWEN_URL,
    "Qwen3.5-9B-Q6_K.gguf",
    7_458_301_152,
    "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59",
);
const QWEN_MMPROJ: HfFile = (
    QWEN_URL,
    "mmproj-F16.gguf",
    918_166_080,
    "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f",
);

const MINICPM_URL: &str = "https://huggingface.co/openbmb/MiniCPM-V-4_5-gguf/resolve/main";
const MINICPM_MODEL: HfFile = (
    MINICPM_URL,
    "MiniCPM-V-4_5-Q4_K_M.gguf",
    5_026_714_304,
    "c1c3c33100b15b4caf7319acce4e23c0eb0ce1cbd12f70e8d24f05aa67b7512f",
);
const MINICPM_MMPROJ: HfFile = (
    MINICPM_URL,
    "mmproj-model-f16.gguf",
    1_095_113_184,
    "7a7225a32e8d453aaa3d22d8c579b5bf833c253f784cdb05c99c9a76fd616df8",
);

const MAX_API_JSON_BYTES: u64 = 2 * 1024 * 1024;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Selectable local VLM model presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VlmPreset {
    /// Recommended: best model on new pairs that leaves room on a 16 GB GPU
    /// (`docs/review-2026-12.md`). About 9 GiB of GPU memory in use.
    Qwen9B,
    /// `MiniCPM-V 4.5 Q4_K_M`, for GPUs the recommended model does not fit.
    MiniCpmQ4KM,
}

impl VlmPreset {
    /// Main model weights.
    #[must_use]
    pub const fn main_model(self) -> HfFile {
        match self {
            Self::Qwen9B => QWEN_MODEL,
            Self::MiniCpmQ4KM => MINICPM_MODEL,
        }
    }

    /// Vision projector that belongs to the main model.
    #[must_use]
    pub const fn mmproj(self) -> HfFile {
        match self {
            Self::Qwen9B => QWEN_MMPROJ,
            Self::MiniCpmQ4KM => MINICPM_MMPROJ,
        }
    }

    /// Short UI button label.
    #[must_use]
    pub const fn label(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Self::Qwen9B, Lang::PtBr) => "Qwen3.5 9B Q6_K (12 GB+ VRAM • ~7,8 GiB)",
            (Self::Qwen9B, Lang::En) => "Qwen3.5 9B Q6_K (12 GB+ VRAM • ~7.8 GiB)",
            (Self::MiniCpmQ4KM, Lang::PtBr) => "MiniCPM-V 4.5 Q4_K_M (8 GB+ VRAM • ~5,7 GiB)",
            (Self::MiniCpmQ4KM, Lang::En) => "MiniCPM-V 4.5 Q4_K_M (8 GB+ VRAM • ~5.7 GiB)",
        }
    }
}

/// GPU backend for the downloaded `llama-server.exe` Windows x64 build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaBackend {
    /// NVIDIA CUDA (`win-cuda-13.*` or `win-cuda-12.*` + matching `cudart` runtime zip).
    Cuda,
    /// Vulkan (`win-vulkan-x64.zip`, single ~30 MiB zip for AMD / Intel / NVIDIA GPUs).
    Vulkan,
}

impl LlamaBackend {
    /// Detects NVIDIA CUDA driver presence (`%SystemRoot%\System32\nvcuda.dll`) to pick a safe
    /// default backend without spawning external tools.
    #[must_use]
    pub fn detect_default() -> Self {
        #[cfg(windows)]
        {
            let root = std::env::var_os("SystemRoot")
                .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
            if root
                .join("System32")
                .join("nvcuda.dll")
                .try_exists()
                .unwrap_or(false)
            {
                return Self::Cuda;
            }
        }
        Self::Vulkan
    }

    /// Short UI button label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cuda => "NVIDIA CUDA (~640 MiB)",
            Self::Vulkan => "Vulkan — AMD / Intel / NVIDIA (~30 MiB)",
        }
    }
}

/// Downloadable `ggml-org/llama.cpp` archive asset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaArchiveAsset {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// Resolved `ggml-org/llama.cpp` release plan for a chosen [`LlamaBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaReleasePlan {
    pub tag_name: String,
    pub archives: Vec<LlamaArchiveAsset>,
}

/// Configuration for [`run_quick_setup`].
#[derive(Debug, Clone)]
pub struct QuickSetupOptions {
    pub vlm_dir: PathBuf,
    pub preset: VlmPreset,
    pub backend: LlamaBackend,
    pub lang: Lang,
}

/// Live progress snapshot emitted during Quick Setup.
#[derive(Debug, Clone)]
pub struct SetupProgress {
    pub step_index: usize,
    pub total_steps: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub message: String,
}

/// Summary returned after Quick Setup succeeds.
#[derive(Debug, Clone)]
pub struct SetupOutcome {
    pub vlm_dir: PathBuf,
    pub server_bin: PathBuf,
    pub model_path: PathBuf,
    pub mmproj_path: PathBuf,
    pub llama_tag: Option<String>,
}

/// Returns `%LOCALAPPDATA%\mediadiff\vlm`, creating nothing yet.
pub fn default_vlm_dir() -> Result<PathBuf, String> {
    let la = std::env::var_os("LOCALAPPDATA")
        .ok_or_else(|| "LOCALAPPDATA environment variable is not set".to_owned())?;
    Ok(PathBuf::from(la).join("mediadiff").join("vlm"))
}

/// Ensures `dir` exists and opens it in Windows Explorer.
pub fn open_vlm_folder(dir: &Path) -> Result<(), String> {
    ensure_clean_vlm_root(dir)?;
    fs::create_dir_all(dir).map_err(|e| format!("Failed to create '{}': {e}", dir.display()))?;
    #[cfg(windows)]
    {
        let root = std::env::var_os("SystemRoot")
            .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
        Command::new(root.join("explorer.exe"))
            .arg(dir)
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {e}"))?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Err("Opening folders is only supported on Windows".to_owned())
    }
}

/// Validates that `url` is strictly HTTPS on an allowed upstream host (GitHub or Hugging Face).
pub fn validate_setup_url(url: &str) -> Result<(), String> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err("URL contains invalid control or whitespace characters".to_owned());
    }
    let Some(rest) = url.strip_prefix("https://") else {
        return Err("Only HTTPS URLs are permitted for VLM Quick Setup".to_owned());
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err("Invalid HTTPS authority in setup URL".to_owned());
    }
    let host = authority
        .strip_suffix(":443")
        .unwrap_or(authority)
        .to_ascii_lowercase();
    let allowed = matches!(
        host.as_str(),
        "api.github.com"
            | "github.com"
            | "objects.githubusercontent.com"
            | "release-assets.githubusercontent.com"
            | "huggingface.co"
    );
    if !allowed {
        return Err(format!("Refused untrusted setup host '{host}'"));
    }
    Ok(())
}

#[derive(Deserialize)]
struct GhReleaseItem {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    assets: Vec<GhReleaseAsset>,
}

#[derive(Deserialize)]
struct GhReleaseAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    digest: Option<String>,
}

fn parse_github_sha256_digest(digest: Option<&str>) -> Option<String> {
    let hex = digest?.trim().strip_prefix("sha256:")?;
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

/// Selects the latest `b*` `ggml-org/llama.cpp` release containing matching Windows x64 archives.
pub fn parse_llama_releases_json(
    raw: &[u8],
    backend: LlamaBackend,
) -> Result<LlamaReleasePlan, String> {
    let items: Vec<GhReleaseItem> =
        serde_json::from_slice(raw).map_err(|e| format!("Invalid llama.cpp releases JSON: {e}"))?;
    for rel in items {
        // `ggml-org/llama.cpp` marks rolling `b*` builds as `prerelease: true`, so only skip
        // drafts and non-`b*` tags.
        if rel.draft || !rel.tag_name.starts_with('b') {
            continue;
        }
        match backend {
            LlamaBackend::Vulkan => {
                if let Some(a) = rel
                    .assets
                    .iter()
                    .find(|a| a.name.ends_with("-bin-win-vulkan-x64.zip"))
                {
                    validate_setup_url(&a.browser_download_url)?;
                    return Ok(LlamaReleasePlan {
                        tag_name: rel.tag_name,
                        archives: vec![LlamaArchiveAsset {
                            name: a.name.clone(),
                            url: a.browser_download_url.clone(),
                            size: a.size,
                            sha256: parse_github_sha256_digest(a.digest.as_deref()),
                        }],
                    });
                }
            }
            LlamaBackend::Cuda => {
                // Prefer highest CUDA series available (e.g. cuda-13.5 > cuda-12.4) with its
                // matching `cudart-llama-bin-win-cuda-<ver>-x64.zip` runtime archive.
                let mut cuda_bins: Vec<&GhReleaseAsset> = rel
                    .assets
                    .iter()
                    .filter(|a| {
                        a.name.starts_with("llama-")
                            && a.name.contains("-bin-win-cuda-")
                            && a.name.ends_with("-x64.zip")
                    })
                    .collect();
                cuda_bins.sort_by(|a, b| b.name.cmp(&a.name));
                for bin in cuda_bins {
                    let Some(cuda_ver) = extract_cuda_version(&bin.name) else {
                        continue;
                    };
                    let cudart_name = format!("cudart-llama-bin-win-cuda-{cuda_ver}-x64.zip");
                    let Some(cudart) = rel.assets.iter().find(|a| a.name == cudart_name) else {
                        continue;
                    };
                    validate_setup_url(&bin.browser_download_url)?;
                    validate_setup_url(&cudart.browser_download_url)?;
                    return Ok(LlamaReleasePlan {
                        tag_name: rel.tag_name,
                        archives: vec![
                            LlamaArchiveAsset {
                                name: bin.name.clone(),
                                url: bin.browser_download_url.clone(),
                                size: bin.size,
                                sha256: parse_github_sha256_digest(bin.digest.as_deref()),
                            },
                            LlamaArchiveAsset {
                                name: cudart.name.clone(),
                                url: cudart.browser_download_url.clone(),
                                size: cudart.size,
                                sha256: parse_github_sha256_digest(cudart.digest.as_deref()),
                            },
                        ],
                    });
                }
            }
        }
    }
    Err(format!(
        "No ggml-org/llama.cpp release with Windows x64 {backend:?} archives found"
    ))
}

fn extract_cuda_version(name: &str) -> Option<&str> {
    let rest = name.split("-bin-win-cuda-").nth(1)?;
    rest.strip_suffix("-x64.zip")
}

/// Queries GitHub for the latest `ggml-org/llama.cpp` Windows x64 archives for `backend`.
pub fn resolve_llama_release(backend: LlamaBackend) -> Result<LlamaReleasePlan, String> {
    validate_setup_url(LLAMA_CPP_RELEASES_API)?;
    let raw = curl_fetch_json(LLAMA_CPP_RELEASES_API)?;
    parse_llama_releases_json(&raw, backend)
}

/// Executes the full VLM Quick Setup: installs `llama-server.exe` (if missing) and downloads +
/// SHA-256 verifies the selected model and its vision projector into
/// `opts.vlm_dir`. Already-present files with matching size are skipped cleanly.
pub fn run_quick_setup(
    opts: &QuickSetupOptions,
    cancel: &AtomicBool,
    on_progress: impl Fn(SetupProgress),
) -> Result<SetupOutcome, String> {
    let lang = opts.lang;
    ensure_clean_vlm_root(&opts.vlm_dir)?;
    let server_dir = opts.vlm_dir.join("llama-server");
    let models_dir = opts.vlm_dir.join("models");
    let tmp_dir = opts.vlm_dir.join(".setup-tmp");
    fs::create_dir_all(&server_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", server_dir.display()))?;
    fs::create_dir_all(&models_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", models_dir.display()))?;

    let server_bin = server_dir.join("llama-server.exe");
    let need_server = !server_bin.is_file();
    let total_steps = 3;
    let mut llama_tag = None;

    // Step 1: llama-server.exe + GPU runtime DLLs
    if need_server {
        check_cancel(cancel, lang)?;
        on_progress(SetupProgress {
            step_index: 1,
            total_steps,
            downloaded_bytes: 0,
            total_bytes: 0,
            message: if lang == Lang::PtBr {
                "Consultando última versão do llama.cpp no GitHub...".to_owned()
            } else {
                "Querying latest llama.cpp release on GitHub...".to_owned()
            },
        });
        let plan = resolve_llama_release(opts.backend)?;
        llama_tag = Some(plan.tag_name.clone());
        fs::create_dir_all(&tmp_dir)
            .map_err(|e| format!("Failed to create temp setup folder: {e}"))?;

        let server_total: u64 = plan.archives.iter().map(|a| a.size).sum();
        let mut prior_bytes = 0u64;
        for archive in &plan.archives {
            check_cancel(cancel, lang)?;
            let part_path = tmp_dir.join(format!("{}.part", archive.name));
            let label = archive.name.clone();
            download_resumable(
                &archive.url,
                &part_path,
                archive.size,
                cancel,
                |got, _expected| {
                    let overall = (prior_bytes + got).min(server_total.max(prior_bytes + got));
                    on_progress(SetupProgress {
                        step_index: 1,
                        total_steps,
                        downloaded_bytes: overall,
                        total_bytes: server_total,
                        message: format_dl_msg(1, total_steps, &label, overall, server_total, lang),
                    });
                },
            )?;
            if let Some(expected_sha) = &archive.sha256 {
                on_progress(SetupProgress {
                    step_index: 1,
                    total_steps,
                    downloaded_bytes: prior_bytes + archive.size,
                    total_bytes: server_total,
                    message: format_verify_msg(&archive.name, lang),
                });
                let got_sha = sha256_file(&part_path)
                    .map_err(|e| format!("Failed to hash {}: {e}", archive.name))?;
                if got_sha != *expected_sha {
                    remove_temp_file(&part_path);
                    return Err(format!(
                        "SHA-256 mismatch for {}: expected {expected_sha}, got {got_sha}",
                        archive.name
                    ));
                }
            }
            let extract_stage = tmp_dir.join(format!("extract-{}", archive.name));
            fs::create_dir_all(&extract_stage)
                .map_err(|e| format!("Failed to create extraction folder: {e}"))?;
            extract_zip(&part_path, &extract_stage)?;
            verify_no_reparse_points(&extract_stage)?;
            copy_flat_files(&extract_stage, &server_dir)?;
            remove_temp_dir(&extract_stage);
            remove_temp_file(&part_path);
            prior_bytes += archive.size;
        }
        remove_temp_dir(&tmp_dir);
        if !server_bin.is_file() {
            return Err(format!(
                "Extracted llama.cpp archive did not contain {}",
                server_bin.display()
            ));
        }
    }

    // Step 2: vision projector
    let mmproj_path = ensure_hf_gguf(
        &models_dir,
        opts.preset.mmproj(),
        2,
        total_steps,
        lang,
        cancel,
        &on_progress,
    )?;

    // Step 3: main model
    let model_path = ensure_hf_gguf(
        &models_dir,
        opts.preset.main_model(),
        3,
        total_steps,
        lang,
        cancel,
        &on_progress,
    )?;

    Ok(SetupOutcome {
        vlm_dir: opts.vlm_dir.clone(),
        server_bin,
        model_path,
        mmproj_path,
        llama_tag,
    })
}

fn ensure_hf_gguf(
    models_dir: &Path,
    (base_url, filename, expected_size, expected_sha256): HfFile,
    step_index: usize,
    total_steps: usize,
    lang: Lang,
    cancel: &AtomicBool,
    on_progress: &impl Fn(SetupProgress),
) -> Result<PathBuf, String> {
    check_cancel(cancel, lang)?;
    let final_path = models_dir.join(filename);
    if let Ok(meta) = fs::metadata(&final_path)
        && meta.is_file()
        && meta.len() == expected_size
    {
        on_progress(SetupProgress {
            step_index,
            total_steps,
            downloaded_bytes: expected_size,
            total_bytes: expected_size,
            message: if lang == Lang::PtBr {
                format!("[{step_index}/{total_steps}] {filename} já instalado (pulando download).")
            } else {
                format!("[{step_index}/{total_steps}] {filename} already present (skipping).")
            },
        });
        return Ok(final_path);
    }

    let url = format!("{base_url}/{filename}");
    validate_setup_url(&url)?;
    let part_path = models_dir.join(format!("{filename}.part"));
    download_resumable(&url, &part_path, expected_size, cancel, |got, total| {
        on_progress(SetupProgress {
            step_index,
            total_steps,
            downloaded_bytes: got,
            total_bytes: total,
            message: format_dl_msg(step_index, total_steps, filename, got, total, lang),
        });
    })?;

    check_cancel(cancel, lang)?;
    on_progress(SetupProgress {
        step_index,
        total_steps,
        downloaded_bytes: expected_size,
        total_bytes: expected_size,
        message: format_verify_msg(filename, lang),
    });
    let actual_sha = sha256_file(&part_path)
        .map_err(|e| format!("Failed to compute SHA-256 of {filename}: {e}"))?;
    if actual_sha != expected_sha256 {
        remove_temp_file(&part_path);
        return Err(format!(
            "SHA-256 mismatch for {filename}: expected {expected_sha256}, got {actual_sha}"
        ));
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "atomic promotion of SHA-256 verified self-downloaded VLM model weight file"
    )]
    fs::rename(&part_path, &final_path)
        .map_err(|e| format!("Failed to finalize {filename}: {e}"))?;
    Ok(final_path)
}

fn check_cancel(cancel: &AtomicBool, lang: Lang) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err(if lang == Lang::PtBr {
            "Configuração cancelada pelo usuário (arquivos .part preservados para retomar)."
                .to_owned()
        } else {
            "Setup cancelled by user (.part files kept for resume).".to_owned()
        })
    } else {
        Ok(())
    }
}

fn format_dl_msg(
    step: usize,
    total_steps: usize,
    name: &str,
    got: u64,
    total: u64,
    lang: Lang,
) -> String {
    let got_mib = got as f64 / (1024.0 * 1024.0);
    let tot_mib = total as f64 / (1024.0 * 1024.0);
    let verb = if lang == Lang::PtBr {
        "Baixando"
    } else {
        "Downloading"
    };
    if total > 0 {
        let pct = (got as f64 / total as f64 * 100.0).clamp(0.0, 100.0);
        format!("[{step}/{total_steps}] {verb} {name}: {got_mib:.0} / {tot_mib:.0} MiB ({pct:.0}%)")
    } else {
        format!("[{step}/{total_steps}] {verb} {name}: {got_mib:.0} MiB")
    }
}

fn format_verify_msg(name: &str, lang: Lang) -> String {
    if lang == Lang::PtBr {
        format!("Verificando SHA-256 de {name}...")
    } else {
        format!("Verifying SHA-256 of {name}...")
    }
}

fn curl_fetch_json(url: &str) -> Result<Vec<u8>, String> {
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
        &MAX_API_JSON_BYTES.to_string(),
        "--user-agent",
        concat!("mediadiff/", env!("CARGO_PKG_VERSION")),
        "--header",
        "Accept: application/vnd.github+json",
    ])
    .arg(url);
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
    Ok(out.stdout)
}

fn download_resumable(
    url: &str,
    part_path: &Path,
    expected_size: u64,
    cancel: &AtomicBool,
    on_bytes: impl Fn(u64, u64),
) -> Result<(), String> {
    // If an existing `.part` file is already larger than expected, reset it cleanly.
    if let Ok(meta) = fs::metadata(part_path)
        && expected_size > 0
        && meta.len() > expected_size
    {
        remove_temp_file(part_path);
    }
    if let Ok(meta) = fs::metadata(part_path)
        && expected_size > 0
        && meta.len() == expected_size
    {
        on_bytes(expected_size, expected_size);
        return Ok(());
    }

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
        "20",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-C",
        "-",
        "--user-agent",
        concat!("mediadiff/", env!("CARGO_PKG_VERSION")),
        "--output",
    ])
    .arg(part_path)
    .arg(url)
    .stdout(std::process::Stdio::null())
    .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn curl.exe: {e}"))?;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Download cancelled".to_owned());
        }
        let got = fs::metadata(part_path).map_or(0, |m| m.len());
        on_bytes(got, expected_size);
        match child.try_wait() {
            Ok(Some(status)) => {
                if status.success() {
                    let final_len = fs::metadata(part_path).map_or(0, |m| m.len());
                    on_bytes(final_len, expected_size);
                    if final_len == 0 {
                        return Err("Downloaded file is empty".to_owned());
                    }
                    return Ok(());
                }
                let mut err_msg = String::new();
                if let Some(mut stderr) = child.stderr.take() {
                    use std::io::Read as _;
                    let _ = stderr.read_to_string(&mut err_msg);
                }
                let trimmed = err_msg.trim();
                return Err(if trimmed.is_empty() {
                    format!("Download failed with status {status}")
                } else {
                    format!("Download failed: {trimmed}")
                });
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(250)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Failed waiting for curl.exe: {e}"));
            }
        }
    }
}

fn copy_flat_files(src_dir: &Path, dst_dir: &Path) -> Result<(), String> {
    for entry in fs::read_dir(src_dir)
        .map_err(|e| format!("Cannot read extracted dir '{}': {e}", src_dir.display()))?
    {
        let entry = entry.map_err(|e| format!("Extracted entry error: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            copy_flat_files(&p, dst_dir)?;
        } else if p.is_file() {
            let Some(name) = p.file_name() else {
                continue;
            };
            fs::copy(&p, dst_dir.join(name))
                .map_err(|e| format!("Failed to install '{}': {e}", name.to_string_lossy()))?;
        }
    }
    Ok(())
}

/// If `vlm_dir` is a dangling directory junction or symlink (whose target was removed), clears the
/// broken reparse entry so `fs::create_dir_all` does not fail with Windows `ERROR_ALREADY_EXISTS`.
fn ensure_clean_vlm_root(vlm_dir: &Path) -> Result<(), String> {
    let Ok(sym) = fs::symlink_metadata(vlm_dir) else {
        return Ok(());
    };
    if fs::metadata(vlm_dir).is_ok() {
        return Ok(());
    }
    let is_broken_link = sym.file_type().is_symlink() || {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            (sym.file_attributes() & 0x0400) != 0
        }
        #[cfg(not(windows))]
        {
            false
        }
    };
    if is_broken_link {
        #[expect(
            clippy::disallowed_methods,
            reason = "remove broken dangling VLM directory junction before creating %LOCALAPPDATA%\\mediadiff\\vlm"
        )]
        fs::remove_dir(vlm_dir)
            .or_else(|_| {
                #[expect(
                    clippy::disallowed_methods,
                    reason = "fallback removal for dangling VLM symlink file"
                )]
                fs::remove_file(vlm_dir)
            })
            .map_err(|e| format!("Cannot clear broken VLM link '{}': {e}", vlm_dir.display()))?;
    }
    Ok(())
}

fn remove_temp_file(path: &Path) {
    #[expect(
        clippy::disallowed_methods,
        reason = "clean up self-created temporary or corrupted VLM setup .part file"
    )]
    let _ = fs::remove_file(path);
}

fn remove_temp_dir(path: &Path) {
    #[expect(
        clippy::disallowed_methods,
        reason = "clean up self-created temporary VLM setup staging directory"
    )]
    let _ = fs::remove_dir_all(path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_url_allowlist_permits_github_and_hf_only() {
        assert!(validate_setup_url(LLAMA_CPP_RELEASES_API).is_ok());
        assert!(validate_setup_url("https://github.com/ggml-org/llama.cpp/releases/download/b13528/llama-b13528-bin-win-vulkan-x64.zip").is_ok());
        assert!(validate_setup_url("http://huggingface.co/model.gguf").is_err());
        assert!(validate_setup_url("https://huggingface.co@evil.example/model.gguf").is_err());
        assert!(validate_setup_url("https://evil.example/llama.zip").is_err());
    }

    #[test]
    fn parses_llama_cpp_releases_for_cuda_and_vulkan_skipping_non_b_tags() {
        let json = br#"[
            {"tag_name": "v1.2.0", "draft": false, "prerelease": false, "assets": []},
            {"tag_name": "b99999", "draft": true, "prerelease": true, "assets": []},
            {
                "tag_name": "b13528",
                "draft": false,
                "prerelease": true,
                "assets": [
                    {
                        "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13528/cudart-llama-bin-win-cuda-12.4-x64.zip",
                        "size": 390000000,
                        "digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                    },
                    {
                        "name": "llama-b13528-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13528/llama-b13528-bin-win-cuda-12.4-x64.zip",
                        "size": 400000000,
                        "digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                    },
                    {
                        "name": "cudart-llama-bin-win-cuda-13.5-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13528/cudart-llama-bin-win-cuda-13.5-x64.zip",
                        "size": 426314199,
                        "digest": "sha256:c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"
                    },
                    {
                        "name": "llama-b13528-bin-win-cuda-13.5-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13528/llama-b13528-bin-win-cuda-13.5-x64.zip",
                        "size": 240449090,
                        "digest": "sha256:63bafdd18c76eb82427114536513541d085ccefc365ea7704c33e4ab4859507a"
                    },
                    {
                        "name": "llama-b13528-bin-win-vulkan-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13528/llama-b13528-bin-win-vulkan-x64.zip",
                        "size": 31107663,
                        "digest": "sha256:edeb03795d53cf4150749a99e7e0eb57ed569c39e9856c00ec9b112a1bb52066"
                    }
                ]
            }
        ]"#;

        let cuda = parse_llama_releases_json(json, LlamaBackend::Cuda).unwrap();
        assert_eq!(cuda.tag_name, "b13528");
        assert_eq!(cuda.archives.len(), 2);
        assert!(cuda.archives[0].name.contains("cuda-13.5"));
        assert!(
            cuda.archives[1]
                .name
                .contains("cudart-llama-bin-win-cuda-13.5")
        );
        assert!(cuda.archives[0].sha256.is_some());

        let vk = parse_llama_releases_json(json, LlamaBackend::Vulkan).unwrap();
        assert_eq!(vk.tag_name, "b13528");
        assert_eq!(vk.archives.len(), 1);
        assert!(vk.archives[0].name.ends_with("-bin-win-vulkan-x64.zip"));
    }

    #[test]
    fn pinned_model_presets_have_valid_sha256_and_sizes() {
        for preset in [VlmPreset::Qwen9B, VlmPreset::MiniCpmQ4KM] {
            for (base_url, name, size, sha) in [preset.main_model(), preset.mmproj()] {
                assert!(validate_setup_url(&format!("{base_url}/{name}")).is_ok());
                assert!(name.ends_with(".gguf"));
                assert!(size > 900_000_000);
                assert_eq!(sha.len(), 64);
                assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
            }
            assert!(preset.mmproj().1.contains("mmproj"));
        }
    }

    #[test]
    #[ignore = "requires live HTTPS access to GitHub API"]
    fn live_resolves_latest_llama_cpp_cuda_and_vulkan() {
        let cuda = resolve_llama_release(LlamaBackend::Cuda).expect("CUDA resolve failed");
        assert!(cuda.tag_name.starts_with('b'));
        assert_eq!(cuda.archives.len(), 2);
        let vk = resolve_llama_release(LlamaBackend::Vulkan).expect("Vulkan resolve failed");
        assert_eq!(vk.tag_name, cuda.tag_name);
        assert_eq!(vk.archives.len(), 1);
    }
}
