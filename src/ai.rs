//! Optional local OpenAI-compatible VLM/LLM client and portable `llama-server` supervisor
//! (`ADR 0003`, v1.0.0).
//!
//! Uses only Rust `std::net::TcpStream` + `serde_json` + existing `image` JPEG encoding so zero
//! external HTTP/TLS crates are added to `Cargo.toml`. Enforces a local-only privacy boundary
//! (`127.0.0.1`, `localhost`, `::1`, and RFC1918 private LAN addresses) unless explicitly allowed.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::comparer;
use crate::decode;
use crate::format;
use crate::header;
use crate::i18n::Lang;

/// Bumped whenever the system prompt or JSON schema changes so stale cached verdicts invalidate.
pub const AI_PROMPT_VERSION: u32 = 3;
/// Default local port used when auto-starting a portable `llama-server.exe`.
pub const DEFAULT_AI_ENDPOINT: &str = "http://127.0.0.1:18088";
/// Minimum confidence required for AI to promote (`Similar -> Variant`) or demote (`Similar -> Unrelated`).
pub const AI_RECLASSIFY_MIN_CONFIDENCE: f32 = 0.70;
/// Longest-side preview resolution sent to the local VLM (`768 px` scored 31/33 = 93.9% with MiniCPM-V-4.5).
const AI_IMAGE_MAX_SIDE: u32 = 768;
/// Cap response body bytes so a misbehaving server cannot exhaust RAM.
const MAX_HTTP_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum stored AI reason length in Unicode scalar values.
const MAX_REASON_CHARS: usize = 240;

/// Semantic relationship classified by the local VLM on a Yellow review pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiClass {
    NearIdentical,
    SameArtworkVariant,
    SameCharacterDiffPose,
    SameSeriesTemplate,
    Unrelated,
}

impl AiClass {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NearIdentical => "near_identical",
            Self::SameArtworkVariant => "same_artwork_variant",
            Self::SameCharacterDiffPose => "same_character_diff_pose",
            Self::SameSeriesTemplate => "same_series_template",
            Self::Unrelated => "unrelated",
        }
    }

    #[must_use]
    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "near_identical" => Some(Self::NearIdentical),
            "same_artwork_variant" => Some(Self::SameArtworkVariant),
            "same_character_diff_pose" => Some(Self::SameCharacterDiffPose),
            "same_series_template" => Some(Self::SameSeriesTemplate),
            "unrelated" => Some(Self::Unrelated),
            _ => None,
        }
    }
}

/// Structured verdict returned by the local VLM and persisted in SQLite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiVerdict {
    pub class: AiClass,
    pub confidence: f32,
    pub reason: String,
    pub model: String,
    pub prompt_version: u32,
}

/// Context passed alongside images so the VLM respects deterministic pixel/geometric facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiPairMode {
    /// Non-aligned `Similar` pair (zero RANSAC/gradient alignment): VLM distinguishes same
    /// character in another pose/style or matching series template vs. unrelated noise (or extreme
    /// crop missed by RANSAC) without falsely calling pose changes `same_artwork_variant`.
    SimilarSemantic,
    /// Borderline `Variant` (`16 <= geom < 40` or `cell_err >= 0.35 && grad < 0.50` border-only):
    /// distinguishes real outfit/expression/crop edits (`Variant`) from shared comic/card borders,
    /// watermarks, or static room backgrounds (`Similar`/`Unrelated`).
    BorderlineVariant,
    /// Structurally proven `Variant` or `NearIdentical` pair: VLM inspects and describes edits
    /// without ever downgrading pixel-proven safety boundaries.
    AlignedExplain,
}

/// Configuration for connecting to a local OpenAI-compatible VLM server (or spawning portable
/// `llama-server.exe` on demand).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiConfig {
    /// Base URL, e.g. `http://127.0.0.1:18088`, `http://127.0.0.1:11434` (Ollama),
    /// or `http://127.0.0.1:1234` (LM Studio).
    pub endpoint: String,
    /// Optional model identifier. When empty, auto-detected via `GET /v1/models`.
    #[serde(default)]
    pub model: String,
    /// When `false` (default), blocks non-loopback / non-RFC1918 endpoints so private photos never
    /// accidentally leave the local network.
    #[serde(default)]
    pub allow_remote_host: bool,
    /// Optional explicit path to `llama-server.exe`.
    #[serde(default)]
    pub llama_server_bin: Option<PathBuf>,
    /// Optional explicit path to the VLM `.gguf` weights.
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    /// Optional explicit path to the vision projector `*mmproj*.gguf`.
    #[serde(default)]
    pub mmproj_path: Option<PathBuf>,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            endpoint: DEFAULT_AI_ENDPOINT.to_owned(),
            model: String::new(),
            allow_remote_host: false,
            llama_server_bin: None,
            model_path: None,
            mmproj_path: None,
        }
    }
}

/// Auto-discovered local portable `llama-server` bundle (`llama-server.exe` + `.gguf` + `mmproj`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalVlmBundle {
    pub server_bin: PathBuf,
    pub model_path: PathBuf,
    pub mmproj_path: PathBuf,
}

/// Health and discovery probe result returned to Settings / UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiServerStatus {
    pub endpoint: String,
    pub reachable: bool,
    pub active_model: Option<String>,
    pub local_bundle: Option<LocalVlmBundle>,
    pub detail: String,
}

/// Errors produced by [`classify_pair`], [`probe_server`], or [`ManagedLlamaServer`].
#[derive(Debug)]
pub enum AiError {
    InvalidEndpoint(String),
    RemoteHostBlocked(String),
    Io(std::io::Error),
    HttpStatus { code: u16, body: String },
    Protocol(String),
    Image(String),
    Cancelled,
}

impl std::fmt::Display for AiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEndpoint(msg) => write!(f, "invalid AI endpoint: {msg}"),
            Self::RemoteHostBlocked(host) => write!(
                f,
                "blocked non-local AI host '{host}' (privacy guard allows localhost/LAN only)"
            ),
            Self::Io(e) => write!(f, "AI connection error: {e}"),
            Self::HttpStatus { code, body } => write!(f, "AI server HTTP {code}: {body}"),
            Self::Protocol(msg) => write!(f, "AI protocol error: {msg}"),
            Self::Image(msg) => write!(f, "AI image preparation failed: {msg}"),
            Self::Cancelled => f.write_str("AI review cancelled"),
        }
    }
}

impl std::error::Error for AiError {}

impl From<std::io::Error> for AiError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

// ---- Endpoint parsing & privacy boundary ---------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedEndpoint {
    host: String,
    port: u16,
    base_path: String,
}

fn parse_endpoint(raw: &str, allow_remote: bool) -> Result<ParsedEndpoint, AiError> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
        AiError::InvalidEndpoint("only plain local http:// endpoints are supported".into())
    })?;
    if rest.is_empty() || rest.contains('@') || rest.contains(' ') {
        return Err(AiError::InvalidEndpoint("malformed host".into()));
    }
    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/').to_owned()),
        None => (rest, String::new()),
    };
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed
            .find(']')
            .ok_or_else(|| AiError::InvalidEndpoint("unclosed IPv6 bracket".into()))?;
        let h = &bracketed[..end];
        let after = &bracketed[end + 1..];
        let p = if after.is_empty() {
            80
        } else if let Some(ps) = after.strip_prefix(':') {
            ps.parse::<u16>()
                .map_err(|_| AiError::InvalidEndpoint("invalid port".into()))?
        } else {
            return Err(AiError::InvalidEndpoint("invalid IPv6 authority".into()));
        };
        (h.to_owned(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| AiError::InvalidEndpoint("invalid port".into()))?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), 80)
    };
    if host.is_empty() {
        return Err(AiError::InvalidEndpoint("empty host".into()));
    }
    if !allow_remote && !is_local_host(&host) {
        return Err(AiError::RemoteHostBlocked(host));
    }
    Ok(ParsedEndpoint {
        host,
        port,
        base_path,
    })
}

/// True for loopback (`localhost`, `127.0.0.0/8`, `::1`) and RFC1918 private LAN addresses.
#[must_use]
pub fn is_local_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        Ok(IpAddr::V6(v6)) => v6.is_loopback() || ((v6.segments()[0] & 0xfe00) == 0xfc00),
        Err(_) => false,
    }
}

// ---- Minimal stdlib HTTP/1.1 client --------------------------------------------------------

fn http_request(
    ep: &ParsedEndpoint,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    timeout: Duration,
) -> Result<(u16, Vec<u8>), AiError> {
    let addr = format!("{}:{}", ep.host, ep.port);
    let sock_addr = addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| AiError::InvalidEndpoint(format!("could not resolve {addr}")))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_secs(5))?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;

    let full_path = format!("{}{path}", ep.base_path);
    let host_hdr = if ep.host.contains(':') {
        format!("[{}]:{}", ep.host, ep.port)
    } else {
        format!("{}:{}", ep.host, ep.port)
    };
    let mut req = format!(
        "{method} {full_path} HTTP/1.1\r\nHost: {host_hdr}\r\nAccept: application/json\r\nConnection: close\r\n"
    );
    if let Some(bytes) = body {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes())?;
    if let Some(bytes) = body {
        stream.write_all(bytes)?;
    }
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line)?;
    if n == 0 {
        return Err(AiError::Protocol("empty HTTP response".into()));
    }
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| AiError::Protocol(format!("bad status line: {}", status_line.trim())))?;

    let mut chunked = false;
    let mut content_len: Option<usize> = None;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if kl == "content-length" {
                content_len = vl.parse::<usize>().ok();
            }
        }
    }

    let mut out = Vec::new();
    if chunked {
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line)? == 0 {
                break;
            }
            let hex_part = sz_line.split(';').next().unwrap_or("").trim();
            let chunk_sz = usize::from_str_radix(hex_part, 16)
                .map_err(|_| AiError::Protocol(format!("bad chunk size: {hex_part}")))?;
            if chunk_sz == 0 {
                break;
            }
            if out.len().saturating_add(chunk_sz) > MAX_HTTP_RESPONSE_BYTES {
                return Err(AiError::Protocol(
                    "HTTP response exceeded 2 MiB limit".into(),
                ));
            }
            let start = out.len();
            out.resize(start + chunk_sz, 0);
            reader.read_exact(&mut out[start..])?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(len) = content_len {
        if len > MAX_HTTP_RESPONSE_BYTES {
            return Err(AiError::Protocol(
                "HTTP response exceeded 2 MiB limit".into(),
            ));
        }
        out.resize(len, 0);
        reader.read_exact(&mut out)?;
    } else {
        let mut limited = reader.take((MAX_HTTP_RESPONSE_BYTES + 1) as u64);
        limited.read_to_end(&mut out)?;
        if out.len() > MAX_HTTP_RESPONSE_BYTES {
            return Err(AiError::Protocol(
                "HTTP response exceeded 2 MiB limit".into(),
            ));
        }
    }
    Ok((code, out))
}

// ---- Local VLM bundle discovery & managed llama-server -------------------------------------

/// Searches standard local locations for a portable `llama-server.exe` + VLM `.gguf` + `mmproj`.
#[must_use]
pub fn discover_local_vlm(cfg: &AiConfig) -> Option<LocalVlmBundle> {
    if let (Some(bin), Some(m), Some(mm)) =
        (&cfg.llama_server_bin, &cfg.model_path, &cfg.mmproj_path)
        && bin.is_file()
        && m.is_file()
        && mm.is_file()
    {
        return Some(LocalVlmBundle {
            server_bin: bin.clone(),
            model_path: m.clone(),
            mmproj_path: mm.clone(),
        });
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push(dir.join("vlm"));
        roots.push(dir.to_path_buf());
    }
    if let Some(la) = std::env::var_os("LOCALAPPDATA") {
        roots.push(PathBuf::from(la).join("mediadiff").join("vlm"));
    }
    roots.push(PathBuf::from(r"D:\mediadiff-test\vlm"));

    for root in roots {
        let bin = if root.join("llama-server").join("llama-server.exe").is_file() {
            root.join("llama-server").join("llama-server.exe")
        } else if root.join("llama-server.exe").is_file() {
            root.join("llama-server.exe")
        } else {
            continue;
        };
        let models_dir = if root.join("models").is_dir() {
            root.join("models")
        } else {
            root
        };
        if let Some((model_path, mmproj_path)) = find_gguf_pair(&models_dir) {
            return Some(LocalVlmBundle {
                server_bin: bin,
                model_path,
                mmproj_path,
            });
        }
    }
    None
}

fn find_gguf_pair(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut models: Vec<(u64, PathBuf)> = Vec::new();
    let mut mmprojs: Vec<(u64, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".gguf") {
            continue;
        }
        let sz = entry.metadata().map_or(0, |m| m.len());
        if lower.contains("mmproj") {
            mmprojs.push((sz, p));
        } else {
            models.push((sz, p));
        }
    }
    // Prefer largest main model and Q8_0/f16 mmproj deterministically.
    models.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    mmprojs.sort_by(|a, b| a.1.cmp(&b.1));
    Some((models.first()?.1.clone(), mmprojs.first()?.1.clone()))
}

/// Probes `cfg.endpoint` (`GET /health` and `GET /v1/models`) and checks for a local VLM bundle.
#[must_use]
pub fn probe_server(cfg: &AiConfig) -> AiServerStatus {
    let local_bundle = discover_local_vlm(cfg);
    let ep = match parse_endpoint(&cfg.endpoint, cfg.allow_remote_host) {
        Ok(ep) => ep,
        Err(e) => {
            return AiServerStatus {
                endpoint: cfg.endpoint.clone(),
                reachable: false,
                active_model: None,
                local_bundle,
                detail: e.to_string(),
            };
        }
    };

    // OpenAI-compatible servers (Ollama, LM Studio, llama-server) all serve `/v1/models`.
    if let Ok((200, body)) = http_request(&ep, "GET", "/v1/models", None, Duration::from_secs(3)) {
        let active_model = parse_first_model_id(&body)
            .or_else(|| (!cfg.model.trim().is_empty()).then(|| cfg.model.trim().to_owned()));
        return AiServerStatus {
            endpoint: cfg.endpoint.clone(),
            reachable: true,
            active_model,
            local_bundle,
            detail: "connected".into(),
        };
    }

    if let Ok((200, _)) = http_request(&ep, "GET", "/health", None, Duration::from_secs(3)) {
        return AiServerStatus {
            endpoint: cfg.endpoint.clone(),
            reachable: true,
            active_model: (!cfg.model.trim().is_empty()).then(|| cfg.model.trim().to_owned()),
            local_bundle,
            detail: "healthy".into(),
        };
    }

    AiServerStatus {
        endpoint: cfg.endpoint.clone(),
        reachable: false,
        active_model: None,
        local_bundle,
        detail: "not running".into(),
    }
}

fn parse_first_model_id(body: &[u8]) -> Option<String> {
    let v: Value = serde_json::from_slice(body).ok()?;
    v.get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()
        .map(ToOwned::to_owned)
}

/// Supervised portable `llama-server.exe` child process bound strictly to `127.0.0.1`.
/// Terminates and reaps the child cleanly on [`Drop`].
pub struct ManagedLlamaServer {
    child: Child,
    endpoint: String,
    model_name: String,
}

impl ManagedLlamaServer {
    /// Spawns `bundle.server_bin` on `127.0.0.1:<port>` and waits until `/health` returns 200
    /// (or `cancel` is tripped / 60s timeout expires).
    ///
    /// # Errors
    /// Returns an error if spawning fails, the process exits early, or startup times out.
    pub fn start(bundle: &LocalVlmBundle, port: u16, cancel: &AtomicBool) -> Result<Self, AiError> {
        let model_name = bundle
            .model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-vlm")
            .to_owned();
        let mut cmd = Command::new(&bundle.server_bin);
        cmd.arg("-m")
            .arg(&bundle.model_path)
            .arg("--mmproj")
            .arg(&bundle.mmproj_path)
            .arg("--alias")
            .arg(&model_name)
            .arg("-ngl")
            .arg("99")
            .arg("-c")
            .arg("4096")
            .arg("-fa")
            .arg("on")
            .arg("--reasoning")
            .arg("off")
            .arg("--reasoning-budget")
            .arg("0")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let child = cmd.spawn()?;
        let endpoint = format!("http://127.0.0.1:{port}");
        let mut guard = Self {
            child,
            endpoint,
            model_name,
        };

        let ep = parse_endpoint(&guard.endpoint, false)?;
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if cancel.load(Ordering::Relaxed) {
                return Err(AiError::Cancelled);
            }
            if let Ok(Some(st)) = guard.child.try_wait() {
                return Err(AiError::Protocol(format!(
                    "llama-server exited early with {st}"
                )));
            }
            if let Ok((200, _)) = http_request(&ep, "GET", "/health", None, Duration::from_secs(2))
            {
                return Ok(guard);
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        Err(AiError::Protocol(
            "llama-server did not become ready within 60 s".into(),
        ))
    }

    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedLlamaServer {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---- Image encoding (base64 JPEG data URL) -------------------------------------------------

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn load_vlm_rgba(path: &Path) -> Option<decode::RgbaImage> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > comparer::MAX_PREVIEW_FILE_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let kind = format::sniff(&bytes[..bytes.len().min(format::SNIFF_LEN)], path);
    let hdr = header::parse(kind, &bytes);
    if hdr.width > 0 && hdr.height > 0 && hdr.pixels() > decode::MAX_PIXELS {
        return None;
    }
    if !matches!(kind, format::Kind::Heif | format::Kind::Avif)
        && let Ok(dyn_img) = image::load_from_memory(&bytes)
    {
        let rgba_buf = dyn_img.to_rgba8();
        let raw = decode::RgbaImage {
            width: rgba_buf.width(),
            height: rgba_buf.height(),
            rgba: rgba_buf.into_raw(),
        };
        let oriented = decode::apply_orientation(raw, hdr.orientation);
        let long = oriented.width.max(oriented.height);
        if long <= AI_IMAGE_MAX_SIDE {
            return Some(oriented);
        }
        let scale = f64::from(AI_IMAGE_MAX_SIDE) / f64::from(long);
        let nw = ((f64::from(oriented.width) * scale).round() as u32).max(1);
        let nh = ((f64::from(oriented.height) * scale).round() as u32).max(1);
        if let Some(buf) =
            image::RgbaImage::from_raw(oriented.width, oriented.height, oriented.rgba)
        {
            let resized =
                image::imageops::resize(&buf, nw, nh, image::imageops::FilterType::Lanczos3);
            return Some(decode::RgbaImage {
                width: nw,
                height: nh,
                rgba: resized.into_raw(),
            });
        }
    }
    // Fallback for HEIF/AVIF (WIC) or unusual encodings.
    comparer::load_preview_from_disk(path).map(|arc| (*arc).clone())
}

fn load_jpeg_data_url(path: &Path) -> Result<String, AiError> {
    let img = load_vlm_rgba(path)
        .ok_or_else(|| AiError::Image(format!("could not decode {}", path.display())))?;
    let mut rgb = Vec::with_capacity((img.width as usize) * (img.height as usize) * 3);
    for px in img.rgba.as_chunks::<4>().0 {
        // Composite over mid-gray so transparent borders remain neutral.
        let a = u16::from(px[3]);
        let inv = 255 - a;
        rgb.push(((u16::from(px[0]) * a + 128 * inv) / 255) as u8);
        rgb.push(((u16::from(px[1]) * a + 128 * inv) / 255) as u8);
        rgb.push(((u16::from(px[2]) * a + 128 * inv) / 255) as u8);
    }
    let mut jpeg = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 85);
    enc.encode(&rgb, img.width, img.height, image::ExtendedColorType::Rgb8)
        .map_err(|e| AiError::Image(e.to_string()))?;
    Ok(format!("data:image/jpeg;base64,{}", base64_encode(&jpeg)))
}

// ---- VLM classification call ---------------------------------------------------------------

fn system_prompt(mode: AiPairMode, lang: Lang) -> String {
    let lang_note = if lang == Lang::PtBr {
        "Write `reason` in concise Brazilian Portuguese (max 140 characters)."
    } else {
        "Write `reason` in concise English (max 140 characters)."
    };
    match mode {
        AiPairMode::SimilarSemantic => format!(
            "You compare Image A (first) and Image B (second). Pixel matching already proved they \
             are NOT the exact same aligned pose/drawing. Classify their relationship into exactly \
             one of:\n\
             - same_artwork_variant: ONLY if one is clearly a cropped, zoomed, rotated, or \
             recolored version of the EXACT same base drawing/composition (same subject and exact \
             same pose/shot — NOT front-vs-back, NOT two different poses, NOT two separate photos \
             in the same room).\n\
             - same_character_diff_pose: the SAME character or real person in a DIFFERENT pose, \
             angle (e.g. front vs back), camera shot, scene, or art style.\n\
             - same_series_template: DIFFERENT characters that share the SAME fixed layout/series \
             template: matching comic/caption frame border (e.g. identical border box + black \
             caption bar + artist logo), matching store/dakimakura mockup with identical \
             watermarks, or matching multi-character lineup sheet on the same plain background and \
             artist style.\n\
             - unrelated: DIFFERENT characters/subjects in DIFFERENT standalone compositions with \
             no shared border/card/sheet template (only superficial colors, lighting, or generic \
             clothing like bikinis).\n\
             {lang_note} Output JSON only."
        ),
        AiPairMode::BorderlineVariant => format!(
            "You compare Image A (first) and Image B (second). Classify their relationship into \
             exactly one of:\n\
             - same_artwork_variant: the SAME base drawing or photograph (same character/subject \
             AND same overall body pose/composition) with an edit: outfit/clothing/nude change, \
             facial expression or accessory change, background/color/lighting swap, \
             crop/zoom/rotation, watermark/signature/border/speech-bubble text edit. NOT two \
             separate photos in the same room with changed posture/distance, and NOT two different \
             characters in a shared template.\n\
             - same_character_diff_pose: the SAME character or real person in a clearly DIFFERENT \
             body pose, camera angle (e.g. front vs back, standing vs lying), separate camera shot, \
             scene, or different art style.\n\
             - same_series_template: DIFFERENT characters that share the SAME fixed layout/series \
             template: matching comic/caption frame border (e.g. identical border box + black \
             caption bar + artist logo), matching store/dakimakura mockup with identical \
             watermarks, or matching multi-character lineup sheet on the same plain background and \
             artist style.\n\
             - unrelated: DIFFERENT characters/subjects in DIFFERENT standalone compositions with \
             no shared border/card/sheet template (only superficial colors, lighting, or generic \
             clothing like bikinis).\n\
             {lang_note} Output JSON only."
        ),
        AiPairMode::AlignedExplain => format!(
            "You compare Image A (first) and Image B (second), which pixel/geometric verification \
             already confirmed share the same base artwork. Identify what actually differs between \
             them (e.g., outfit change, glasses/expression, background swap, watermark/signature, \
             speech bubble/text, crop/zoom, border, or only compression/contrast). \
             Use `same_artwork_variant` for any intentional content/crop/text edit and \
             `near_identical` only if no content changed. {lang_note} Output JSON only."
        ),
    }
}

fn response_schema() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "pair_verdict",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "class": {
                        "type": "string",
                        "enum": [
                            "near_identical",
                            "same_artwork_variant",
                            "same_character_diff_pose",
                            "same_series_template",
                            "unrelated"
                        ]
                    },
                    "confidence": { "type": "number" },
                    "reason": { "type": "string" }
                },
                "required": ["class", "confidence", "reason"],
                "additionalProperties": false
            }
        }
    })
}

/// Calls the configured local OpenAI-compatible VLM server to classify `(path_a, path_b)`.
///
/// # Errors
/// Returns an [`AiError`] if the endpoint is invalid/blocked, the images cannot decode,
/// the server fails or times out, or the returned JSON is invalid.
pub fn classify_pair(
    cfg: &AiConfig,
    path_a: &Path,
    path_b: &Path,
    mode: AiPairMode,
    lang: Lang,
) -> Result<AiVerdict, AiError> {
    let ep = parse_endpoint(&cfg.endpoint, cfg.allow_remote_host)?;
    let url_a = load_jpeg_data_url(path_a)?;
    let url_b = load_jpeg_data_url(path_b)?;

    let model = if cfg.model.trim().is_empty() {
        http_request(&ep, "GET", "/v1/models", None, Duration::from_secs(3))
            .ok()
            .filter(|(c, _)| *c == 200)
            .and_then(|(_, b)| parse_first_model_id(&b))
            .unwrap_or_else(|| "local-vlm".to_owned())
    } else {
        cfg.model.trim().to_owned()
    };

    let user_text = match mode {
        AiPairMode::SimilarSemantic | AiPairMode::BorderlineVariant => {
            "Compare Image A and Image B. Choose `same_artwork_variant`, \
             `same_character_diff_pose`, `same_series_template`, or `unrelated`. Return JSON."
        }
        AiPairMode::AlignedExplain => {
            "Compare Image A and Image B and describe any visible edit (crop, border, text, \
             signature, outfit, expression, background) or confirm only compression/contrast. Return JSON."
        }
    };

    let payload = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 140,
        "response_format": response_schema(),
        "messages": [
            { "role": "system", "content": system_prompt(mode, lang) },
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": user_text },
                    { "type": "image_url", "image_url": { "url": url_a } },
                    { "type": "image_url", "image_url": { "url": url_b } }
                ]
            }
        ]
    });

    let body_bytes = serde_json::to_vec(&payload).map_err(|e| AiError::Protocol(e.to_string()))?;
    let (code, resp_bytes) = http_request(
        &ep,
        "POST",
        "/v1/chat/completions",
        Some(&body_bytes),
        Duration::from_secs(60),
    )?;
    if code != 200 {
        let snippet = String::from_utf8_lossy(&resp_bytes);
        let short: String = snippet.chars().take(200).collect();
        return Err(AiError::HttpStatus { code, body: short });
    }

    parse_chat_completion_verdict(&resp_bytes, &model)
}

fn parse_chat_completion_verdict(
    resp_bytes: &[u8],
    fallback_model: &str,
) -> Result<AiVerdict, AiError> {
    let root: Value =
        serde_json::from_slice(resp_bytes).map_err(|e| AiError::Protocol(e.to_string()))?;
    let model = root
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_model)
        .to_owned();
    let content = root
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| AiError::Protocol("missing choices[0].message.content".into()))?;

    // Handle models that wrap JSON inside ```json ... ``` fences even when grammar isn't strict.
    let cleaned = extract_json_object(content);
    #[derive(Deserialize)]
    struct RawVerdict {
        class: AiClass,
        confidence: f32,
        reason: String,
    }
    let parsed: RawVerdict = serde_json::from_str(cleaned)
        .map_err(|e| AiError::Protocol(format!("invalid verdict JSON ({e}): {cleaned}")))?;
    let confidence = if parsed.confidence.is_finite() {
        parsed.confidence.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let reason: String = parsed
        .reason
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(MAX_REASON_CHARS)
        .collect();
    Ok(AiVerdict {
        class: parsed.class,
        confidence,
        reason,
        model,
        prompt_version: AI_PROMPT_VERSION,
    })
}

fn extract_json_object(s: &str) -> &str {
    let trimmed = s.trim();
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start <= end
    {
        return &trimmed[start..=end];
    }
    trimmed
}

/// Default persistence path for user AI settings (`%LOCALAPPDATA%\mediadiff\ai-config.json`).
#[must_use]
pub fn default_config_path() -> PathBuf {
    if let Some(la) = std::env::var_os("LOCALAPPDATA") {
        PathBuf::from(la).join("mediadiff").join("ai-config.json")
    } else {
        PathBuf::from("ai-config.json")
    }
}

/// Loads saved [`AiConfig`] if present, falling back cleanly to [`AiConfig::default`].
#[must_use]
pub fn load_config(path: &Path) -> AiConfig {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Saves [`AiConfig`] into the app-local settings directory (never touches user image folders).
///
/// # Errors
/// Returns an I/O or serialization error if writing fails.
pub fn save_config(path: &Path, cfg: &AiConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.write_all(json.as_bytes()).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn privacy_guard_allows_localhost_and_rfc1918_and_blocks_public_hosts() {
        assert!(parse_endpoint("http://127.0.0.1:18088", false).is_ok());
        assert!(parse_endpoint("http://localhost:11434", false).is_ok());
        assert!(parse_endpoint("http://10.0.0.3:8080", false).is_ok());
        assert!(parse_endpoint("http://192.168.1.50:1234", false).is_ok());
        assert!(matches!(
            parse_endpoint("http://api.openai.com:80", false),
            Err(AiError::RemoteHostBlocked(_))
        ));
        assert!(matches!(
            parse_endpoint("https://127.0.0.1:8080", false),
            Err(AiError::InvalidEndpoint(_))
        ));
    }

    #[test]
    fn base64_and_json_verdict_parser_handle_fences_and_clamping() {
        assert_eq!(base64_encode(b"mediadiff"), "bWVkaWFkaWZm");
        let resp = json!({
            "model": "qwen3-vl-8b",
            "choices": [{
                "message": {
                    "content": "```json\n{\"class\":\"same_character_diff_pose\",\"confidence\":1.5,\"reason\":\"Same character   front vs back\"}\n```"
                }
            }]
        });
        let v =
            parse_chat_completion_verdict(&serde_json::to_vec(&resp).unwrap(), "fallback").unwrap();
        assert_eq!(v.class, AiClass::SameCharacterDiffPose);
        assert!((v.confidence - 1.0).abs() < 1e-6);
        assert_eq!(v.reason, "Same character front vs back");
        assert_eq!(v.model, "qwen3-vl-8b");
    }

    #[test]
    fn mock_local_openai_server_round_trips_probe_and_classify() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                let _ = reader.read_line(&mut req_line);
                let mut content_len = 0usize;
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                        break;
                    }
                    if let Some((k, v)) = h.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
                if content_len > 0 {
                    let mut discard = vec![0u8; content_len];
                    let _ = reader.read_exact(&mut discard);
                }
                let body = if req_line.starts_with("GET /v1/models") {
                    r#"{"data":[{"id":"mock-vlm-8b"}]}"#.to_owned()
                } else {
                    r#"{"model":"mock-vlm-8b","choices":[{"message":{"content":"{\"class\":\"unrelated\",\"confidence\":0.96,\"reason\":\"Different characters.\"}"}}]}"#.to_owned()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let cfg = AiConfig {
            endpoint: format!("http://127.0.0.1:{port}"),
            ..AiConfig::default()
        };
        let status = probe_server(&cfg);
        assert!(status.reachable);
        assert_eq!(status.active_model.as_deref(), Some("mock-vlm-8b"));

        // Write two tiny valid PNGs to temp dir and classify them via the mock server.
        let dir = std::env::temp_dir().join(format!("mediadiff-ai-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pa = dir.join("a.png");
        let pb = dir.join("b.png");
        let img = image::RgbaImage::from_pixel(32, 32, image::Rgba([80, 120, 200, 255]));
        img.save(&pa).unwrap();
        img.save(&pb).unwrap();

        let verdict = classify_pair(&cfg, &pa, &pb, AiPairMode::SimilarSemantic, Lang::En).unwrap();
        assert_eq!(verdict.class, AiClass::Unrelated);
        assert_eq!(verdict.model, "mock-vlm-8b");
        assert!((verdict.confidence - 0.96).abs() < 1e-4);

        let _ = server.join();
        #[expect(
            clippy::disallowed_methods,
            reason = "test cleanup of its own temp dir"
        )]
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local llama-server + GGUF model in D:\\mediadiff-test\\vlm and read-only corpus"]
    fn live_local_vlm_round_trip_pt_br_and_en() {
        let base_cfg = AiConfig::default();
        let bundle = discover_local_vlm(&base_cfg).expect("expected local VLM bundle");
        let cancel = AtomicBool::new(false);
        let mut srv = ManagedLlamaServer::start(&bundle, 18099, &cancel)
            .expect("llama-server failed to start");
        let cfg = AiConfig {
            endpoint: srv.endpoint().to_owned(),
            ..AiConfig::default()
        };
        let status = probe_server(&cfg);
        assert!(status.reachable, "server should be reachable after start");

        let root = Path::new(r"F:\USER\Pictures\WTGQ\Hentai");
        // 1. Front vs back same character -> SameCharacterDiffPose in PT-BR
        let v_pose = classify_pair(
            &cfg,
            &root.join("55115efb1c3713e05b480c229ffa4e3409ae5c6a.png"),
            &root.join("c88501b52558fd2ac15c825ff0098802249fce6f.png"),
            AiPairMode::SimilarSemantic,
            Lang::PtBr,
        )
        .expect("v_pose classify failed");
        eprintln!("LIVE_VLM_POSE: {v_pose:?}");
        assert_eq!(v_pose.class, AiClass::SameCharacterDiffPose);
        assert!(!v_pose.reason.is_empty());

        // 2. Different characters -> Unrelated in EN
        let v_unrel = classify_pair(
            &cfg,
            &root.join("3c.png"),
            &root.join("elegg.png"),
            AiPairMode::SimilarSemantic,
            Lang::En,
        )
        .expect("v_unrel classify failed");
        eprintln!("LIVE_VLM_UNREL: {v_unrel:?}");
        assert_eq!(v_unrel.class, AiClass::Unrelated);
        assert!(!v_unrel.reason.is_empty());

        // 3. Cropped same artwork -> SameArtworkVariant in PT-BR
        let v_crop = classify_pair(
            &cfg,
            &root.join("0877f4dbd52659b81f028b274891bfc1.jpg"),
            &root.join("439f3fd0e152fd329738e40b322e2cc4.jpeg"),
            AiPairMode::SimilarSemantic,
            Lang::PtBr,
        )
        .expect("v_crop classify failed");
        eprintln!("LIVE_VLM_CROP: {v_crop:?}");
        assert_eq!(v_crop.class, AiClass::SameArtworkVariant);
        assert!(!v_crop.reason.is_empty());

        // 4–7. Prompt v2 + Option 2A benchmark: shared card/sheet templates & IRL same-room diff
        // photo must classify as SameCharacterDiffPose (`Similar`), while unrelated bikini/outfit
        // collisions remain `Unrelated` (zero false-positive spike).
        let irl = Path::new(r"F:\USER\Pictures\WTGQ\IRL");
        let extra_cases: [(&str, PathBuf, PathBuf, AiPairMode, &[AiClass]); 8] = [
            (
                "MOE_518_monika_yuri",
                root.join("02cc96ad1f48a2cd2d18d213e9adcb0c.jpg"),
                root.join("3d763d704c501dd36e3fe940ca9a7df3.jpeg"),
                AiPairMode::BorderlineVariant,
                &[AiClass::SameSeriesTemplate, AiClass::SameCharacterDiffPose],
            ),
            (
                "MOE_962_natsuki_sayori",
                root.join("6eef5a94034af63ba8584c8a55265e0c.jpeg"),
                root.join("dff6e93c5b7d542c50747ed98217b721.jpeg"),
                AiPairMode::SimilarSemantic,
                &[AiClass::SameSeriesTemplate, AiClass::SameCharacterDiffPose],
            ),
            (
                "OTO_508_sheets",
                root.join("HZHsp2WXYAEjrp9.jpg"),
                root.join("HZHsp2XWEAA_2z7.jpg"),
                AiPairMode::BorderlineVariant,
                &[AiClass::SameSeriesTemplate, AiClass::SameCharacterDiffPose],
            ),
            (
                "DRUNKOAK_551_border",
                root.join("129199561_p2.png"),
                root.join("129199561_p7.png"),
                AiPairMode::BorderlineVariant,
                &[AiClass::SameSeriesTemplate, AiClass::SameCharacterDiffPose],
            ),
            (
                "ALBEDO_367_outfit",
                root.join("Overlord Albedo (Casual, No Panty).jpg"),
                root.join("Overlord Albedo (Nude).jpg"),
                AiPairMode::BorderlineVariant,
                &[AiClass::SameArtworkVariant],
            ),
            (
                "IRL_6_same_room",
                irl.join("IMG_9121.jpeg"),
                irl.join("IMG_9122.jpeg"),
                AiPairMode::SimilarSemantic,
                &[AiClass::SameCharacterDiffPose],
            ),
            (
                "UNREL_507_cloth",
                root.join("cb662a4d72d67935811d9bdacc9fc1b6.jpeg"),
                root.join("Gi_XB2UWEAAlUgn.jpg"),
                AiPairMode::SimilarSemantic,
                &[AiClass::Unrelated],
            ),
            (
                "UNREL_515_bikini",
                root.join("95a58bb065164cdbfbf6ad9bdeef7317.jpeg"),
                root.join("FYo2Ap4UsAAeIYV.jpg"),
                AiPairMode::SimilarSemantic,
                &[AiClass::Unrelated],
            ),
        ];
        let mut mismatches = Vec::new();
        for (tag, pa, pb, mode, allowed) in extra_cases {
            let v = classify_pair(&cfg, &pa, &pb, mode, Lang::PtBr)
                .unwrap_or_else(|e| panic!("{tag} classify failed: {e}"));
            let ok = allowed.contains(&v.class);
            eprintln!("LIVE_VLM_{tag}: ok={ok} allowed={allowed:?} got={v:?}");
            assert!(!v.reason.is_empty());
            if !ok {
                mismatches.push(format!("{tag}: got {:?} ({})", v.class, v.reason));
            }
        }
        srv.stop();
        assert!(mismatches.is_empty(), "mismatches: {mismatches:?}");
        let after = probe_server(&cfg);
        assert!(!after.reachable, "server should be offline after stop");
    }
}
