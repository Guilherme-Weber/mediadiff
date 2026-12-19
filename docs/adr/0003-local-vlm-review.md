# ADR 0003: Optional local VLM review for Yellow alerts via OpenAI-compatible HTTP

- **Status:** Accepted
- **Date:** 2026-12-18
- **Supersedes:** none

## Context

`mediadiff` v0.2.0 achieves `0.021%` false-green rate in Stage 4 using deterministic Oklab pixel verification, affine tone-fit, aligned gradient cosine (`grad_cos`), and pure-Rust multi-scale Harris + 64-D gradient-grid keypoint RANSAC (`src/verify/geom.rs`). That geometric stack cleanly separates `Green`, `Near-identical`, and structurally aligned `Variant` pairs (including crops, borders, speech bubbles, signatures, glasses, mouth edits, and background swaps).

One boundary cannot be solved by pixel or geometric signals alone: the `Similar` queue contains pairs with zero shared pixel geometry that are either:
1. **Same character in a different pose, angle, or art style** (e.g., front vs. back view, different redraw style), or
2. **Unrelated subjects** that only superficially share generic clothing, colors, or background.

A measured Spike on 19 real hard pairs (`Qwen3-VL-8B-Instruct-abliterated-v2.0` `Q4_K_M` + `mmproj-Q8_0` via `llama-server.exe` `b13435` CUDA 13.5 on RTX 5070 Ti 16 GB) established:
- Server startup: `8.2 s`, VRAM usage: `~6.4 GiB` delta (`7.5 / 16.0 GiB` total), latency: `~1.3 s/pair`, `0 / 19` refusals on illustrated/adult artwork.
- On the 7 non-aligned `Similar` pairs: **`7 / 7` (`100%`)** exact separation between `same_character_diff_pose` (`3 / 3`) and `unrelated` (`4 / 4`).
- On the 4 cropped `Variant` pairs: **`4 / 4` (`100%`)** confirmed with accurate natural-language explanations.
- On micro-pixel edits (`4 px` glasses/mouth), downscaled 448–512 px VLM input misses fine pixel spikes that Oklab `micro_spike` already detects with `100%` certainty.

## Decision

1. **Optional local OpenAI-compatible HTTP client (`src/ai.rs`) with zero new Cargo dependencies.**
   - Speaks `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (strict JSON Schema `response_format`) over `std::net::TcpStream` + `serde_json`.
   - Connects directly to any running local server (`llama-server`, Ollama, LM Studio) and can auto-start/stop a portable `llama-server.exe` discovered under `vlm/` (bound to `127.0.0.1`, cleanly terminated on stop/drop).
   - **Privacy boundary:** rejects non-loopback/non-RFC1918 endpoints by default (`allow_remote_host = false`) so private user images never leave the local network accidentally.
2. **Strict hybrid authority boundary (never loosens Green or pixel-proven Variant).**
   - AI never touches `Green` and never performs deletions.
   - AI never downgrades a `Near-identical` pair, a pixel-aligned `Variant` (`cell_err <= 0.20` or `grad_cos >= 0.50`), a confirmed crop (`crop_ncc`), or a strong geometric match (`geom_inliers >= 40`); on those pairs AI only attaches an optional human-readable explanation.
   - On `Similar` pairs and borderline low-inlier geometric-only `Variant` pairs (`16 <= geom_inliers < 40`, no pixel alignment — e.g. shared store watermarks or static room backgrounds in IRL photos):
     - `same_artwork_variant` (`confidence >= 0.70`) classifies as `YellowCategory::Variant`.
     - `same_character_diff_pose` and `same_series_template` classify as `YellowCategory::Similar` with an AI badge and explanation.
     - `unrelated` (`confidence >= 0.70`) routes to `YellowCategory::Unrelated` (kept inspectable in its own filter pill, excluded from `All` active review noise so zero pairs are silently deleted).
3. **Durable SQLite persistence and pair cache.**
   - Every AI verdict is saved immediately into `StoredYellowAlert` (`#[serde(default)]` fields, backward-compatible with v0.2.0 sessions) and cached by `(hash_a, hash_b, model, prompt_version, lang)` in `cache.sqlite` so re-scans reuse prior verdicts at `0 ms`.
4. **Post-`1.0.0` model scaling roadmap.**
   - Because `src/ai.rs` is decoupled from model weights via OpenAI-compatible HTTP, benchmarking higher-precision (`Q8_0`) or larger (`12B–14B`) local VLMs and higher preview resolutions on 16 GB GPUs (e.g. RTX 5070 Ti) against a curated labeled benchmark set requires zero architectural rework.

## Rejected alternatives

- **Embedding `llama.cpp` via C++ FFI crates (`llama-cpp-2`):** violates `#![deny(unsafe_code)]`, adds CMake/CUDA build-time fragility to `windows-2025` CI, bloats binary size, and locks users to one backend.
- **Bundling 5 GB VLM weights inside the portable ZIP:** infeasible for GitHub Releases and unnecessary when weights are user-selectable GGUF files.
- **Replacing pixel/RANSAC verification with a VLM:** measured Spike proved downscaled VLMs miss `4 px` micro-edits (glasses/mouth) that Oklab catches deterministically in `< 2 ms`.

## Reopen triggers

- A permissive, pure-Rust or ONNX Runtime native VLM runner becomes lighter and faster than external `llama-server` without breaking `#![deny(unsafe_code)]` or CI build times.
- Users request authenticated HTTPS remote endpoints (would require explicit opt-in UX and TLS client integration).
