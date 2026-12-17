# Contributing

Thanks for your interest in `mediadiff`. This file covers the workflow and rules a change must follow. The system layout is in [docs/architecture.md](docs/architecture.md), and domain terms are defined in [GLOSSARY.md](GLOSSARY.md).

Security issues go through private reporting, never a public issue. See [SECURITY.md](SECURITY.md).

## Setup

Windows 10 or 11 x64 only. The Rust toolchain is pinned in [rust-toolchain.toml](rust-toolchain.toml). Packaging and fuzzing scripts in `scripts/` require PowerShell 7 (`pwsh`).

```powershell
git clone https://github.com/Guilherme-Weber/mediadiff
cd mediadiff
rustup toolchain install               # pinned Rust 1.100.1 with clippy, rustfmt, llvm-tools
git config core.hooksPath .githooks    # once per clone: control-character check before each commit
cargo test --locked
```

Always test on file copies (never on a user's original library).

## Before every commit

```powershell
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo clippy -p mediadiff-spikes --all-targets --locked -- -D warnings
cargo test --locked
cargo audit
cargo audit -f fuzz/Cargo.lock
cargo check --manifest-path fuzz/Cargo.toml --locked
```

CI runs the same checks plus coverage (`cargo llvm-cov`) and the control-character check.

## Rules for a change

- **Architecture rules are compiler checks.** `unsafe` code is denied crate-wide (`#![deny(unsafe_code)]`) and isolated to `src/win.rs`, `src/wic.rs`, and `src/recycle.rs`, with a `// SAFETY:` proof above every block. Destructive filesystem calls (`remove_file`, `remove_dir`, `remove_dir_all`, `rename`), truncating writes (`File::create`, `fs::write`), `Path::exists`, and `process::exit` are banned in [clippy.toml](clippy.toml). Any authorized site carries `#[expect(..., reason = "...")]`, never `allow`.
- **Keep domain logic UI-agnostic.** Review state, survivor guards, Folder A x Folder B rules, and background preview scheduling live in `src/workspace.rs` (and `src/engine.rs`, `src/actions.rs`, `src/session.rs`, `src/comparer.rs`, `src/header.rs`, `src/i18n.rs`). `src/gpui_ui/` stays a thin GPUI Kit adapter over `ReviewWorkspace`.
- **Interface text in both English and pt-BR.** Update both `PT_BR` and `EN` tables in `src/i18n.rs` (and localized status formatting in `src/gpui_ui/` and `src/workspace.rs`).
- **Tests with every change.** Add a unit test for every fix or feature, a `proptest` property when pure logic has an invariant (grouping, parsing, survivor checks), and fuzz coverage in `fuzz/fuzz_targets/` for untrusted byte parsers.
- **Documentation in the same commit.** A behavior change updates `README.md`, `README.pt-BR.md`, and the matching file under `docs/`.
- **Shared vocabulary.** Name concepts as [GLOSSARY.md](GLOSSARY.md) does; add new domain terms there.
- **Changelog in both languages.** Record user-facing changes under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) and `[Não lançado]` in [CHANGELOG.pt-BR.md](CHANGELOG.pt-BR.md).
- **Dependencies.** Only accept versions published at least 7 days ago (enforced by `.cargo/config.toml`). Update one crate at a time (`cargo update -p <crate>`) and check `Cargo.lock`. `cargo audit` denies warnings (yanked, unmaintained, or unsound crates fail).
- **Decisions on record.** An accepted ADR under [docs/adr/](docs/adr/README.md) is never edited in place. When its reopen trigger fires, add a new ADR that supersedes it.
- **English in the repository.** Code, comments, commit messages, ADRs, and developer docs use American English. User-facing docs also provide Brazilian Portuguese mirrors.

## Commits and pull requests

- Use Conventional Commits (`type(scope): summary` with `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`, or `chore`), imperative mood, no trailing period. Explain why and list verification commands in the body.
- Keep one logical change per commit on a branch and open a pull request against `main`. On GitHub, `main` accepts changes only through pull requests with a green `check` job (merge commit, no force push or deletion), and release tags (`v*`) are immutable.
