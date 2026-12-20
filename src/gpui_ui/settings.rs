//! Settings page for the GPUI Kit front end (Language, SQLite cache clear, Updates, About).

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress as UiProgress;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Icon, IconName, Selectable as _, Sizable as _,
    StyledExt as _, h_flex, v_flex,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, InteractiveElement as _, IntoElement, ParentElement as _, Styled as _, div,
};

use crate::ai_setup::{LlamaBackend, VlmPreset};
use crate::i18n::{self, Lang};
use crate::workspace::GITHUB_REPO_URL;

use super::WorkspaceView;

/// Renders a Settings section card using semantic `cx.theme()` tokens.
fn settings_card(cx: &Context<WorkspaceView>) -> gpui_kit::Div {
    let theme = cx.theme();
    v_flex()
        .p_4()
        .gap_2()
        .rounded_md()
        .bg(theme.group_box)
        .border_1()
        .border_color(theme.border)
}

/// Renders the Settings tab (tab 4): language, SQLite scan cache, updates, About + GitHub, and
/// keyboard shortcuts.
pub fn render_settings_page(
    view: &WorkspaceView,
    cx: &mut Context<WorkspaceView>,
) -> impl IntoElement {
    let lang = view.ws.lang;
    let labels = i18n::labels(lang);
    let theme = cx.theme();
    let fg = theme.foreground;
    let muted_fg = theme.muted_foreground;
    let accent = theme.primary;
    let busy = view.busy_active();

    let cache_stats_line = if !view.cache_stats.exists {
        if lang == Lang::PtBr {
            "Cache ainda não criado.".to_owned()
        } else {
            "Cache file not created yet.".to_owned()
        }
    } else if lang == Lang::PtBr {
        format!(
            "{} • {} arquivo(s) • {} feature(s)/embedding(s)",
            i18n::format_bytes(view.cache_stats.size_bytes),
            view.cache_stats.file_rows,
            view.cache_stats.feature_rows
        )
    } else {
        format!(
            "{} • {} file row(s) • {} feature/embedding row(s)",
            i18n::format_bytes(view.cache_stats.size_bytes),
            view.cache_stats.file_rows,
            view.cache_stats.feature_rows
        )
    };

    let model_line = if lang == Lang::PtBr {
        format!("Modelo SSCD: {}", view.model_status)
    } else {
        format!("SSCD model: {}", view.model_status)
    };

    let session_line = view.ws.session_path.as_ref().map(|p| {
        if lang == Lang::PtBr {
            format!("Sessão ativa: {}", p.display())
        } else {
            format!("Active session: {}", p.display())
        }
    });

    let updates_body = if view.update_status.is_empty() {
        labels.settings_updates_note.to_owned()
    } else {
        view.update_status.clone()
    };

    let llama_running = view.managed_llama.lock().is_ok_and(|g| g.is_some());
    let (ai_status_line, ai_bundle_line, has_local_bundle) = match &view.ai_status {
        Some(st) => {
            let conn = if st.reachable {
                let m = st.active_model.as_deref().unwrap_or("local VLM");
                if lang == Lang::PtBr {
                    format!("Conectado ({}) — modelo: {m}", st.endpoint)
                } else {
                    format!("Connected ({}) — model: {m}", st.endpoint)
                }
            } else {
                format!("Offline ({}) — {}", st.endpoint, st.detail)
            };
            let bundle = match &st.local_bundle {
                Some(b) => {
                    let name = b
                        .model_path
                        .file_name()
                        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                    if lang == Lang::PtBr {
                        format!(
                            "Pacote local pronto: {name} (auto-inicia ao clicar em Revisar com IA)"
                        )
                    } else {
                        format!("Local bundle ready: {name} (auto-starts on AI review)")
                    }
                }
                None => {
                    if lang == Lang::PtBr {
                        "Nenhum llama-server.exe + GGUF encontrado em vlm\\ (use Ollama/LM Studio ou coloque o pacote portátil em vlm\\).".to_owned()
                    } else {
                        "No local llama-server.exe + GGUF found in vlm\\ (use Ollama/LM Studio or place portable bundle in vlm\\).".to_owned()
                    }
                }
            };
            (conn, bundle, st.local_bundle.is_some())
        }
        None => (
            if lang == Lang::PtBr {
                format!("Endpoint: {} (verificando...)", view.ai_config.endpoint)
            } else {
                format!("Endpoint: {} (checking...)", view.ai_config.endpoint)
            },
            String::new(),
            false,
        ),
    };
    let ep_now = view.ai_config.endpoint.as_str();

    v_flex()
        .id("settings-page-scroll")
        .flex_1()
        .min_h_0()
        .p_2()
        .gap_3()
        .overflow_y_scrollbar()
        .child(
            div()
                .text_lg()
                .font_semibold()
                .text_color(fg)
                .child(labels.tab_settings),
        )
        // Language card
        .child(
            settings_card(cx)
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(Icon::new(IconName::Globe).small().text_color(accent))
                        .child(
                            div()
                                .text_sm()
                                .font_semibold()
                                .text_color(fg)
                                .child(labels.settings_language_title),
                        ),
                )
                .child(
                    h_flex()
                        .gap_2()
                        .child(
                            Button::new("settings-lang-en")
                                .small()
                                .label("English (EN)")
                                .selected(lang == Lang::En)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.set_language_in_window(Lang::En, Some(window), cx);
                                })),
                        )
                        .child(
                            Button::new("settings-lang-pt")
                                .small()
                                .label("Português (PT-BR)")
                                .selected(lang == Lang::PtBr)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.set_language_in_window(Lang::PtBr, Some(window), cx);
                                })),
                        ),
                ),
        )
        // SQLite scan cache card
        .child(
            settings_card(cx).child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        v_flex()
                            .flex_1()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        Icon::new(IconName::HardDrive).small().text_color(accent),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_semibold()
                                            .text_color(fg)
                                            .child(labels.settings_cache_title),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child(view.cache_stats.path.display().to_string()),
                            )
                            .child(div().text_xs().text_color(muted_fg).child(cache_stats_line)),
                    )
                    .child(
                        Button::new("settings-clear-cache")
                            .small()
                            .label(labels.btn_clear_cache)
                            .disabled(busy)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.clear_cache(cx);
                            })),
                    ),
            ),
        )
        // Local AI / VLM card (ADR 0003)
        .child(
            settings_card(cx)
                .child(
                    h_flex()
                        .justify_between()
                        .items_center()
                        .gap_3()
                        .child(
                            v_flex()
                                .flex_1()
                                .gap_1()
                                .child(
                                    h_flex()
                                        .gap_2()
                                        .items_center()
                                        .child(Icon::new(IconName::Bot).small().text_color(accent))
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_semibold()
                                                .text_color(fg)
                                                .child(labels.settings_ai_title),
                                        ),
                                )
                                .child(div().text_xs().text_color(fg).child(ai_status_line))
                                .children((!ai_bundle_line.is_empty()).then(|| {
                                    div().text_xs().text_color(muted_fg).child(ai_bundle_line)
                                })),
                        )
                        .child(
                            h_flex()
                                .gap_2()
                                .child(
                                    Button::new("settings-ai-test")
                                        .small()
                                        .label(labels.btn_ai_test)
                                        .disabled(busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.test_ai_connection(cx);
                                        })),
                                )
                                .children((has_local_bundle || llama_running).then(|| {
                                    let btn = Button::new("settings-ai-toggle")
                                        .small()
                                        .label(if llama_running {
                                            labels.btn_ai_stop
                                        } else {
                                            labels.btn_ai_start
                                        })
                                        .disabled(busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_local_vlm(cx);
                                        }));
                                    if llama_running {
                                        btn.danger()
                                    } else {
                                        btn.primary()
                                    }
                                })),
                        ),
                )
                .child(
                    h_flex()
                        .flex_wrap()
                        .gap_1p5()
                        .child(
                            Button::new("settings-ai-preset-llama")
                                .xsmall()
                                .label("llama-server (:18088)")
                                .selected(ep_now == "http://127.0.0.1:18088")
                                .disabled(busy)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_ai_endpoint_preset("http://127.0.0.1:18088", cx);
                                })),
                        )
                        .child(
                            Button::new("settings-ai-preset-ollama")
                                .xsmall()
                                .label("Ollama (:11434)")
                                .selected(ep_now == "http://127.0.0.1:11434")
                                .disabled(busy)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_ai_endpoint_preset("http://127.0.0.1:11434", cx);
                                })),
                        )
                        .child(
                            Button::new("settings-ai-preset-lmstudio")
                                .xsmall()
                                .label("LM Studio (:1234)")
                                .selected(ep_now == "http://127.0.0.1:1234")
                                .disabled(busy)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_ai_endpoint_preset("http://127.0.0.1:1234", cx);
                                })),
                        ),
                )
                .child(
                    v_flex()
                        .mt_2()
                        .p_3()
                        .gap_2()
                        .rounded_sm()
                        .bg(theme.muted)
                        .border_1()
                        .border_color(theme.border)
                        .child(
                            h_flex()
                                .justify_between()
                                .items_center()
                                .gap_2()
                                .child(
                                    v_flex()
                                        .flex_1()
                                        .gap_0p5()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_semibold()
                                                .text_color(fg)
                                                .child(labels.settings_ai_quick_setup_title),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(muted_fg)
                                                .child(labels.settings_ai_quick_setup_note),
                                        ),
                                )
                                .child(
                                    h_flex()
                                        .gap_2()
                                        .when(view.ai_setup_busy, |row| {
                                            row.child(
                                                Button::new("settings-ai-setup-cancel")
                                                    .small()
                                                    .danger()
                                                    .label(labels.btn_cancel)
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.cancel_ai_quick_setup(cx);
                                                    })),
                                            )
                                        })
                                        .when(!view.ai_setup_busy, |row| {
                                            let install_btn =
                                                Button::new("settings-ai-quick-setup")
                                                    .small()
                                                    .label(labels.btn_ai_quick_setup)
                                                    .disabled(busy)
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.start_ai_quick_setup(cx);
                                                    }));
                                            row.child(if has_local_bundle {
                                                install_btn
                                            } else {
                                                install_btn.primary()
                                            })
                                        })
                                        .child(
                                            Button::new("settings-ai-open-folder")
                                                .small()
                                                .icon(IconName::FolderOpen)
                                                .label(labels.btn_ai_open_folder)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.open_vlm_folder(cx);
                                                })),
                                        ),
                                ),
                        )
                        .child(
                            h_flex()
                                .flex_wrap()
                                .gap_1p5()
                                .child(
                                    Button::new("settings-ai-model-q6")
                                        .xsmall()
                                        .label(VlmPreset::MiniCpmQ6K.label(lang))
                                        .selected(view.ai_setup_preset == VlmPreset::MiniCpmQ6K)
                                        .disabled(busy || view.ai_setup_busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.set_ai_setup_preset(VlmPreset::MiniCpmQ6K, cx);
                                        })),
                                )
                                .child(
                                    Button::new("settings-ai-model-q4")
                                        .xsmall()
                                        .label(VlmPreset::MiniCpmQ4KM.label(lang))
                                        .selected(view.ai_setup_preset == VlmPreset::MiniCpmQ4KM)
                                        .disabled(busy || view.ai_setup_busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.set_ai_setup_preset(VlmPreset::MiniCpmQ4KM, cx);
                                        })),
                                ),
                        )
                        .child(
                            h_flex()
                                .flex_wrap()
                                .gap_1p5()
                                .child(
                                    Button::new("settings-ai-backend-cuda")
                                        .xsmall()
                                        .label(LlamaBackend::Cuda.label())
                                        .selected(view.ai_setup_backend == LlamaBackend::Cuda)
                                        .disabled(busy || view.ai_setup_busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.set_ai_setup_backend(LlamaBackend::Cuda, cx);
                                        })),
                                )
                                .child(
                                    Button::new("settings-ai-backend-vulkan")
                                        .xsmall()
                                        .label(LlamaBackend::Vulkan.label())
                                        .selected(view.ai_setup_backend == LlamaBackend::Vulkan)
                                        .disabled(busy || view.ai_setup_busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.set_ai_setup_backend(LlamaBackend::Vulkan, cx);
                                        })),
                                ),
                        )
                        .children(view.ai_setup_busy.then(|| {
                            UiProgress::new("settings-ai-setup-progress")
                                .xsmall()
                                .loading(view.ai_setup_indeterminate)
                                .value((view.ai_setup_progress * 100.0).clamp(0.0, 100.0))
                        }))
                        .children((!view.ai_setup_status.is_empty()).then(|| {
                            div()
                                .text_xs()
                                .text_color(fg)
                                .child(view.ai_setup_status.clone())
                        })),
                ),
        )
        // Updates card
        .child(
            settings_card(cx).child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        v_flex()
                            .flex_1()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        Icon::new(IconName::RefreshCw).small().text_color(accent),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_semibold()
                                            .text_color(fg)
                                            .child(labels.settings_updates_title),
                                    ),
                            )
                            .child(div().text_xs().text_color(muted_fg).child(updates_body)),
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .when_some(view.available_update.as_ref(), |row, rel| {
                                row.child(
                                    Button::new("settings-install-update")
                                        .small()
                                        .primary()
                                        .label(format!(
                                            "{} v{}",
                                            labels.btn_install_update, rel.version
                                        ))
                                        .disabled(busy || view.update_busy)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.install_available_update(cx);
                                        })),
                                )
                            })
                            .child(
                                Button::new("settings-check-updates")
                                    .small()
                                    .label(labels.btn_check_updates)
                                    .disabled(busy || view.update_busy)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.check_updates(cx);
                                    })),
                            )
                            .child(
                                Button::new("settings-open-releases")
                                    .small()
                                    .icon(IconName::ExternalLink)
                                    .label(labels.btn_open_releases)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.open_releases(cx);
                                    })),
                            ),
                    ),
            ),
        )
        // About & GitHub card
        .child(
            settings_card(cx).child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .gap_3()
                    .child(
                        v_flex()
                            .flex_1()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(Icon::new(IconName::Info).small().text_color(accent))
                                    .child(div().text_sm().font_semibold().text_color(fg).child(
                                        format!(
                                            "{}  (v{})",
                                            labels.settings_about_title,
                                            env!("CARGO_PKG_VERSION")
                                        ),
                                    )),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child(labels.settings_about_desc),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(accent)
                                    .child(format!("GitHub: {GITHUB_REPO_URL}")),
                            )
                            .child(div().text_xs().text_color(muted_fg).child(model_line))
                            .children(
                                session_line.map(|s| div().text_xs().text_color(muted_fg).child(s)),
                            ),
                    )
                    .child(
                        Button::new("settings-open-github")
                            .small()
                            .primary()
                            .icon(IconName::Github)
                            .label(labels.btn_open_github)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_github(cx);
                            })),
                    ),
            ),
        )
        // Shortcuts card
        .child(
            settings_card(cx)
                .child(
                    div()
                        .text_sm()
                        .font_semibold()
                        .text_color(fg)
                        .child(labels.settings_shortcuts_title),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(muted_fg)
                        .child(labels.shortcuts_hint),
                ),
        )
}
