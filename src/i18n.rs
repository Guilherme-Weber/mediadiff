//! UI-agnostic internationalization catalog (American English default + Brazilian Portuguese).
//!
//! Kept framework-free so the desktop UI and domain workspace share the exact same strings and
//! formatting helpers.

/// Supported UI languages (English is the default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Lang {
    #[default]
    En,
    PtBr,
}

impl Lang {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::PtBr => "pt-BR",
            Self::En => "en",
        }
    }

    #[must_use]
    pub const fn toggle(self) -> Self {
        match self {
            Self::PtBr => Self::En,
            Self::En => Self::PtBr,
        }
    }

    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pt" | "pt-br" | "pt_br" => Some(Self::PtBr),
            "en" | "en-us" | "en_us" => Some(Self::En),
            _ => None,
        }
    }
}

/// Complete UI string table for one [`Lang`].
#[derive(Debug, Clone, Copy)]
pub struct Labels {
    pub app_title: &'static str,
    pub tab_green: &'static str,
    pub tab_folders: &'static str,
    pub tab_history: &'static str,
    pub tab_settings: &'static str,
    pub btn_scan_folder: &'static str,
    pub btn_open_session: &'static str,
    pub btn_cancel: &'static str,
    pub btn_auto_best: &'static str,
    pub btn_clear_selection: &'static str,
    pub btn_recycle_bin: &'static str,
    pub btn_move_folder: &'static str,
    pub btn_undo_batch: &'static str,
    pub btn_clear_cache: &'static str,
    pub btn_check_updates: &'static str,
    pub btn_install_update: &'static str,
    pub btn_open_github: &'static str,
    pub btn_open_releases: &'static str,
    pub btn_keep: &'static str,
    pub btn_discard: &'static str,
    pub btn_reviewed: &'static str,
    pub btn_check_crop: &'static str,
    pub btn_ai_review: &'static str,
    pub btn_ai_test: &'static str,
    pub btn_ai_start: &'static str,
    pub btn_ai_stop: &'static str,
    pub btn_ai_quick_setup: &'static str,
    pub btn_ai_open_folder: &'static str,
    pub btn_apply_folder_rule: &'static str,
    pub btn_confirm_downgrade: &'static str,
    pub btn_lang_switch: &'static str,
    pub mode_side_by_side: &'static str,
    pub mode_blink: &'static str,
    pub mode_diff_map: &'static str,
    pub zoom_in: &'static str,
    pub zoom_out: &'static str,
    pub zoom_reset: &'static str,
    pub status_ready: &'static str,
    pub status_scanning: &'static str,
    pub status_no_groups: &'static str,
    pub status_no_alerts: &'static str,
    pub status_no_folder_pairs: &'static str,
    pub status_no_batches: &'static str,
    pub badge_reference: &'static str,
    pub badge_exact: &'static str,
    pub badge_same_pixels: &'static str,
    pub badge_reencoded: &'static str,
    pub badge_near_identical: &'static str,
    pub badge_variant: &'static str,
    pub badge_edited: &'static str,
    pub badge_similar: &'static str,
    pub badge_unrelated: &'static str,
    pub pill_discard: &'static str,
    pub pill_disposed: &'static str,
    pub safety_note: &'static str,
    pub yellow_isolation_note: &'static str,
    pub ignored_note: &'static str,
    pub old_green_rules_note: &'static str,
    pub downgrade_warning_title: &'static str,
    pub keep_a_discard_b: &'static str,
    pub keep_b_discard_a: &'static str,
    pub shortcuts_hint: &'static str,
    pub settings_language_title: &'static str,
    pub settings_cache_title: &'static str,
    pub settings_ai_title: &'static str,
    pub settings_ai_quick_setup_title: &'static str,
    pub settings_ai_quick_setup_note: &'static str,
    pub settings_updates_title: &'static str,
    pub settings_updates_note: &'static str,
    pub settings_about_title: &'static str,
    pub settings_about_desc: &'static str,
    pub settings_shortcuts_title: &'static str,
    pub top_empty_hint: &'static str,
    pub toggle_sidebar: &'static str,
    pub action_move_prefix: &'static str,
}

const PT_BR: Labels = Labels {
    app_title: "mediadiff: Revisão de imagens duplicadas",
    tab_green: "Iguais",
    tab_folders: "Pasta A × Pasta B",
    tab_history: "Histórico / Desfazer",
    tab_settings: "Opções",
    btn_scan_folder: "Varrer pasta...",
    btn_open_session: "Abrir sessão...",
    btn_cancel: "Cancelar",
    btn_auto_best: "Auto: manter melhor",
    btn_clear_selection: "Limpar seleção",
    btn_recycle_bin: "Enviar à Lixeira",
    btn_move_folder: "Mover para pasta...",
    btn_undo_batch: "Desfazer lote",
    btn_clear_cache: "Limpar cache",
    btn_check_updates: "Verificar atualizações",
    btn_install_update: "Baixar e instalar",
    btn_open_github: "Abrir no GitHub",
    btn_open_releases: "Abrir Releases",
    btn_keep: "Manter",
    btn_discard: "Descartar",
    btn_reviewed: "Revisado",
    btn_check_crop: "Verificar recorte",
    btn_ai_review: "Revisar com IA",
    btn_ai_test: "Testar conexão",
    btn_ai_start: "Iniciar VLM local",
    btn_ai_stop: "Parar VLM local",
    btn_ai_quick_setup: "Baixar e instalar VLM",
    btn_ai_open_folder: "Abrir pasta vlm/",
    btn_apply_folder_rule: "Aplicar seleção",
    btn_confirm_downgrade: "Confirmar rebaixamento",
    btn_lang_switch: "PT-BR",
    mode_side_by_side: "Lado a lado",
    mode_blink: "Piscar (A/B)",
    mode_diff_map: "Mapa de diferenças",
    zoom_in: "Zoom +",
    zoom_out: "Zoom −",
    zoom_reset: "100%",
    status_ready: "Pronto. Selecione uma pasta para varrer ou abra uma sessão salva.",
    status_scanning: "Varrendo biblioteca...",
    status_no_groups: "Nenhuma imagem igual encontrada.",
    status_no_alerts: "Nada nesta fila.",
    status_no_folder_pairs: "Nenhum par de pastas com imagens iguais.",
    status_no_batches: "Nenhum lote aplicado nesta sessão.",
    badge_reference: "Referência",
    badge_exact: "Exata",
    badge_same_pixels: "Mesmos pixels",
    badge_reencoded: "Re-codificada",
    badge_near_identical: "Quase igual",
    badge_variant: "Variante",
    badge_edited: "Recorte / Rotação",
    badge_similar: "Semelhante",
    badge_unrelated: "Ignorado pela IA",
    pill_discard: "DESCARTAR",
    pill_disposed: "MOVIDO",
    safety_note: "Nada é apagado em definitivo. Ao menos 1 cópia física sempre sobrevive.",
    yellow_isolation_note: "Não são duplicatas confirmadas. Confira antes de descartar.",
    ignored_note: "A IA não viu relação entre estas imagens. Nada foi apagado.",
    old_green_rules_note: "Esta sessão pode ser anterior à versão 1.4.2, que corrigiu grupos “Re-codificada” com imagens diferentes. A seleção em massa ignora esses grupos. Faça uma nova varredura para corrigi-los.",
    downgrade_warning_title: "Atenção: a cópia mantida tem qualidade inferior à descartada.",
    keep_a_discard_b: "Manter Pasta A, descartar B",
    keep_b_discard_a: "Manter Pasta B, descartar A",
    shortcuts_hint: "Atalhos: ↑/↓ grupo  •  B piscar  •  D diff  •  +/− zoom  •  R revisado",
    settings_language_title: "Idioma da interface",
    settings_cache_title: "Cache de varredura (SQLite)",
    settings_ai_title: "Revisão local por IA / VLM",
    settings_ai_quick_setup_title: "Configuração rápida (1 clique)",
    settings_ai_quick_setup_note: "Baixa automaticamente o llama-server oficial (GitHub) e o modelo abaixo (Hugging Face) em %LOCALAPPDATA%\\mediadiff\\vlm com verificação SHA-256 e retomada de download.",
    settings_updates_title: "Atualizações",
    settings_updates_note: "Consulta as Releases oficiais do GitHub, valida o SHA-256 do arquivo e atualiza preservando models/, vlm/, sessões e cache.",
    settings_about_title: "Sobre o mediadiff",
    settings_about_desc: "Localizador de imagens duplicadas para Windows com busca na GPU, verificação Oklab em camadas e ações reversíveis. Licença MIT.",
    settings_shortcuts_title: "Atalhos de teclado",
    top_empty_hint: "Escolha uma pasta para varrer ou abra uma sessão salva.",
    toggle_sidebar: "Alternar barra lateral",
    action_move_prefix: "Mover ->",
};

const EN: Labels = Labels {
    app_title: "mediadiff: Duplicate Image Review",
    tab_green: "Identical",
    tab_folders: "Folder A × Folder B",
    tab_history: "History / Undo",
    tab_settings: "Settings",
    btn_scan_folder: "Scan folder...",
    btn_open_session: "Open session...",
    btn_cancel: "Cancel",
    btn_auto_best: "Auto: keep best",
    btn_clear_selection: "Clear selection",
    btn_recycle_bin: "Send to Recycle Bin",
    btn_move_folder: "Move to folder...",
    btn_undo_batch: "Undo batch",
    btn_clear_cache: "Clear cache",
    btn_check_updates: "Check for updates",
    btn_install_update: "Download & install",
    btn_open_github: "Open on GitHub",
    btn_open_releases: "Open Releases",
    btn_keep: "Keep",
    btn_discard: "Discard",
    btn_reviewed: "Reviewed",
    btn_check_crop: "Check crop",
    btn_ai_review: "AI review",
    btn_ai_test: "Test connection",
    btn_ai_start: "Start local VLM",
    btn_ai_stop: "Stop local VLM",
    btn_ai_quick_setup: "Download & install VLM",
    btn_ai_open_folder: "Open vlm/ folder",
    btn_apply_folder_rule: "Apply selection",
    btn_confirm_downgrade: "Confirm downgrade",
    btn_lang_switch: "EN",
    mode_side_by_side: "Side by side",
    mode_blink: "Blink (A/B)",
    mode_diff_map: "Diff map",
    zoom_in: "Zoom +",
    zoom_out: "Zoom −",
    zoom_reset: "100%",
    status_ready: "Ready. Pick a folder to scan or open a saved review session.",
    status_scanning: "Scanning library...",
    status_no_groups: "No identical images found.",
    status_no_alerts: "Nothing in this queue.",
    status_no_folder_pairs: "No folder pairs share identical images.",
    status_no_batches: "No batches applied in this session.",
    badge_reference: "Reference",
    badge_exact: "Exact",
    badge_same_pixels: "Same pixels",
    badge_reencoded: "Re-encoded",
    badge_near_identical: "Near-identical",
    badge_variant: "Variant",
    badge_edited: "Crop / Rotate",
    badge_similar: "Similar",
    badge_unrelated: "Ignored by AI",
    pill_discard: "DISCARD",
    pill_disposed: "MOVED",
    safety_note: "Never permanently deletes. At least 1 physical copy always survives.",
    yellow_isolation_note: "Not confirmed duplicates. Check before you discard.",
    ignored_note: "The AI found no relation between these images. Nothing was deleted.",
    old_green_rules_note: "This session may be older than version 1.4.2, which fixed “Re-encoded” groups with different images. Bulk selection skips these groups. Scan again to fix them.",
    downgrade_warning_title: "Warning: kept copy has lower quality than discarded copy.",
    keep_a_discard_b: "Keep Folder A, discard B",
    keep_b_discard_a: "Keep Folder B, discard A",
    shortcuts_hint: "Shortcuts: ↑/↓ group  •  B blink  •  D diff  •  +/− zoom  •  R reviewed",
    settings_language_title: "Interface language",
    settings_cache_title: "Scan cache (SQLite)",
    settings_ai_title: "Local AI / VLM review",
    settings_ai_quick_setup_title: "Quick Setup (1-click local VLM)",
    settings_ai_quick_setup_note: "Downloads official llama-server (GitHub) and the model below (Hugging Face) into %LOCALAPPDATA%\\mediadiff\\vlm with SHA-256 verification and resumable downloads.",
    settings_updates_title: "Updates",
    settings_updates_note: "Checks official GitHub Releases, verifies the archive SHA-256 digest, and updates in place while preserving models/, vlm/, sessions, and cache.",
    settings_about_title: "About mediadiff",
    settings_about_desc: "Precision-first duplicate image finder for Windows with GPU search, layered Oklab verification, and reversible actions. MIT License.",
    settings_shortcuts_title: "Keyboard shortcuts",
    top_empty_hint: "Pick a folder to scan or open a saved session.",
    toggle_sidebar: "Toggle sidebar",
    action_move_prefix: "Move ->",
};

/// Returns the static label table for `lang`.
#[must_use]
pub const fn labels(lang: Lang) -> &'static Labels {
    match lang {
        Lang::PtBr => &PT_BR,
        Lang::En => &EN,
    }
}

/// Formats a byte count cleanly in KiB / MiB / GiB.
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Translates a quality downgrade code from `session::QualityDowngrade` into localized text.
#[must_use]
pub const fn downgrade_reason(lang: Lang, code: &str) -> &'static str {
    match (lang, code.as_bytes()) {
        (Lang::PtBr, b"lower_resolution") => "menor resolução",
        (Lang::PtBr, b"lossy_vs_lossless") => "com perda × sem perda",
        (Lang::PtBr, b"lost_alpha") => "sem canal alfa",
        (Lang::PtBr, b"lost_high_bit_depth") => "8 bits × >8 bits",
        (Lang::PtBr, b"lost_hdr") => "SDR × HDR",
        (Lang::PtBr, b"lost_frames") => "menos quadros",
        (Lang::PtBr, b"smaller_file") => "arquivo menor",
        (Lang::PtBr, _) => "qualidade inferior",
        (Lang::En, b"lower_resolution") => "lower resolution",
        (Lang::En, b"lossy_vs_lossless") => "lossy vs lossless",
        (Lang::En, b"lost_alpha") => "missing alpha",
        (Lang::En, b"lost_high_bit_depth") => "8-bit vs >8-bit",
        (Lang::En, b"lost_hdr") => "SDR vs HDR",
        (Lang::En, b"lost_frames") => "fewer frames",
        (Lang::En, b"smaller_file") => "smaller file",
        (Lang::En, _) => "lower quality",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_language_is_en_and_button_shows_active_language() {
        assert_eq!(Lang::default(), Lang::En);
        assert_eq!(labels(Lang::En).btn_lang_switch, "EN");
        assert_eq!(labels(Lang::PtBr).btn_lang_switch, "PT-BR");
        assert_eq!(Lang::PtBr.toggle(), Lang::En);
        assert_eq!(Lang::En.toggle(), Lang::PtBr);
        assert_eq!(Lang::parse("pt-BR"), Some(Lang::PtBr));
        assert_eq!(Lang::parse("en"), Some(Lang::En));
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(3 * 1024 * 1024), "3.0 MiB");
        assert_eq!(
            downgrade_reason(Lang::PtBr, "lower_resolution"),
            "menor resolução"
        );
    }
}
