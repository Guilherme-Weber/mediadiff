//! Stage GPUI Go / No-Go spike (`docs/gpui-migration-plan.md`).
//!
//! Validates:
//! 1. `gpui-kit 1.0.0` (with `gpui 0.3.0`) resolves, builds, and links cleanly alongside
//!    `ort 2.0.0-rc.15` under MSVC `/MD` and pinned Rust `1.100.1`.
//! 2. Loading the 61,668-alert corpus SQLite session directly into `ReviewWorkspace` inside a
//!    GPUI `Entity` and rendering a virtualized `uniform_list` without cloning rows.
//! 3. Rendering real decoded RGBA preview images via GPU `RenderImage`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui_kit::base::Selectable as _;
use gpui_kit::component::button::Button;
use gpui_kit::component::{ActiveTheme, Theme, ThemeMode};
use gpui_kit::{
    AppContext as _, Context, ImageSource, InteractiveElement as _, IntoElement, ObjectFit,
    ParentElement as _, Render, RenderImage, SharedString, Styled as _, StyledImage as _,
    TaskExt as _, Window, WindowBounds, WindowOptions, div, img, px, size, uniform_list,
};
use image::{Frame, RgbaImage as ImgRgba};

use mediadiff::comparer;
use mediadiff::decode;
use mediadiff::i18n::{self, Lang};
use mediadiff::workspace::{self, ReviewWorkspace, WorkspaceConfig};

struct SpikeView {
    ws: ReviewWorkspace,
    active_tab: usize,
    status: SharedString,
    left_img: Option<Arc<RenderImage>>,
    right_img: Option<Arc<RenderImage>>,
}

impl SpikeView {
    fn new(
        session_path: Option<PathBuf>,
        smoke_exit_ms: Option<u64>,
        cx: &mut Context<Self>,
    ) -> Self {
        let ws = ReviewWorkspace::new(&WorkspaceConfig {
            cache_path: std::env::temp_dir().join("mediadiff-gpui-spike-cache.sqlite"),
            model_path: None,
            session_path: session_path.clone(),
            lang: Lang::En,
        });

        if let Some(path) = session_path {
            let started = Instant::now();
            cx.spawn(async move |this, cx| {
                let res = cx
                    .background_executor()
                    .spawn(async move {
                        let loaded = workspace::load_session_snapshot(&path, |_, _, _| {})?;
                        // Also decode the first green pair off-thread to measure GPU texture upload.
                        let mut first_left = None;
                        let mut first_right = None;
                        let mut p_ms = None;
                        if let Some(g) = loaded.green_groups.first() {
                            let lp = g
                                .members
                                .first()
                                .and_then(|m| m.copies.first())
                                .and_then(|c| c.paths.first())
                                .cloned();
                            let rp = g
                                .members
                                .get(1)
                                .and_then(|m| m.copies.first())
                                .and_then(|c| c.paths.first())
                                .cloned();
                            if let (Some(lp), Some(rp)) = (lp, rp) {
                                let t_img = Instant::now();
                                if let Some(rgba) = comparer::load_preview_from_disk(&lp) {
                                    first_left = rgba_to_render_image(&rgba);
                                }
                                if let Some(rgba) = comparer::load_preview_from_disk(&rp) {
                                    first_right = rgba_to_render_image(&rgba);
                                }
                                p_ms = Some(t_img.elapsed().as_millis());
                            }
                        }
                        Ok::<_, String>((loaded, first_left, first_right, p_ms))
                    })
                    .await;

                let elapsed_ms = started.elapsed().as_millis();
                let _ = this.update(cx, |view, cx| {
                    match res {
                        Ok((loaded, left, right, p_ms)) => {
                            let g_count = loaded.green_groups.len();
                            let y_count = loaded.yellow_alerts.len();
                            if let Err(e) = view.ws.apply_loaded_session(loaded) {
                                view.status = format!("Session apply error: {e}").into();
                            } else {
                                view.left_img = left;
                                view.right_img = right;
                                view.status = format!(
                                    "Loaded {g_count} green groups + {y_count} yellow alerts in {elapsed_ms} ms (first pair preview: {} ms)",
                                    p_ms.map_or_else(|| "n/a".into(), |m| m.to_string())
                                )
                                .into();
                                eprintln!(
                                    "GPUI_SPIKE_LOADED: greens={g_count} yellows={y_count} load_ms={elapsed_ms} preview_ms={}",
                                    p_ms.unwrap_or(0)
                                );
                            }
                        }
                        Err(e) => {
                            view.status = format!("Session load error: {e}").into();
                            eprintln!("GPUI_SPIKE_ERROR: {e}");
                        }
                    }
                    cx.notify();
                });

                if let Some(ms) = smoke_exit_ms {
                    cx.background_executor()
                        .timer(Duration::from_millis(ms))
                        .await;
                    cx.update(|cx| cx.quit());
                }
            })
            .detach();
        } else if let Some(ms) = smoke_exit_ms {
            cx.spawn(async move |_, cx| {
                cx.background_executor()
                    .timer(Duration::from_millis(ms))
                    .await;
                cx.update(|cx| cx.quit());
            })
            .detach();
        }

        Self {
            ws,
            active_tab: 0,
            status: "GPUI Kit 1.0.0 spike ready.".into(),
            left_img: None,
            right_img: None,
        }
    }
}

fn rgba_to_render_image(img: &decode::RgbaImage) -> Option<Arc<RenderImage>> {
    // GPUI RenderImage expects BGRA pixels in image::RgbaImage buffer.
    let mut bgra = img.rgba.clone();
    for px_chunk in bgra.as_chunks_mut::<4>().0 {
        px_chunk.swap(0, 2);
    }
    let buf = ImgRgba::from_raw(img.width, img.height, bgra)?;
    Some(Arc::new(RenderImage::new(vec![Frame::new(buf)])))
}

impl Render for SpikeView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg = theme.background;
        let fg = theme.foreground;
        let muted = theme.muted;
        let border = theme.border;
        let accent = theme.primary;
        let tab = self.active_tab;
        let green_len = self.ws.green_groups.len();
        let yellow_len = self.ws.yellow_alerts.len();

        let list_len = if tab == 0 { green_len } else { yellow_len };

        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(bg)
            .text_color(fg)
            .p_3()
            .gap_3()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .p_2()
                    .rounded_md()
                    .bg(muted)
                    .border_1()
                    .border_color(border)
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap_2()
                            .child(
                                Button::new("tab-green")
                                    .label(format!("Duplicates ({green_len})"))
                                    .selected(tab == 0)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_tab = 0;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("tab-yellow")
                                    .label(format!("Alerts ({yellow_len})"))
                                    .selected(tab == 1)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_tab = 1;
                                        cx.notify();
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(accent)
                            .child(self.status.clone()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_1()
                    .min_h_0()
                    .gap_3()
                    .child(
                        div()
                            .w(px(360.0))
                            .h_full()
                            .rounded_md()
                            .border_1()
                            .border_color(border)
                            .p_2()
                            .child(
                                uniform_list(
                                    "spike-list",
                                    list_len,
                                    cx.processor(
                                        move |this, range: std::ops::Range<usize>, _window, cx| {
                                            let border_c = cx.theme().border;
                                            let mut items = Vec::with_capacity(range.len());
                                            for ix in range {
                                                let label = if this.active_tab == 0 {
                                                    let g = &this.ws.green_groups[ix];
                                                    let kind = match g.kind {
                                                        mediadiff::groups::GreenGroupKind::Exact => "exact",
                                                        mediadiff::groups::GreenGroupKind::SamePixels => "same-pixels",
                                                        mediadiff::groups::GreenGroupKind::Reencoded => "reencoded",
                                                    };
                                                    format!(
                                                        "#{} [{}] {} ({})",
                                                        g.id,
                                                        kind,
                                                        g.physical_copies(),
                                                        i18n::format_bytes(g.extra_bytes())
                                                    )
                                                } else {
                                                    let al = &this.ws.yellow_alerts[ix];
                                                    format!(
                                                        "#{} [{}] {}",
                                                        al.id,
                                                        al.class,
                                                        al.reasons.join(", ")
                                                    )
                                                };
                                                items.push(
                                                    div()
                                                        .id(("row", ix))
                                                        .h(px(32.0))
                                                        .px_2()
                                                        .flex()
                                                        .items_center()
                                                        .border_b_1()
                                                        .border_color(border_c)
                                                        .text_sm()
                                                        .child(label),
                                                );
                                            }
                                            items
                                        },
                                    ),
                                )
                                .size_full(),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_1()
                            .h_full()
                            .gap_2()
                            .p_2()
                            .rounded_md()
                            .border_1()
                            .border_color(border)
                            .child(
                                div()
                                    .flex_1()
                                    .h_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .bg(muted)
                                    .children(self.left_img.clone().map(|ri| {
                                        img(ImageSource::Render(ri))
                                            .size_full()
                                            .object_fit(ObjectFit::Contain)
                                    })),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .h_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .bg(muted)
                                    .children(self.right_img.clone().map(|ri| {
                                        img(ImageSource::Render(ri))
                                            .size_full()
                                            .object_fit(ObjectFit::Contain)
                                    })),
                            ),
                    ),
            )
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut session_path: Option<PathBuf> = None;
    let mut smoke_exit_ms: Option<u64> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--session" => {
                if let Some(p) = args.next() {
                    session_path = Some(PathBuf::from(p));
                }
            }
            "--smoke-exit-ms" => {
                if let Some(ms) = args.next() {
                    smoke_exit_ms = ms.parse().ok();
                }
            }
            _ => {}
        }
    }

    let app_start = Instant::now();
    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(move |cx| {
            gpui_kit::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);

            let bounds = gpui_kit::Bounds::centered(None, size(px(1280.0), px(800.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..WindowOptions::default()
            };
            let s_path = session_path.clone();
            gpui_kit::open_window(options, cx, move |_window, cx| {
                eprintln!(
                    "GPUI_SPIKE_WINDOW_OPEN_MS: {}",
                    app_start.elapsed().as_millis()
                );
                cx.new(|cx| SpikeView::new(s_path, smoke_exit_ms, cx))
            })
            .detach_and_log_err(cx);
        });
}
