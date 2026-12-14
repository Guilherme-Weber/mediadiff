//! Spike b: decoding throughput per format and decoder, and limits against decompression bombs.
//!
//! Input: a folder of **copies** (D:\mediadiff-test\decode). Every file is loaded into memory
//! first, so the numbers are CPU only (the HDD is spike a).
//!
//! JPEG paths compared (target: an analysis thumbnail whose shorter side is >= 256 px):
//! - zune-jpeg full decode (+ resize);
//! - libjpeg-turbo (through mozjpeg-sys) full decode (+ resize);
//! - libjpeg-turbo with DCT scaling (1/2, 1/4, 1/8: the smallest that keeps >= 256 px) + resize.
//!
//! Other formats: the `image` crate (PNG, GIF first frame, WebP, BMP, TIFF) and WIC (HEIF/HEIC,
//! AVIF, and JPEG for reference), all followed by the same resize.
//!
//! Bombs: crafted headers that claim huge sizes and a real high-ratio PNG; each decoder path
//! must refuse them through the header check before allocating. Peak Rust heap is measured with
//! a counting allocator (C allocations inside libjpeg-turbo and WIC are not counted: those paths
//! rely on checking the header first).
//!
//! Usage: cargo run --release --features spikes-native --example decode -- <sample-dir> <out.md>
//!        [--threads N]

#![expect(
    unsafe_code,
    reason = "counting allocator and WIC through COM (spike only)"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use fast_image_resize as fr;
use mediadiff::format::{self, Kind};
use rayon::prelude::*;

// ---- counting allocator --------------------------------------------------------------------

struct Counting;
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to the system allocator unchanged; only adds bookkeeping.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same contract as the caller's.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: same contract as the caller's.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed) + new_size
                    - layout.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

// ---- limits --------------------------------------------------------------------------------

/// Largest picture decoded at all (pixels). Above it the file is "skipped, with reason".
const MAX_PIXELS: u64 = 256 * 1024 * 1024 / 4; // 64 MP of RGBA in 256 MiB
/// Shorter side of the analysis thumbnail.
const THUMB: u32 = 256;

#[derive(Debug)]
struct Rgb {
    w: u32,
    h: u32,
    px: Vec<u8>,
}

fn check_dims(w: u64, h: u64) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err("zero size".into());
    }
    if w * h > MAX_PIXELS {
        return Err(format!("{w}x{h} over the {MAX_PIXELS} pixel limit"));
    }
    Ok(())
}

fn thumb_size(w: u32, h: u32) -> (u32, u32) {
    let short = w.min(h);
    if short <= THUMB {
        return (w, h);
    }
    let s = f64::from(THUMB) / f64::from(short);
    (
        ((f64::from(w) * s).round() as u32).max(1),
        ((f64::from(h) * s).round() as u32).max(1),
    )
}

fn resize(img: Rgb) -> Result<Rgb, String> {
    let (tw, th) = thumb_size(img.w, img.h);
    if (tw, th) == (img.w, img.h) {
        return Ok(img);
    }
    let src = fr::images::Image::from_vec_u8(img.w, img.h, img.px, fr::PixelType::U8x3)
        .map_err(|e| e.to_string())?;
    let mut dst = fr::images::Image::new(tw, th, fr::PixelType::U8x3);
    let mut r = fr::Resizer::new();
    r.resize(
        &src,
        &mut dst,
        &fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Bilinear)),
    )
    .map_err(|e| e.to_string())?;
    Ok(Rgb {
        w: tw,
        h: th,
        px: dst.into_vec(),
    })
}

// ---- JPEG paths ----------------------------------------------------------------------------

fn zune_full(data: &[u8]) -> Result<Rgb, String> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let opts = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(1 << 16)
        .set_max_height(1 << 16);
    let mut d = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data), opts);
    d.decode_headers().map_err(|e| e.to_string())?;
    let info = d.info().ok_or("no info")?;
    check_dims(u64::from(info.width), u64::from(info.height))?;
    let px = d.decode().map_err(|e| e.to_string())?;
    Ok(Rgb {
        w: u32::from(info.width),
        h: u32::from(info.height),
        px,
    })
}

/// libjpeg-turbo through mozjpeg-sys (same decoder; `turbojpeg-sys` does not build with CMake 4.4
/// and NASM, see the spike document). libjpeg errors unwind, so the call is wrapped.
fn turbo(data: &[u8], scaled: bool) -> Result<Rgb, String> {
    std::panic::catch_unwind(|| -> Result<Rgb, String> {
        let mut d = mozjpeg::Decompress::new_mem(data).map_err(|e| e.to_string())?;
        let (w, h) = d.size();
        check_dims(w as u64, h as u64)?;
        let mut num = 8u8;
        if scaled {
            for n in [1u8, 2, 4] {
                if w.min(h) * usize::from(n) / 8 >= THUMB as usize {
                    num = n;
                    break;
                }
            }
        }
        d.scale(num);
        let mut started = d.rgb().map_err(|e| e.to_string())?;
        let (ow, oh) = (started.width() as u32, started.height() as u32);
        let px = started.read_scanlines::<u8>().map_err(|e| e.to_string())?;
        started.finish().map_err(|e| e.to_string())?;
        Ok(Rgb { w: ow, h: oh, px })
    })
    .unwrap_or_else(|_| Err("libjpeg error".into()))
}

// ---- image crate ---------------------------------------------------------------------------

fn limits_() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_PIXELS * 4);
    limits.max_image_width = Some(1 << 16);
    limits.max_image_height = Some(1 << 16);
    limits
}

fn image_crate(data: &[u8]) -> Result<Rgb, String> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.limits(limits_());
    let mut dec = reader.into_decoder().map_err(|e| e.to_string())?;
    let (w, h) = image::ImageDecoder::dimensions(&dec);
    check_dims(u64::from(w), u64::from(h))?;
    image::ImageDecoder::set_limits(&mut dec, limits_()).map_err(|e| e.to_string())?;
    let img = image::DynamicImage::from_decoder(dec)
        .map_err(|e| e.to_string())?
        .into_rgb8();
    Ok(Rgb {
        w: img.width(),
        h: img.height(),
        px: img.into_raw(),
    })
}

// ---- WIC -----------------------------------------------------------------------------------

mod wic {
    use super::{Rgb, check_dims, thumb_size};
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_WICPixelFormat24bppRGB, IWICImagingFactory,
        WICBitmapDitherTypeNone, WICBitmapInterpolationModeFant, WICBitmapPaletteTypeCustom,
        WICDecodeMetadataCacheOnDemand,
    };
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
    };

    thread_local! {
        static FACTORY: IWICImagingFactory = {
            // SAFETY: COM is initialized once per thread before any COM call on it.
            unsafe {
                let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                    .expect("WIC factory")
            }
        };
    }

    /// Decodes with the WIC codec of the format and scales to the thumbnail inside WIC.
    pub fn decode_thumb(data: &[u8]) -> Result<Rgb, String> {
        FACTORY.with(|f| {
            // SAFETY: every pointer passed is to a live local; the stream reads `data`, which
            // outlives all objects created here (they are dropped before returning).
            unsafe {
                let stream = f.CreateStream().map_err(|e| e.to_string())?;
                stream
                    .InitializeFromMemory(data)
                    .map_err(|e| e.to_string())?;
                let dec = f
                    .CreateDecoderFromStream(
                        &stream,
                        std::ptr::null(),
                        WICDecodeMetadataCacheOnDemand,
                    )
                    .map_err(|e| e.to_string())?;
                let frame = dec.GetFrame(0).map_err(|e| e.to_string())?;
                let (mut w, mut h) = (0u32, 0u32);
                frame.GetSize(&mut w, &mut h).map_err(|e| e.to_string())?;
                check_dims(u64::from(w), u64::from(h))?;
                let (tw, th) = thumb_size(w, h);
                let scaler = f.CreateBitmapScaler().map_err(|e| e.to_string())?;
                scaler
                    .Initialize(&frame, tw, th, WICBitmapInterpolationModeFant)
                    .map_err(|e| e.to_string())?;
                let conv = f.CreateFormatConverter().map_err(|e| e.to_string())?;
                conv.Initialize(
                    &scaler,
                    &GUID_WICPixelFormat24bppRGB,
                    WICBitmapDitherTypeNone,
                    None,
                    0.0,
                    WICBitmapPaletteTypeCustom,
                )
                .map_err(|e| e.to_string())?;
                let mut px = vec![0u8; (tw * th * 3) as usize];
                conv.CopyPixels(std::ptr::null(), tw * 3, &mut px)
                    .map_err(|e| e.to_string())?;
                Ok(Rgb { w: tw, h: th, px })
            }
        })
    }
}

// ---- bench ---------------------------------------------------------------------------------

struct Sample {
    path: PathBuf,
    kind: Kind,
    data: Vec<u8>,
    pixels: u64,
}

type Path_ = fn(&[u8]) -> Result<Rgb, String>;

fn bench(name: &str, files: &[&Sample], f: Path_, threads: usize, out: &mut String) {
    if files.is_empty() {
        return;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let t = Instant::now();
    let results: Vec<Result<Rgb, String>> =
        pool.install(|| files.par_iter().map(|s| f(&s.data)).collect());
    let secs = t.elapsed().as_secs_f64();
    let ok = results.iter().filter(|r| r.is_ok()).count();
    let mp: f64 = files
        .iter()
        .zip(&results)
        .filter(|(_, r)| r.is_ok())
        .map(|(s, _)| s.pixels as f64 / 1e6)
        .sum();
    let line = format!(
        "| {name} | {threads} | {} | {ok} | {secs:.2} | {:.0} | {:.0} | {:.2} |\n",
        files.len(),
        ok as f64 / secs,
        mp / secs,
        1000.0 * secs * threads as f64 / ok.max(1) as f64,
    );
    print!("{line}");
    out.push_str(&line);
    for (s, r) in files.iter().zip(&results) {
        if let Err(e) = r {
            out.push_str(&format!("|   failed: {} | {e} |\n", s.path.display()));
        }
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).expect("sample dir"));
    let out_path = PathBuf::from(args.get(2).expect("out .md"));
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);

    let mut samples = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d)? {
            let p = e?.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let data = std::fs::read(&p)?;
            let kind = format::sniff(&data, &p);
            let pixels =
                imagesize::blob_size(&data).map_or(0, |s| s.width as u64 * s.height as u64);
            samples.push(Sample {
                path: p,
                kind,
                data,
                pixels,
            });
        }
    }
    let mut by_kind: BTreeMap<Kind, Vec<&Sample>> = BTreeMap::new();
    for s in &samples {
        by_kind.entry(s.kind).or_default().push(s);
    }
    let mut out = String::new();
    out.push_str(
        "| path | threads | files | ok | s | images/s | MP/s | ms per image per thread |\n",
    );
    out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (kind, files) in &by_kind {
        let mb = files.iter().map(|s| s.data.len()).sum::<usize>() as f64 / 1e6;
        let mp = files.iter().map(|s| s.pixels).sum::<u64>() as f64 / 1e6;
        println!("{kind:?}: {} files, {mb:.0} MB, {mp:.0} MP", files.len());
        out.push_str(&format!(
            "| **{}: {} files, {mb:.0} MB, {mp:.0} MP** | | | | | | | |\n",
            kind.label(),
            files.len()
        ));
        let paths: Vec<(&str, Path_)> = match kind {
            Kind::Jpeg => vec![
                ("zune-jpeg full", zune_full),
                ("zune-jpeg full + resize", |d| zune_full(d).and_then(resize)),
                ("libjpeg-turbo full", |d| turbo(d, false)),
                ("libjpeg-turbo full + resize", |d| {
                    turbo(d, false).and_then(resize)
                }),
                ("libjpeg-turbo DCT-scaled", |d| turbo(d, true)),
                ("libjpeg-turbo DCT-scaled + resize", |d| {
                    turbo(d, true).and_then(resize)
                }),
                ("image crate + resize", |d| image_crate(d).and_then(resize)),
                ("WIC (scaler) ", wic::decode_thumb),
            ],
            Kind::Heif | Kind::Avif => vec![("WIC (scaler)", wic::decode_thumb)],
            Kind::Png | Kind::Gif | Kind::WebP | Kind::Bmp | Kind::Tiff => vec![
                ("image crate + resize", |d| image_crate(d).and_then(resize)),
                ("WIC (scaler)", wic::decode_thumb),
            ],
            _ => vec![],
        };
        for (name, f) in paths {
            bench(name, files, f, 1, &mut out);
            bench(name, files, f, threads, &mut out);
        }
    }

    out.push_str("\n## Decompression bombs\n\n| case | path | result | ms | peak Rust heap MiB |\n| --- | --- | --- | ---: | ---: |\n");
    for (case, data) in bombs() {
        let paths: Vec<(&str, Path_)> = vec![
            ("zune-jpeg", zune_full),
            ("libjpeg-turbo", |d| turbo(d, true)),
            ("image crate", image_crate),
            ("WIC", wic::decode_thumb),
        ];
        for (name, f) in paths {
            if (name == "zune-jpeg" || name == "libjpeg-turbo") && !case.starts_with("jpeg") {
                continue;
            }
            let base = CURRENT.load(Ordering::Relaxed);
            PEAK.store(base, Ordering::Relaxed);
            let t = Instant::now();
            let r = std::panic::catch_unwind(|| f(&data));
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let peak = (PEAK.load(Ordering::Relaxed) - base) as f64 / (1024.0 * 1024.0);
            let res = match r {
                Ok(Ok(img)) => format!("DECODED {}x{}", img.w, img.h),
                Ok(Err(e)) => format!("refused: {}", e.chars().take(80).collect::<String>()),
                Err(_) => "PANIC".into(),
            };
            out.push_str(&format!(
                "| {case} | {name} | {res} | {ms:.1} | {peak:.1} |\n"
            ));
        }
    }
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&out_path)?;
    f.write_all(out.as_bytes())?;
    println!("{out}");
    Ok(())
}

/// Files that claim (or really have) a huge size in a tiny body.
fn bombs() -> Vec<(&'static str, Vec<u8>)> {
    let mut v = Vec::new();
    // JPEG: SOI, DQT, SOF0 65500x65500 3 components, DHT-less, SOS: the header alone.
    let mut j = vec![0xFF, 0xD8];
    j.extend([0xFF, 0xDB, 0, 67, 0]);
    j.extend([1u8; 64]);
    j.extend([0xFF, 0xC0, 0, 17, 8, 0xFF, 0xDC, 0xFF, 0xDC, 3]);
    j.extend([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    j.extend([0xFF, 0xDA, 0, 12, 3, 1, 0, 2, 0, 3, 0, 0, 63, 0]);
    j.extend([0u8; 64]);
    j.extend([0xFF, 0xD9]);
    v.push(("jpeg header 65500x65500", j.clone()));
    // Same as progressive (SOF2): libjpeg keeps whole-image coefficients for those.
    let mut jp = j;
    jp[2 + 5 + 64 + 1] = 0xC2;
    v.push(("jpeg progressive 65500x65500", jp));
    // PNG IHDR 100000x100000 RGB with an empty IDAT.
    let mut p = b"\x89PNG\r\n\x1a\n".to_vec();
    png_chunk(&mut p, b"IHDR", &{
        let mut h = 100_000u32.to_be_bytes().to_vec();
        h.extend(100_000u32.to_be_bytes());
        h.extend([8, 2, 0, 0, 0]);
        h
    });
    png_chunk(&mut p, b"IDAT", &[0x78, 0x9C, 0x03, 0, 0, 0, 0, 1]);
    png_chunk(&mut p, b"IEND", &[]);
    v.push(("png header 100000x100000", p));
    // A real PNG: 12000x12000 gray, all zeros (432 MB as RGB once decoded, ~140 KB on disk).
    let real = {
        let mut buf = Vec::new();
        let enc = image::codecs::png::PngEncoder::new_with_quality(
            &mut buf,
            image::codecs::png::CompressionType::Best,
            image::codecs::png::FilterType::NoFilter,
        );
        let zeros = vec![0u8; 12_000 * 12_000];
        image::ImageEncoder::write_image(enc, &zeros, 12_000, 12_000, image::ExtendedColorType::L8)
            .unwrap();
        buf
    };
    v.push(("png real 12000x12000 zeros (144 MP)", real));
    // GIF logical screen 65535x65535 with one 1x1 frame.
    let mut g = b"GIF89a".to_vec();
    g.extend([0xFF, 0xFF, 0xFF, 0xFF, 0x80, 0, 0, 0, 0, 0, 0, 0, 0]);
    g.extend([0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 1, 0, 0x3B]);
    v.push(("gif screen 65535x65535", g));
    // WebP VP8X canvas 16384x16384 with no image chunk.
    let mut w = b"RIFF\x12\0\0\0WEBPVP8X\x0a\0\0\0".to_vec();
    w.extend([0, 0, 0, 0]);
    w.extend([0xFF, 0x3F, 0, 0xFF, 0x3F, 0]);
    v.push(("webp canvas 16384x16384", w));
    v
}

fn png_chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
    out.extend(u32::try_from(data.len()).unwrap().to_be_bytes());
    out.extend(ty);
    out.extend(data);
    out.extend(crc32(ty, data).to_be_bytes());
}

fn crc32(ty: &[u8], data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in ty.iter().chain(data) {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}
