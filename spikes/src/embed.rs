//! Spike c, part 4: the read -> decode -> embed pipeline on real library images.
//!
//! Picks whole folders at random (fixed seed) from the inventory CSV until it has `--n` images
//! whose shorter side is at least 64 px (smaller ones take the pixel branch, not embeddings),
//! then: 8 readers (listing order, one whole-file read each) -> decoding pool (JPEG with DCT
//! scaling through libjpeg-turbo, the rest through the `image` crate; alpha over mid-gray) ->
//! 288x288 squash, ImageNet normalization -> SSCD on DirectML in batches of 64. Writes the
//! 512-d embeddings (`vectors.f32`, L2-normalized) and `paths.txt` (same order), and reports
//! the rate of each stage. Read-only on the library.
//!
//! Usage: cargo run --release --features spikes-native --example embed -- <inventory.csv>
//!        <sscd.onnx> <out-dir> [--n N] [--readers R]

use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::time::Instant;

use fast_image_resize as fr;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

const SIZE: usize = 288;
const BATCH: usize = 64;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const MAX_PIXELS: u64 = 300_000_000;

/// (path, is JPEG, size in bytes).
type Item = (String, bool, u64);

fn split_path(line: &str) -> Option<(String, &str)> {
    let body = line.strip_prefix('"')?;
    let mut path = String::new();
    let mut chars = body.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c == '"' {
            if chars.peek().map(|&(_, n)| n) == Some('"') {
                path.push('"');
                chars.next();
            } else {
                return Some((path, body.get(i + 2..)?));
            }
        } else {
            path.push(c);
        }
    }
    None
}

/// RGBA8 of the picture (first frame), JPEG scaled in the DCT so its shorter side stays >= 288.
fn decode(data: &[u8], jpeg: bool) -> Result<(u32, u32, Vec<u8>), String> {
    if jpeg {
        return std::panic::catch_unwind(|| -> Result<(u32, u32, Vec<u8>), String> {
            let mut d = mozjpeg::Decompress::new_mem(data).map_err(|e| e.to_string())?;
            let (w, h) = d.size();
            if (w as u64) * (h as u64) > MAX_PIXELS {
                return Err("too large".into());
            }
            let mut num = 8u8;
            for n in [1u8, 2, 4] {
                if w.min(h) * usize::from(n) / 8 >= SIZE {
                    num = n;
                    break;
                }
            }
            d.scale(num);
            let mut s = d.rgba().map_err(|e| e.to_string())?;
            let (ow, oh) = (s.width() as u32, s.height() as u32);
            let px = s.read_scanlines::<u8>().map_err(|e| e.to_string())?;
            s.finish().map_err(|e| e.to_string())?;
            Ok((ow, oh, px))
        })
        .unwrap_or_else(|_| Err("libjpeg error".into()));
    }
    let mut r = image::ImageReader::new(std::io::Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(2 << 30);
    r.limits(limits);
    let img = r.decode().map_err(|e| e.to_string())?.into_rgba8();
    Ok((img.width(), img.height(), img.into_raw()))
}

/// Squash to 288x288, alpha over mid-gray, ImageNet-normalized CHW f32.
fn to_tensor(w: u32, h: u32, rgba: Vec<u8>) -> Result<Vec<f32>, String> {
    let src = fr::images::Image::from_vec_u8(w, h, rgba, fr::PixelType::U8x4)
        .map_err(|e| e.to_string())?;
    let mut dst = fr::images::Image::new(SIZE as u32, SIZE as u32, fr::PixelType::U8x4);
    fr::Resizer::new()
        .resize(
            &src,
            &mut dst,
            &fr::ResizeOptions::new()
                .resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Bilinear)),
        )
        .map_err(|e| e.to_string())?;
    let px = dst.buffer();
    let mut out = vec![0f32; 3 * SIZE * SIZE];
    for i in 0..SIZE * SIZE {
        let a = f32::from(px[i * 4 + 3]) / 255.0;
        for c in 0..3 {
            let v = (f32::from(px[i * 4 + c]) / 255.0) * a + 0.5 * (1.0 - a);
            out[c * SIZE * SIZE + i] = (v - MEAN[c]) / STD[c];
        }
    }
    Ok(out)
}

fn main() -> ort::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let csv = std::fs::read_to_string(args.get(1).expect("inventory.csv")).expect("csv");
    let model = PathBuf::from(args.get(2).expect("sscd.onnx"));
    let out_dir = PathBuf::from(args.get(3).expect("out dir"));
    let flag = |name: &str, default: usize| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let want = flag("--n", 100_000);
    let readers = flag("--readers", 8);
    std::fs::create_dir_all(&out_dir).expect("out dir");

    // Images >= 64 px by folder, in listing order.
    let mut folders: Vec<(String, Vec<Item>)> = Vec::new();
    for line in csv.lines().skip(1) {
        let Some((path, rest)) = split_path(line) else {
            continue;
        };
        let c: Vec<&str> = rest.split(',').collect();
        let kind = c.get(1).copied().unwrap_or("");
        if !matches!(kind, "jpeg" | "png" | "gif" | "webp" | "bmp") {
            continue;
        }
        let (w, h): (u64, u64) = (
            c.get(3).and_then(|v| v.parse().ok()).unwrap_or(0),
            c.get(4).and_then(|v| v.parse().ok()).unwrap_or(0),
        );
        if w.min(h) < 64 || w * h > MAX_PIXELS {
            continue;
        }
        let size = c.get(2).and_then(|v| v.parse().ok()).unwrap_or(0);
        let folder = path.rsplit_once('\\').map_or("", |(f, _)| f).to_owned();
        if folders.last().is_none_or(|(f, _)| *f != folder) {
            folders.push((folder, Vec::new()));
        }
        folders
            .last_mut()
            .unwrap()
            .1
            .push((path, kind == "jpeg", size));
    }
    let mut order: Vec<usize> = (0..folders.len()).collect();
    let mut state = 0x5851_F42D_4C95_7F2Du64;
    for i in (1..order.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        order.swap(i, (state % (i as u64 + 1)) as usize);
    }
    let mut chosen: Vec<usize> = Vec::new();
    let mut count = 0;
    for &f in &order {
        if count >= want {
            break;
        }
        chosen.push(f);
        count += folders[f].1.len();
    }
    chosen.sort_unstable(); // back to listing order
    let files: Vec<Item> = chosen
        .iter()
        .flat_map(|&f| folders[f].1.iter().cloned())
        .collect();
    let total_bytes: u64 = files.iter().map(|f| f.2).sum();
    println!(
        "{} images from {} folders, {:.1} GiB",
        files.len(),
        chosen.len(),
        total_bytes as f64 / (1u64 << 30) as f64
    );

    let env = ort::init().build()?;
    let mut session = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_memory_pattern(false)?
        .with_parallel_execution(false)?
        .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])?
        .commit_from_file(&model)?;

    let next = AtomicUsize::new(0);
    let read_bytes = AtomicU64::new(0);
    let read_ns = AtomicU64::new(0);
    let decode_ns = AtomicU64::new(0);
    let failed = AtomicUsize::new(0);
    let (raw_tx, raw_rx) = sync_channel::<(usize, Vec<u8>)>(256);
    let (ten_tx, ten_rx) = sync_channel::<(usize, Vec<f32>)>(512);
    let raw_rx = std::sync::Mutex::new(raw_rx);
    let mut vectors: Vec<Option<Vec<f32>>> = vec![None; files.len()];
    let mut infer_secs = 0.0;
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..readers {
            let raw_tx = raw_tx.clone();
            s.spawn(|| {
                let raw_tx = raw_tx;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((path, _, _)) = files.get(i) else {
                        break;
                    };
                    let t = Instant::now();
                    match std::fs::read(path) {
                        Ok(data) => {
                            read_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            read_bytes.fetch_add(data.len() as u64, Ordering::Relaxed);
                            if raw_tx.send((i, data)).is_err() {
                                break;
                            }
                        }
                        Err(_) => {
                            failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
        drop(raw_tx);
        for _ in 0..12 {
            let ten_tx = ten_tx.clone();
            let raw_rx = &raw_rx;
            let (files, decode_ns, failed) = (&files, &decode_ns, &failed);
            s.spawn(move || {
                loop {
                    let msg = raw_rx.lock().unwrap().recv();
                    let Ok((i, data)) = msg else { break };
                    let t = Instant::now();
                    let r = decode(&data, files[i].1).and_then(|(w, h, px)| to_tensor(w, h, px));
                    decode_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    match r {
                        Ok(v) => {
                            if ten_tx.send((i, v)).is_err() {
                                break;
                            }
                        }
                        Err(_) => {
                            failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
        drop(ten_tx);
        // Inference on this thread.
        let mut batch_idx = Vec::with_capacity(BATCH);
        let mut batch = Vec::with_capacity(BATCH * 3 * SIZE * SIZE);
        let mut last = Instant::now();
        let mut done = 0usize;
        let mut flush = |idx: &mut Vec<usize>, buf: &mut Vec<f32>, secs: &mut f64| {
            if idx.is_empty() {
                return;
            }
            let t = Instant::now();
            let input = Tensor::from_array((
                [idx.len(), 3, SIZE, SIZE],
                std::mem::take(buf).into_boxed_slice(),
            ))
            .expect("tensor");
            let out = session.run(ort::inputs![input]).expect("run");
            let (_, emb) = out[0].try_extract_tensor::<f32>().expect("extract");
            for (k, &i) in idx.iter().enumerate() {
                let mut v = emb[k * 512..(k + 1) * 512].to_vec();
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|x| *x /= n);
                vectors[i] = Some(v);
            }
            *secs += t.elapsed().as_secs_f64();
            idx.clear();
            buf.reserve(BATCH * 3 * SIZE * SIZE);
        };
        for (i, v) in ten_rx {
            batch_idx.push(i);
            batch.extend_from_slice(&v);
            done += 1;
            if batch_idx.len() == BATCH {
                flush(&mut batch_idx, &mut batch, &mut infer_secs);
            }
            if last.elapsed().as_secs() >= 30 {
                println!(
                    "{done}/{} in {:.0} s ({:.0}/s)",
                    files.len(),
                    t0.elapsed().as_secs_f64(),
                    done as f64 / t0.elapsed().as_secs_f64()
                );
                last = Instant::now();
            }
        }
        flush(&mut batch_idx, &mut batch, &mut infer_secs);
    });
    let secs = t0.elapsed().as_secs_f64();
    let ok = vectors.iter().filter(|v| v.is_some()).count();
    let report = format!(
        "images: {} (ok {ok}, failed {})\nwall: {secs:.0} s = {:.0} images/s end to end, {:.1} MiB/s read\nreaders: {readers}, busy {:.0} thread-s; decoders: 12, busy {:.0} thread-s ({:.1} ms/image); inference busy {infer_secs:.0} s ({:.0} images/s)\n",
        files.len(),
        failed.load(Ordering::Relaxed),
        ok as f64 / secs,
        read_bytes.load(Ordering::Relaxed) as f64 / (1u64 << 20) as f64 / secs,
        read_ns.load(Ordering::Relaxed) as f64 / 1e9,
        decode_ns.load(Ordering::Relaxed) as f64 / 1e9,
        decode_ns.load(Ordering::Relaxed) as f64 / 1e6 / ok.max(1) as f64,
        ok as f64 / infer_secs.max(1e-9),
    );
    print!("{report}");
    let mut vf = BufWriter::new(
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(out_dir.join("vectors.f32"))
            .expect("vectors"),
    );
    let mut pf = BufWriter::new(
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(out_dir.join("paths.txt"))
            .expect("paths"),
    );
    for (f, v) in files.iter().zip(&vectors) {
        if let Some(v) = v {
            for x in v {
                vf.write_all(&x.to_le_bytes()).expect("write");
            }
            writeln!(pf, "{}", f.0).expect("write");
        }
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(out_dir.join("embed-report.txt"))
        .expect("report")
        .write_all(report.as_bytes())
        .expect("write");
    Ok(())
}
