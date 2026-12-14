//! Spike c: embedding inference through ONNX Runtime (`ort`) on CPU, DirectML and CUDA.
//!
//! For each exported model (`scripts/export-models.py`): session creation time, parity against
//! the PyTorch reference outputs written by the export script (cosine similarity, max abs
//! difference) and throughput for batch sizes 1, 16 and 64 (first run excluded: warm-up).
//!
//! Usage: cargo run --release --features spikes-native --example infer -- <onnx-dir> <out.md>
//!        [--ep cpu,dml,cuda,cuda-fp32] [--models sscd_disc_mixup,...] [--images N]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn session(env: &ort::environment::Environment, model: &Path, ep: &str) -> ort::Result<Session> {
    let b = Session::builder(env)?.with_optimization_level(GraphOptimizationLevel::Level3)?;
    let mut b = match ep {
        "cpu" => b,
        "dml" => b
            .with_memory_pattern(false)?
            .with_parallel_execution(false)?
            .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])?,
        // `cuda` keeps ONNX Runtime's default (TF32 math on Ampere and newer); `cuda-fp32` turns
        // TF32 off for full fp32 precision.
        "cuda" | "cuda-fp32" => b.with_execution_providers([ort::ep::CUDA::default()
            .with_tf32(ep == "cuda")
            .build()
            .error_on_failure()])?,
        other => panic!("unknown EP {other}"),
    };
    b.commit_from_file(model)
}

fn run(s: &mut Session, input: &[f32], batch: usize, size: usize) -> ort::Result<Vec<f32>> {
    let t = Tensor::from_array(([batch, 3, size, size], input.to_vec().into_boxed_slice()))?;
    let out = s.run(ort::inputs![t])?;
    let (_, data) = out[0].try_extract_tensor::<f32>()?;
    Ok(data.to_vec())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).expect("onnx dir"));
    let out_path = PathBuf::from(args.get(2).expect("out .md"));
    let opt = |name: &str, default: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_owned())
    };
    let eps = opt("--ep", "cpu,dml,cuda");
    let models = opt("--models", "sscd_disc_mixup,dinov2_vits14,dinov2_vitb14");
    let images: usize = opt("--images", "256").parse().unwrap();

    let env = ort::init().build().expect("ONNX Runtime environment");
    let mut md = String::from(
        "| model | EP | session s | parity cos min | max abs diff | batch | images/s |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for model in models.split(',') {
        let path = dir.join(format!("{model}.onnx"));
        if !path.is_file() {
            println!("skip {model}: no {}", path.display());
            continue;
        }
        // References: <model>.refN.input.f32 / .output.f32 (one image each).
        let mut refs = Vec::new();
        for i in 1..10 {
            let inp = dir.join(format!("{model}.ref{i}.input.f32"));
            if inp.is_file() {
                refs.push((
                    read_f32(&inp),
                    read_f32(&dir.join(format!("{model}.ref{i}.output.f32"))),
                ));
            }
        }
        let size = ((refs[0].0.len() / 3) as f64).sqrt() as usize;
        for ep in eps.split(',') {
            let t = Instant::now();
            let mut s = match session(&env, &path, ep) {
                Ok(s) => s,
                Err(e) => {
                    let line = format!("| {model} | {ep} | failed: {e} | | | | |\n");
                    print!("{line}");
                    md.push_str(&line);
                    continue;
                }
            };
            let session_secs = t.elapsed().as_secs_f64();
            let (mut cos_min, mut diff_max) = (1.0f64, 0.0f32);
            for (inp, want) in &refs {
                let got = run(&mut s, inp, 1, size).unwrap();
                cos_min = cos_min.min(cosine(&got, want));
                diff_max = got
                    .iter()
                    .zip(want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(diff_max, f32::max);
            }
            for batch in [1usize, 16, 64] {
                let input: Vec<f32> = (0..batch * 3 * size * size)
                    .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
                    .collect();
                run(&mut s, &input, batch, size).unwrap(); // warm-up
                let runs = (images / batch).max(2);
                let t = Instant::now();
                for _ in 0..runs {
                    run(&mut s, &input, batch, size).unwrap();
                }
                let ips = (runs * batch) as f64 / t.elapsed().as_secs_f64();
                let line = format!(
                    "| {model} | {ep} | {session_secs:.1} | {cos_min:.6} | {diff_max:.2e} | {batch} | {ips:.0} |\n"
                );
                print!("{line}");
                md.push_str(&line);
            }
        }
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&out_path)?
        .write_all(md.as_bytes())
}
