//! Spike c, part 3: exact top-k self-join on the GPU through ONNX Runtime + DirectML or CUDA.
//!
//! Runs the graphs of `scripts/build-knn-graph.py` (one f16 base chunk per graph, MatMul +
//! TopK) for every block of queries, merges the per-chunk top-k on the CPU and checks a sample
//! against an exact f32 dot product on the CPU.
//!
//! Usage: cargo run --release --features spikes-native --example knn_gpu -- <vectors.f32>
//!        <graph-dir> [--batch B] [--ep dml|cuda]

use std::path::PathBuf;
use std::time::Instant;

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use rayon::prelude::*;

const DIM: usize = 512;
const K: usize = 10;

fn main() -> ort::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let vectors = PathBuf::from(args.get(1).expect("vectors.f32"));
    let graphs = PathBuf::from(args.get(2).expect("graph dir"));
    let opt = |name: &str, default: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_owned())
    };
    let batch: usize = opt("--batch", "4096").parse().unwrap();
    let ep = opt("--ep", "dml");
    // `--queries Q` times only the first Q queries and extrapolates the full self-join.
    let max_queries: usize = opt("--queries", "0").parse().unwrap();

    let bytes = std::fs::read(&vectors).expect("read vectors");
    let data: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let n = data.len() / DIM;

    let env = ort::init().build()?;
    let mut chunks = Vec::new();
    let t = Instant::now();
    for c in 0.. {
        let p = graphs.join(format!("knn_chunk_{c}.onnx"));
        if !p.is_file() {
            break;
        }
        let b = Session::builder(&env)?.with_optimization_level(GraphOptimizationLevel::Level3)?;
        // The graphs multiply in f16, so CUDA's TF32 switch (fp32 math only) changes nothing.
        let mut b = if ep == "cuda" {
            b.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])?
        } else {
            b.with_memory_pattern(false)?
                .with_parallel_execution(false)?
                .with_execution_providers([ort::ep::DirectML::default()
                    .build()
                    .error_on_failure()])?
        };
        chunks.push(b.commit_from_file(&p)?);
    }
    let chunk_len = n.div_ceil(chunks.len());
    println!(
        "{n} vectors, {} chunks of {chunk_len}, sessions in {:.1} s",
        chunks.len(),
        t.elapsed().as_secs_f64()
    );

    let mut result: Vec<[(f32, u32); K]> = vec![[(f32::MIN, 0); K]; n];
    let t = Instant::now();
    let nq = if max_queries == 0 {
        n
    } else {
        max_queries.min(n)
    };
    for start in (0..nq).step_by(batch) {
        let b = batch.min(nq - start);
        let q = Tensor::from_array((
            [b, DIM],
            data[start * DIM..(start + b) * DIM]
                .to_vec()
                .into_boxed_slice(),
        ))?;
        let mut merged: Vec<Vec<(f32, u32)>> = vec![Vec::with_capacity(K * chunks.len()); b];
        for (c, s) in chunks.iter_mut().enumerate() {
            let out = s.run(ort::inputs![&q])?;
            let (_, scores) = out[0].try_extract_tensor::<f32>()?;
            let (_, idx) = out[1].try_extract_tensor::<i64>()?;
            for (r, m) in merged.iter_mut().enumerate() {
                for j in 0..K {
                    m.push((
                        scores[r * K + j],
                        (c * chunk_len) as u32 + idx[r * K + j] as u32,
                    ));
                }
            }
        }
        for (r, mut m) in merged.into_iter().enumerate() {
            m.sort_by(|a, b| b.0.total_cmp(&a.0));
            result[start + r].copy_from_slice(&m[..K]);
        }
    }
    let secs = t.elapsed().as_secs_f64();
    println!(
        "top-{K} of {nq} queries x {n} on {ep} in {secs:.1} s ({:.0} queries/s, batch {batch}); full self-join estimated {:.0} s",
        nq as f64 / secs,
        n as f64 / (nq as f64 / secs)
    );

    // Check 200 queries against an exact f32 CPU computation.
    let sample: Vec<usize> = (0..200).map(|i| (i * 7919 + 13) % nq).collect();
    let agree: usize = sample
        .par_iter()
        .map(|&i| {
            let qv = &data[i * DIM..(i + 1) * DIM];
            let mut all: Vec<(f32, u32)> = (0..n)
                .map(|j| {
                    let d = &data[j * DIM..(j + 1) * DIM];
                    (qv.iter().zip(d).map(|(a, b)| a * b).sum::<f32>(), j as u32)
                })
                .collect();
            all.select_nth_unstable_by(K, |a, b| b.0.total_cmp(&a.0));
            let truth: Vec<u32> = all[..K].iter().map(|x| x.1).collect();
            result[i].iter().filter(|x| truth.contains(&x.1)).count()
        })
        .sum();
    println!(
        "agreement with exact f32 top-{K} on 200 queries: {:.4}",
        agree as f64 / (200 * K) as f64
    );
    Ok(())
}
