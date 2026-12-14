//! Spike c, part 2: nearest-neighbor search over 1 million 512-d embeddings.
//!
//! Compares `usearch` HNSW (CPU, f16 storage) with exact brute force (blocked SGEMM on the
//! CPU through `matrixmultiply`). The vectors are synthetic but clumpy like a photo library:
//! groups of ~20 around random centers (bursts, same scene) plus near-copies (re-encodes), all
//! unit length, inner product = cosine. Recall@10 of HNSW is measured against brute force on a
//! fixed sample of queries; the full brute-force self-join time is extrapolated from that
//! sample. The vectors are also written to disk for the GPU brute-force test.
//!
//! `--load <vectors.f32>` uses real embeddings (from `examples/embed.rs`) instead, with random
//! queries.
//!
//! Usage: cargo run --release --features spikes-native --example knn -- <out-dir> [--n N]
//!        [--queries Q] [--load vectors.f32]

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

const DIM: usize = 512;
const K: usize = 10;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Approximately normal (sum of 4 uniforms, centered, unit variance).
    fn gauss(&mut self) -> f32 {
        let mut s = 0.0f32;
        for _ in 0..4 {
            s += (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        }
        (s - 2.0) * 1.732
    }
}

fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= n);
}

/// Clumpy synthetic unit vectors: centers, members with noise, every 10th member a near-copy
/// of the previous one. Also written to `<out-dir>/vectors.f32` for the GPU test.
fn synthetic(
    n: usize,
    out_dir: &std::path::Path,
    log: &mut impl FnMut(String),
) -> std::io::Result<Vec<f32>> {
    let t = Instant::now();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut data = vec![0f32; n * DIM];
    let mut center = vec![0f32; DIM];
    for i in 0..n {
        if i % 20 == 0 {
            center.iter_mut().for_each(|c| *c = rng.gauss());
            normalize(&mut center);
        }
        let (before, row) = data.split_at_mut(i * DIM);
        let row = &mut row[..DIM];
        if i % 10 == 1 {
            let prev = &before[(i - 1) * DIM..];
            for (d, p) in row.iter_mut().zip(prev) {
                *d = p + 0.02 * rng.gauss() / (DIM as f32).sqrt();
            }
        } else {
            for (d, c) in row.iter_mut().zip(&center) {
                *d = c + 0.8 * rng.gauss() / (DIM as f32).sqrt();
            }
        }
        normalize(row);
    }
    log(format!(
        "data: {n} x {DIM} f32 generated in {:.1} s",
        t.elapsed().as_secs_f64()
    ));
    {
        let mut f = std::io::BufWriter::new(
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(out_dir.join("vectors.f32"))?,
        );
        for x in &data {
            f.write_all(&x.to_le_bytes())?;
        }
    }

    Ok(data)
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(args.get(1).expect("out dir"));
    let flag = |name: &str, default: usize| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let load = args
        .iter()
        .position(|a| a == "--load")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);
    let mut n = flag("--n", 1_000_000);
    let q = flag("--queries", 2000);
    std::fs::create_dir_all(&out_dir)?;
    let mut report = String::new();
    let mut log = |s: String| {
        println!("{s}");
        report.push_str(&s);
        report.push('\n');
    };

    let t = Instant::now();
    let data = if let Some(path) = &load {
        let bytes = std::fs::read(path)?;
        let data: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        n = data.len() / DIM;
        log(format!(
            "data: {n} x {DIM} f32 loaded from {} in {:.1} s",
            path.display(),
            t.elapsed().as_secs_f64()
        ));
        data
    } else {
        synthetic(n, &out_dir, &mut log)?
    };
    // Exact top-K for the query sample: blocked SGEMM (queries x block of the base).
    // Half of the queries are near-copies (index % 10 == 1), half anything.
    let queries: Vec<usize> = (0..q)
        .map(|i| {
            if i % 2 == 0 || load.is_some() {
                (i * 7919 + 13) % n
            } else {
                ((i * 7919) % n) / 10 * 10 + 1
            }
        })
        .collect();
    let qm: Vec<f32> = queries
        .iter()
        .flat_map(|&i| data[i * DIM..(i + 1) * DIM].iter().copied())
        .collect();
    let t = Instant::now();
    let block = 65_536;
    let mut best: Vec<Vec<(f32, usize)>> = vec![Vec::with_capacity(K + 1); q];
    let mut scores = vec![0f32; q * block];
    for start in (0..n).step_by(block) {
        let b = block.min(n - start);
        // scores[q x b] = qm[q x DIM] * base[b x DIM]^T
        sgemm(
            q,
            DIM,
            b,
            &qm,
            &data[start * DIM..(start + b) * DIM],
            &mut scores,
        );
        for (qi, top) in best.iter_mut().enumerate() {
            for (j, &s) in scores[qi * b..qi * b + b].iter().enumerate() {
                if top.len() < K || s > top[K - 1].0 {
                    let pos = top.partition_point(|&(x, _)| x >= s);
                    top.insert(pos, (s, start + j));
                    top.truncate(K);
                }
            }
        }
    }
    let bf_secs = t.elapsed().as_secs_f64();
    log(format!(
        "brute force CPU (matrixmultiply, threaded): {q} queries x {n} in {bf_secs:.1} s -> full self-join of {n} estimated {:.0} s ({:.1} min)",
        bf_secs * n as f64 / q as f64,
        bf_secs * n as f64 / q as f64 / 60.0
    ));

    // HNSW.
    for (conn, ef_add, quant) in [
        (16usize, 128usize, ScalarKind::F16),
        (32, 200, ScalarKind::F16),
        (16, 128, ScalarKind::F32),
    ] {
        let opts = IndexOptions {
            dimensions: DIM,
            metric: MetricKind::IP,
            quantization: quant,
            connectivity: conn,
            expansion_add: ef_add,
            expansion_search: 64,
            multi: false,
        };
        let index = Index::new(&opts).expect("index");
        let threads = 16;
        index
            .reserve_capacity_and_threads(n, threads)
            .expect("reserve");
        let t = Instant::now();
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        index
                            .add(i as u64, &data[i * DIM..(i + 1) * DIM])
                            .expect("add");
                    }
                });
            }
        });
        let build = t.elapsed().as_secs_f64();
        log(format!(
            "HNSW M={conn} ef_add={ef_add} {quant:?}: build {build:.0} s on {threads} threads, memory {:.0} MiB, {}",
            index.memory_usage() as f64 / (1024.0 * 1024.0),
            index.hardware_acceleration()
        ));
        for ef in [64usize, 128, 256] {
            index.change_expansion_search(ef);
            // Recall@K on the sample.
            // Recall by score, not by id: exact copies tie, and with more than K tied vectors
            // any K of them are a correct answer. A returned key counts when its exact cosine
            // reaches the true K-th score; near-copies (cosine >= 0.9) are what the duplicate
            // finder must not miss, so they are also counted per query.
            let (mut hit, mut near, mut near_hit, mut self_hit, mut short_q) =
                (0usize, 0usize, 0usize, 0usize, 0usize);
            for (qi, &i) in queries.iter().enumerate() {
                let qv = &data[i * DIM..(i + 1) * DIM];
                let m = index.search(qv, K).expect("search");
                self_hit += usize::from(m.keys.contains(&(i as u64)));
                let got: Vec<f32> = m
                    .keys
                    .iter()
                    .map(|&k| {
                        let d = &data[k as usize * DIM..(k as usize + 1) * DIM];
                        qv.iter().zip(d).map(|(a, b)| a * b).sum::<f32>()
                    })
                    .collect();
                let kth = best[qi].iter().map(|x| x.0).fold(f32::MAX, f32::min);
                hit += got.iter().filter(|&&g| g >= kth - 1e-4).count().min(K);
                let want = best[qi].iter().filter(|x| x.0 >= 0.9).count();
                let have = got.iter().filter(|&&g| g >= 0.9).count().min(want);
                near += want;
                near_hit += have;
                short_q += usize::from(have < want);
            }
            // Full self-join time (every vector queries its K neighbors).
            let t = Instant::now();
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        loop {
                            let i = next.fetch_add(256, Ordering::Relaxed);
                            if i >= n {
                                break;
                            }
                            for j in i..(i + 256).min(n) {
                                let _ = index.search(&data[j * DIM..(j + 1) * DIM], K);
                            }
                        }
                    });
                }
            });
            log(format!(
                "  ef_search={ef}: recall@{K} {:.4}, near-copy recall {near_hit}/{near} ({short_q} queries short), query itself found {self_hit}/{q}, self-join of {n} in {:.0} s",
                hit as f64 / (q * K) as f64,
                t.elapsed().as_secs_f64()
            ));
        }
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(out_dir.join("knn-report.txt"))?
        .write_all(report.as_bytes())
}

#[expect(
    unsafe_code,
    reason = "matrixmultiply::sgemm takes raw pointers (spike only)"
)]
fn sgemm(m: usize, k: usize, n: usize, a: &[f32], b_rows: &[f32], c: &mut [f32]) {
    assert!(a.len() >= m * k && b_rows.len() >= n * k && c.len() >= m * n);
    // SAFETY: the asserts above guarantee every index the strides reach is in bounds:
    // a is m x k row-major, b_rows is n x k row-major read as its transpose (k x n with
    // row stride 1 and column stride k), c is m x n row-major.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b_rows.as_ptr(),
            1,
            k as isize,
            0.0,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}
