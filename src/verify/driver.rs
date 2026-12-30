//! Batched Stage 4 candidate verification driver: linked images together, thumbnails kept between
//! batches.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::decode::{self, RgbaImage};
use crate::features::ImageFeatures;
use crate::format::Kind;
use crate::knn::CandidatePair;
use crate::paths::path_key;
use crate::read::{self, Opener, ReadOptions};
use crate::scan::FsView;

use super::{
    CropMode, FRAME_AR_LOG_TOL, ImageCache, LabCache, PairClass, PairInput, PairVerdict,
    VerifyOptions, VerifyOutcome, VerifyRep, aspect_log_diff, choose_orientation, verify_pair,
    verify_pair_cached,
};

// ---- Batched disk-friendly verification driver ---------------------------------------------

/// Memory of the thumbnails of an image and of its [`ImageCache`].
fn estimate_thumb_bytes(f: &ImageFeatures) -> usize {
    let (tw, th) = decode::fit_max_side(f.width, f.height, decode::THUMB_MAX_SIDE);
    let frames = if f.attrs.frames > 2 {
        3usize
    } else if f.attrs.frames == 2 {
        2usize
    } else {
        1usize
    };
    let pixels = (tw as usize).saturating_mul(th as usize);
    pixels
        .saturating_mul(4 * frames)
        .saturating_add(ImageCache::max_bytes(pixels, f.attrs.alpha_used))
}

/// Execution context for [`verify_candidates`].
pub struct VerifyContext<'a> {
    pub opts: &'a VerifyOptions,
    pub read_opts: &'a ReadOptions,
    pub decode_threads: usize,
    pub cancel: &'a AtomicBool,
    pub progress: Option<&'a AtomicU64>,
}

/// Runs Stage 4 layered verification across all Stage 3 `candidates`, reading and decoding
/// thumbnails in memory-bounded, listing-ordered batches through `fs` (works identically with
/// `RealFs` and `MemFs`) and computing on-demand `decode::native_pixel_hash` from the same read
/// buffer whenever needed.
pub fn verify_candidates<F: FsView + Opener>(
    fs: &F,
    candidates: &[CandidatePair],
    reps: &HashMap<[u8; 32], VerifyRep<'_>>,
    ctx: &VerifyContext<'_>,
) -> VerifyOutcome {
    let opts = ctx.opts;
    let read_opts = ctx.read_opts;
    let decode_threads = ctx.decode_threads;
    let cancel = ctx.cancel;
    let progress_counter = ctx.progress;
    let t0 = Instant::now();
    let mut outcome = VerifyOutcome::default();
    outcome.stats.candidates_in = candidates.len() as u64;
    if candidates.is_empty() {
        outcome.stats.elapsed = t0.elapsed();
        return outcome;
    }

    // 1. Pre-screen every candidate with cheap header/hash signals to decide whether thumbnails
    //    or on-demand `native_pixel_hash` are needed.
    let mut fast_verdicts: Vec<PairVerdict> = Vec::new();
    let mut thumb_indices: Vec<usize> = Vec::new();
    let mut need_native_hash: HashSet<[u8; 32]> = HashSet::new();

    for (ci, cand) in candidates.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            outcome.cancelled = true;
            outcome.stats.elapsed = t0.elapsed();
            return outcome;
        }
        let (Some(ra), Some(rb)) = (reps.get(&cand.hash_a), reps.get(&cand.hash_b)) else {
            continue;
        };
        let fa = ra.features;
        let fb = rb.features;
        let blocking = fa.attrs.blocking_diffs(&fb.attrs);
        let (orient, phash_best8, _) = choose_orientation(fa, fb);
        let ar_log = aspect_log_diff(fa.width, fa.height, fb.width, fb.height, orient);
        let tiny = fa.width.min(fa.height).min(fb.width).min(fb.height) < opts.tiny_max_side;

        // Check if on-demand native pixel hash can resolve a scaled decode (e.g. large JPEG).
        if opts.check_native_pixels
            && blocking.is_empty()
            && orient == 0
            && fa.width == fb.width
            && fa.height == fb.height
            && (fa.pixel_hash.is_none() || fb.pixel_hash.is_none())
        {
            if fa.pixel_hash.is_none() {
                need_native_hash.insert(cand.hash_a);
            }
            if fb.pixel_hash.is_none() {
                need_native_hash.insert(cand.hash_b);
            }
        }

        let same_frame = ar_log <= FRAME_AR_LOG_TOL;
        let wants_crop = match opts.crop_mode {
            CropMode::Off => false,
            CropMode::Always => !tiny,
            CropMode::Auto => {
                !tiny
                    && (cand.sscd_cosine.is_some_and(|c| c >= 0.55)
                        || (cand.sscd_cosine.is_none() && phash_best8 <= opts.yellow_phash8_max))
            }
        };
        // Decode thumbnails for same-frame Oklab comparison, explicit crop registration, AND
        // non-tiny Yellow candidates so pure-Rust local-keypoint RANSAC can geometrically separate
        // real crops/variants from unrelated or different-pose `Similar` pairs.
        let wants_geom = !tiny
            && (cand.sscd_cosine.is_some_and(|c| c >= opts.yellow_sscd_min)
                || (cand.sscd_cosine.is_none() && phash_best8 <= opts.yellow_phash8_max));
        let needs_thumb = same_frame || wants_crop || wants_geom;

        if needs_thumb {
            thumb_indices.push(ci);
        } else {
            let v = verify_pair(
                &PairInput {
                    hash_a: cand.hash_a,
                    hash_b: cand.hash_b,
                    rep_a: Arc::clone(&cand.rep_a),
                    rep_b: Arc::clone(&cand.rep_b),
                    feat_a: fa,
                    feat_b: fb,
                    thumbs_a: None,
                    thumbs_b: None,
                    sscd_cosine: cand.sscd_cosine,
                    sscd_csls: cand.sscd_csls,
                    native_same_pixels: false,
                },
                opts,
            );
            fast_verdicts.push(v);
            if let Some(p) = progress_counter {
                p.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    sort_pairs_by_links(&mut thumb_indices, candidates, reps);

    // 2. Partition `thumb_indices` into memory-bounded batches whose unique thumbnails fit inside
    //    `opts.thumb_budget_bytes`.
    let budget = opts.thumb_budget_bytes.max(16 * 1024 * 1024);
    let mut batches: Vec<(Vec<usize>, Vec<[u8; 32]>)> = Vec::new();
    let mut cur_pairs: Vec<usize> = Vec::new();
    let mut cur_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut cur_bytes: usize = 0;

    for ci in thumb_indices {
        let cand = &candidates[ci];
        let mut add_bytes = 0usize;
        if !cur_hashes.contains(&cand.hash_a)
            && let Some(r) = reps.get(&cand.hash_a)
        {
            add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
        }
        if cand.hash_b != cand.hash_a
            && !cur_hashes.contains(&cand.hash_b)
            && let Some(r) = reps.get(&cand.hash_b)
        {
            add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
        }
        if !cur_pairs.is_empty() && cur_bytes.saturating_add(add_bytes) > budget {
            let mut hs: Vec<[u8; 32]> = cur_hashes.drain().collect();
            hs.sort_unstable();
            batches.push((std::mem::take(&mut cur_pairs), hs));
            cur_bytes = 0;
            // Recompute `add_bytes` for the fresh batch.
            add_bytes = 0;
            if let Some(r) = reps.get(&cand.hash_a) {
                add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
            }
            if cand.hash_b != cand.hash_a
                && let Some(r) = reps.get(&cand.hash_b)
            {
                add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
            }
        }
        cur_hashes.insert(cand.hash_a);
        cur_hashes.insert(cand.hash_b);
        cur_bytes = cur_bytes.saturating_add(add_bytes);
        cur_pairs.push(ci);
    }
    if !cur_pairs.is_empty() {
        let mut hs: Vec<[u8; 32]> = cur_hashes.into_iter().collect();
        hs.sort_unstable();
        batches.push((cur_pairs, hs));
    }

    // Persist on-demand native pixel hashes across batches so they are computed at most once.
    let mut native_px_cache: HashMap<[u8; 32], [u8; 32]> = HashMap::new();
    let mut all_verdicts = fast_verdicts;
    all_verdicts.reserve(candidates.len());

    let workers = if decode_threads == 0 {
        std::thread::available_parallelism()
            .map_or(8, usize::from)
            .clamp(1, 16)
    } else {
        decode_threads.clamp(1, 64)
    };

    let decode_budget = read::Budget::new(decode::DECODE_BUDGET);

    // Thumbnails, and what was computed from them, of the images that the next batch needs again.
    let mut thumbs_map: HashMap<[u8; 32], Vec<RgbaImage>> = HashMap::new();
    let mut image_cache: HashMap<[u8; 32], ImageCache> = HashMap::new();

    for (mut batch_pairs, batch_hashes) in batches {
        if cancel.load(Ordering::Relaxed) {
            outcome.cancelled = true;
            outcome.stats.elapsed = t0.elapsed();
            return outcome;
        }
        thumbs_map.retain(|h, _| batch_hashes.binary_search(h).is_ok());
        image_cache.retain(|h, _| thumbs_map.contains_key(h));
        // Sort files by path key so HDD reads happen in disk/listing order.
        let mut to_read: Vec<([u8; 32], Kind, PathBuf)> = batch_hashes
            .into_iter()
            .filter(|h| !thumbs_map.contains_key(h))
            .filter_map(|h| reps.get(&h).map(|r| (h, r.kind, r.path.to_path_buf())))
            .collect();
        to_read.sort_by_cached_key(|(_, _, p)| path_key(p));

        let paths: Vec<&Path> = to_read.iter().map(|(_, _, p)| p.as_path()).collect();
        let mut ropts = *read_opts;
        ropts.keep_bytes = true;

        struct ThumbJob {
            hash: [u8; 32],
            kind: Kind,
            bytes: read::Bytes,
            want_native: bool,
        }
        type ThumbOut = ([u8; 32], Option<Vec<RgbaImage>>, Option<[u8; 32]>);

        std::thread::scope(|s| {
            let (jtx, jrx) = crossbeam_channel::bounded::<ThumbJob>(workers * 2);
            let (otx, orx) = crossbeam_channel::unbounded::<ThumbOut>();
            for _ in 0..workers {
                let jrx = jrx.clone();
                let otx = otx.clone();
                let decode_budget = &decode_budget;
                s.spawn(move || {
                    for job in jrx {
                        if cancel.load(Ordering::Relaxed) {
                            drop(job.bytes);
                            break;
                        }
                        let need = decode::memory_needed(job.kind, &job.bytes, true);
                        let Some(permit) = decode_budget.acquire(need, cancel) else {
                            break;
                        };
                        let (thumbs, native) = match decode::decode_for_verify(
                            job.kind,
                            &job.bytes,
                            job.want_native,
                        ) {
                            Ok((t, nh)) => (Some(t), nh),
                            Err(_) => (None, None),
                        };
                        drop(permit);
                        drop(job.bytes);
                        if otx.send((job.hash, thumbs, native)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(jrx);
            drop(otx);

            read::read_files(fs, &paths, &ropts, cancel, |done| {
                let (hash, kind, _) = to_read[done.job];
                if let Ok(mut rf) = done.result
                    && let Some(bytes) = rf.bytes.take()
                {
                    let want_native =
                        need_native_hash.contains(&hash) && !native_px_cache.contains_key(&hash);
                    let _ = jtx.send(ThumbJob {
                        hash,
                        kind,
                        bytes,
                        want_native,
                    });
                }
                while let Ok((h, th, nat)) = orx.try_recv() {
                    if let Some(t) = th {
                        thumbs_map.insert(h, t);
                        outcome.stats.thumbs_decoded += 1;
                    }
                    if let Some(nh) = nat {
                        native_px_cache.insert(h, nh);
                        outcome.stats.native_hashes_computed += 1;
                    }
                }
            });
            drop(jtx);
            for (h, th, nat) in orx {
                if let Some(t) = th {
                    thumbs_map.insert(h, t);
                    outcome.stats.thumbs_decoded += 1;
                }
                if let Some(nh) = nat {
                    native_px_cache.insert(h, nh);
                    outcome.stats.native_hashes_computed += 1;
                }
            }
        });

        if cancel.load(Ordering::Relaxed) {
            outcome.cancelled = true;
            outcome.stats.elapsed = t0.elapsed();
            return outcome;
        }

        for &h in thumbs_map.keys() {
            image_cache.entry(h).or_default();
        }

        // Parallel verification of every pair in this batch.
        let verify_one = |ci: usize, lab_a: &mut LabCache| {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let cand = &candidates[ci];
            let ra = reps.get(&cand.hash_a)?;
            let rb = reps.get(&cand.hash_b)?;
            let pa = ra
                .features
                .pixel_hash
                .or_else(|| native_px_cache.get(&cand.hash_a).copied());
            let pb = rb
                .features
                .pixel_hash
                .or_else(|| native_px_cache.get(&cand.hash_b).copied());
            let native_same_pixels = matches!((pa, pb), (Some(a), Some(b)) if a == b);
            let v = verify_pair_cached(
                &PairInput {
                    hash_a: cand.hash_a,
                    hash_b: cand.hash_b,
                    rep_a: Arc::clone(&cand.rep_a),
                    rep_b: Arc::clone(&cand.rep_b),
                    feat_a: ra.features,
                    feat_b: rb.features,
                    thumbs_a: thumbs_map.get(&cand.hash_a).map(Vec::as_slice),
                    thumbs_b: thumbs_map.get(&cand.hash_b).map(Vec::as_slice),
                    sscd_cosine: cand.sscd_cosine,
                    sscd_csls: cand.sscd_csls,
                    native_same_pixels,
                },
                image_cache.get(&cand.hash_a),
                image_cache.get(&cand.hash_b),
                lab_a,
                opts,
            );
            if let Some(p) = progress_counter {
                p.fetch_add(1, Ordering::Relaxed);
            }
            Some(v)
        };
        batch_pairs.sort_unstable_by_key(|&ci| (candidates[ci].hash_a, candidates[ci].hash_b));
        // Pairs are sorted by image A: a run of pairs with the same A converts it to Oklab once
        // (long runs are split so that threads share them).
        const MAX_RUN: usize = 16;
        let runs: Vec<&[usize]> = batch_pairs
            .chunk_by(|&x, &y| candidates[x].hash_a == candidates[y].hash_a)
            .flat_map(|run| run.chunks(MAX_RUN))
            .collect();
        let batch_verdicts: Vec<PairVerdict> = runs
            .into_par_iter()
            .flat_map_iter(|run| {
                let mut lab_a = None;
                run.iter()
                    .filter_map(|&ci| verify_one(ci, &mut lab_a))
                    .collect::<Vec<_>>()
            })
            .collect();

        all_verdicts.extend(batch_verdicts);
    }

    if cancel.load(Ordering::Relaxed) {
        outcome.cancelled = true;
        outcome.stats.elapsed = t0.elapsed();
        return outcome;
    }

    // Deterministic sort of verdicts (in place: each pair is there once, and there can be millions).
    all_verdicts.sort_unstable_by(|a, b| {
        a.class
            .cmp(&b.class)
            .then_with(|| {
                let ca = a.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
                let cb = b.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
                cb.total_cmp(&ca)
            })
            .then_with(|| a.phash_best8.cmp(&b.phash_best8))
            .then_with(|| a.hash_a.cmp(&b.hash_a))
            .then_with(|| a.hash_b.cmp(&b.hash_b))
    });

    for v in &all_verdicts {
        match v.class {
            PairClass::Exact | PairClass::SamePixels => outcome.stats.green_same_pixels += 1,
            PairClass::Reencoded => outcome.stats.green_reencoded += 1,
            PairClass::NearIdentical | PairClass::Variant | PairClass::Edited => {
                outcome.stats.yellow_edited += 1;
            }
            PairClass::Similar => outcome.stats.yellow_similar += 1,
            PairClass::Different => outcome.stats.different += 1,
        }
    }
    outcome.verdicts = all_verdicts;
    outcome.stats.elapsed = t0.elapsed();
    outcome
}

/// Sorts pairs so that the pairs of an image are close together: images are numbered by walking the
/// links between them (breadth first, from the first path of each connected set), and pairs follow
/// their later image. Sets come in path order, so small ones are read in listing order.
/// Deterministic regardless of input order.
fn sort_pairs_by_links(
    thumb_indices: &mut [usize],
    candidates: &[CandidatePair],
    reps: &HashMap<[u8; 32], VerifyRep<'_>>,
) {
    let mut images: Vec<(String, [u8; 32])> = thumb_indices
        .iter()
        .flat_map(|&ci| [candidates[ci].hash_a, candidates[ci].hash_b])
        .collect::<HashSet<_>>()
        .into_iter()
        .map(|h| {
            (
                reps.get(&h).map_or_else(String::new, |r| path_key(r.path)),
                h,
            )
        })
        .collect();
    images.sort_unstable();
    let by_path: HashMap<[u8; 32], usize> = images
        .iter()
        .enumerate()
        .map(|(i, &(_, h))| (h, i))
        .collect();
    let ends = |ci: usize| [candidates[ci].hash_a, candidates[ci].hash_b].map(|h| by_path[&h]);
    let mut links: Vec<(usize, usize)> = thumb_indices
        .iter()
        .flat_map(|&ci| {
            let [a, b] = ends(ci);
            [(a, b), (b, a)]
        })
        .collect();
    links.sort_unstable();

    let mut number = vec![None; images.len()];
    let mut walk = Vec::with_capacity(images.len());
    for start in 0..images.len() {
        if number[start].is_some() {
            continue;
        }
        let mut next = walk.len();
        number[start] = Some(next);
        walk.push(start);
        while let Some(&image) = walk.get(next) {
            next += 1;
            let from = links.partition_point(|l| l.0 < image);
            for &(_, other) in links[from..].iter().take_while(|l| l.0 == image) {
                if number[other].is_none() {
                    number[other] = Some(walk.len());
                    walk.push(other);
                }
            }
        }
    }
    thumb_indices.sort_by_cached_key(|&ci| {
        let [a, b] = ends(ci).map(|i| number[i]);
        (a.max(b), a.min(b))
    });
}
