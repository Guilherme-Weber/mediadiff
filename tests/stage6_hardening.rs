//! Stage 6 hardening & integration tests:
//! - Real-filesystem end-to-end pipeline: `engine::run` -> `ReviewSession` save/reload ->
//!   Folder A x Folder B downgrade detection -> `actions::plan_actions` + `execute_plan`
//!   (collision suffixing, durable manifest, BLAKE3 survivor verification) -> `undo_manifest`
//!   (exact restore, empty folder cleanup, non-overwrite guard).
//! - Real NTFS hard-link collapsing and "one physical copy survives" invariant on disk.
//! - Expanded `proptest` properties for manifests, multi-group hard-link action planning,
//!   grouping with `same_pixels` equivalence classes, untrusted image decoding, and comparer/zoom.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use proptest::prelude::*;

use mediadiff::actions::{
    self, ActionBackend, ActionError, ActionKind, RealActionBackend, VolumeQuota,
};
use mediadiff::cache::Cache;
use mediadiff::comparer::{self, ZoomState};
use mediadiff::decode::{self, RgbaImage};
use mediadiff::engine::{self, EngineOptions, Progress, Stage3Options, Stage4Options};
use mediadiff::exact::Copy as PhysicalCopy;
use mediadiff::features::{GreenAttrs, ImageFeatures, SamePixelsGroup, SamePixelsMember};
use mediadiff::format::Kind;
use mediadiff::groups::{
    self, ContentMeta, GreenGroup, GreenGroupKind, GreenMember, GreenRelation,
};
use mediadiff::paths::path_key;
use mediadiff::read::ReadOptions;
use mediadiff::scan::RealFs;
use mediadiff::session::{self, AutoSelectRule, ReviewSession, StoredGreenGroup};
use mediadiff::verify::{self, CropMode, PairClass, PairVerdict, VerifyOptions};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("mediadiff-s6-{tag}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        #[expect(
            clippy::disallowed_methods,
            reason = "test fixture cleanup of its own temp folder"
        )]
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn write_new_file(path: &Path, data: &[u8]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    f.write_all(data).unwrap();
    f.sync_all().unwrap();
}

fn make_textured_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (128.0 + (x as f32 * 0.17).sin() * 70.0 + (y as f32 * 0.11).cos() * 40.0)
                .clamp(0.0, 255.0) as u8;
            let g = (110.0 + ((x * 5 + y * 3) % 100) as f32).clamp(0.0, 255.0) as u8;
            let b =
                (90.0 + (x as f32 * 0.09 + y as f32 * 0.13).cos() * 60.0).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    rgba
}

fn encode_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(rgba).unwrap();
    out
}

fn encode_bmp(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let img = image::RgbImage::from_raw(w, h, rgb).unwrap();
    let mut cur = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut cur, image::ImageFormat::Bmp)
        .unwrap();
    cur.into_inner()
}

fn encode_jpeg_q95(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let mut cur = Cursor::new(Vec::new());
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut cur, 95);
    enc.encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
        .unwrap();
    cur.into_inner()
}

#[test]
fn real_disk_scan_session_folder_preview_move_collision_and_undo() {
    let tmp = TempDir::new("e2e");
    let lib = tmp.path.join("lib");
    let folder_a = lib.join("A_master");
    let folder_b = lib.join("B_export");
    let moved_dir = tmp.path.join("moved");
    let manifests_dir = tmp.path.join("manifests");
    let cache_path = tmp.path.join("cache.sqlite");
    let session_path = tmp.path.join("session.sqlite");

    let (w, h) = (128u32, 96u32);
    let base = make_textured_rgba(w, h);
    let mut edited = base.clone();
    for y in 80..90usize {
        for x in 110..120usize {
            let off = (y * w as usize + x) * 4;
            edited[off] = 250;
            edited[off + 1] = 15;
            edited[off + 2] = 15;
        }
    }

    let png_bytes = encode_png(w, h, &base);
    let bmp_bytes = encode_bmp(w, h, &base);
    let jpg_bytes = encode_jpeg_q95(w, h, &base);
    let edit_bytes = encode_png(w, h, &edited);

    let p_master_png = folder_a.join("hero.png");
    let p_exact_copy = folder_b.join("hero_copy.png");
    let p_same_bmp = folder_b.join("hero_same.bmp");
    let p_reenc_jpg = folder_b.join("hero_q95.jpg");
    let p_edited = folder_b.join("hero_edited.png");

    write_new_file(&p_master_png, &png_bytes);
    write_new_file(&p_exact_copy, &png_bytes);
    write_new_file(&p_same_bmp, &bmp_bytes);
    write_new_file(&p_reenc_jpg, &jpg_bytes);
    write_new_file(&p_edited, &edit_bytes);

    // 1. Run full Stage 1–4 scan on disk.
    let mut cache = Cache::open(&cache_path).unwrap();
    let roots = [lib];
    let cancel = AtomicBool::new(false);
    let progress = Progress::default();
    let opts = EngineOptions {
        roots: &roots,
        exclude: &[],
        read: ReadOptions {
            threads: 2,
            ..ReadOptions::default()
        },
        decode: true,
        decode_threads: 2,
        stage3: Some(Stage3Options::default()),
        stage4: Some(Stage4Options {
            verify: VerifyOptions {
                crop_mode: CropMode::Off,
                ..VerifyOptions::default()
            },
        }),
        batch: 100,
        cancel: &cancel,
        progress: &progress,
    };
    let report = engine::run(&RealFs, &mut cache, &opts, |_, _| {}).unwrap();
    assert!(!report.cancelled);
    assert_eq!(report.green_groups.len(), 1);
    // Edited image must NEVER enter any green group and MUST surface as a yellow alert.
    assert!(
        report.green_groups[0]
            .members
            .iter()
            .all(|m| m.copies.iter().all(|c| c.paths[0] != p_edited))
    );
    assert!(!report.yellow_alerts.is_empty());

    // 2. Save into SQLite ReviewSession and reload from scratch.
    {
        let mut sess = ReviewSession::open(&session_path).unwrap();
        sess.save_scan(&roots, &report).unwrap();
    }
    let mut sess = ReviewSession::open(&session_path).unwrap();
    assert_eq!(sess.roots().unwrap(), roots);
    let reloaded_greens: Vec<GreenGroup> = sess
        .green_groups()
        .unwrap()
        .iter()
        .map(StoredGreenGroup::to_green_group)
        .collect();
    assert_eq!(reloaded_greens.len(), 1);
    assert_eq!(
        sess.yellow_alerts().unwrap().len(),
        report.yellow_alerts.len()
    );

    // 3. Folder A x Folder B preview: keeping B (when A has lossless master) vs keeping A.
    let pairs = session::folder_pair_summaries(&reloaded_greens);
    assert_eq!(pairs.len(), 1);
    let prev_keep_a = session::preview_folder_rule(&reloaded_greens, &folder_a, &folder_b);
    assert_eq!(prev_keep_a.items.len(), 1);
    assert!(prev_keep_a.total_discard_files >= 2);

    // 4. Auto-select best quality, save decisions, pre-create a collision file in `moved_dir`,
    //    then execute safe MoveTo with durable manifest.
    let auto_rows = session::auto_select(&reloaded_greens, &AutoSelectRule::KeepBestQuality);
    sess.set_decisions_batch(&auto_rows).unwrap();
    let discards = sess.discard_path_keys().unwrap();
    assert!(!discards.is_empty());

    let collision_file = moved_dir.join("B_export").join("hero_copy.png");
    write_new_file(&collision_file, b"unrelated-existing-file");

    let plan = actions::plan_actions(
        &reloaded_greens,
        &discards,
        &roots,
        ActionKind::MoveTo {
            dest_root: moved_dir,
        },
    )
    .unwrap();
    let exec = actions::execute_plan(&RealActionBackend, &plan, Some(&manifests_dir)).unwrap();
    sess.record_batch(&exec).unwrap();
    assert!(exec.summary.applied >= 2);
    assert_eq!(exec.summary.failed, 0);
    assert_eq!(exec.summary.aborted_survivor, 0);
    // Pre-existing file at collision path must NEVER be overwritten.
    assert_eq!(
        std::fs::read(&collision_file).unwrap(),
        b"unrelated-existing-file"
    );
    // Edited image (Yellow alert) was untouched.
    assert_eq!(std::fs::read(&p_edited).unwrap(), edit_bytes);

    // 5. Undo from persisted manifest on disk and verify byte-for-byte restoration.
    let manifest_path = exec.manifest_path.expect("manifest must be written");
    let loaded_manifest = actions::read_manifest(&manifest_path).unwrap();
    let undo = actions::undo_manifest(&RealActionBackend, &loaded_manifest);
    assert_eq!(undo.restored, exec.summary.applied);
    assert_eq!(undo.failed, 0);
    assert_eq!(undo.skipped_destination_exists, 0);
    assert_eq!(std::fs::read(&p_master_png).unwrap(), png_bytes);
    assert_eq!(std::fs::read(&p_exact_copy).unwrap(), png_bytes);
    assert_eq!(std::fs::read(&p_same_bmp).unwrap(), bmp_bytes);
    assert_eq!(std::fs::read(&p_reenc_jpg).unwrap(), jpg_bytes);
    assert_eq!(
        std::fs::read(&collision_file).unwrap(),
        b"unrelated-existing-file"
    );
    sess.mark_batch_undone(&loaded_manifest.batch_id).unwrap();
    assert!(sess.batches().unwrap()[0].undone);
}

#[test]
fn real_ntfs_hard_link_survival_and_action_safety() {
    let tmp = TempDir::new("hardlink");
    let lib = tmp.path.join("lib");
    let moved_dir = tmp.path.join("moved");
    let cache_path = tmp.path.join("cache.sqlite");

    let (w, h) = (32u32, 32u32);
    let png_bytes = encode_png(w, h, &make_textured_rgba(w, h));
    let p_a = lib.join("a.png");
    let p_a_link = lib.join("a_link.png");
    let p_b = lib.join("b.png");

    write_new_file(&p_a, &png_bytes);
    std::fs::hard_link(&p_a, &p_a_link).unwrap();
    write_new_file(&p_b, &png_bytes);

    let mut cache = Cache::open(&cache_path).unwrap();
    let roots = [lib];
    let cancel = AtomicBool::new(false);
    let progress = Progress::default();
    let opts = EngineOptions {
        roots: &roots,
        exclude: &[],
        read: ReadOptions {
            threads: 2,
            ..ReadOptions::default()
        },
        decode: true,
        decode_threads: 2,
        stage3: Some(Stage3Options::default()),
        stage4: Some(Stage4Options::default()),
        batch: 100,
        cancel: &cancel,
        progress: &progress,
    };
    let report = engine::run(&RealFs, &mut cache, &opts, |_, _| {}).unwrap();
    assert_eq!(report.grouping.hard_links.len(), 1);
    assert_eq!(report.green_groups.len(), 1);
    assert_eq!(report.green_groups[0].physical_copies(), 2);

    // Marking one link of physical copy A plus physical copy B would leave 0 physical survivors!
    let all_discard: HashSet<String> = [path_key(&p_a_link), path_key(&p_b)].into();
    let err = actions::plan_actions(
        &report.green_groups,
        &all_discard,
        &roots,
        ActionKind::MoveTo {
            dest_root: moved_dir.clone(),
        },
    )
    .unwrap_err();
    assert!(matches!(err, ActionError::NoSurvivor { .. }));

    // Discarding only physical copy B succeeds; both hard links of physical copy A survive intact.
    let only_b: HashSet<String> = [path_key(&p_b)].into();
    let plan = actions::plan_actions(
        &report.green_groups,
        &only_b,
        &roots,
        ActionKind::MoveTo {
            dest_root: moved_dir,
        },
    )
    .unwrap();
    let out = actions::execute_plan(&RealActionBackend, &plan, None).unwrap();
    assert_eq!(out.summary.applied, 1);
    assert!(!p_b.try_exists().unwrap());
    assert_eq!(std::fs::read(&p_a).unwrap(), png_bytes);
    assert_eq!(std::fs::read(&p_a_link).unwrap(), png_bytes);

    let undo = actions::undo_manifest(&RealActionBackend, &out.manifest);
    assert_eq!(undo.restored, 1);
    assert_eq!(std::fs::read(&p_b).unwrap(), png_bytes);
}

// ---- Expanded Stage 6 proptests ------------------------------------------------------------

#[derive(Default)]
struct InMemBackend {
    files: std::sync::Mutex<HashMap<String, Vec<u8>>>,
}

impl InMemBackend {
    fn put(&self, p: &Path, data: &[u8]) {
        self.files
            .lock()
            .unwrap()
            .insert(path_key(p), data.to_vec());
    }

    fn has(&self, p: &Path) -> bool {
        self.files.lock().unwrap().contains_key(&path_key(p))
    }
}

impl ActionBackend for InMemBackend {
    fn recycle_bin_quota(&self, _path: &Path) -> std::io::Result<VolumeQuota> {
        Ok(VolumeQuota {
            supported: true,
            available_bytes: u64::MAX,
        })
    }

    fn verify_file_hash(&self, path: &Path) -> std::io::Result<Option<(u64, [u8; 32])>> {
        let g = self.files.lock().unwrap();
        Ok(g.get(&path_key(path))
            .map(|b| (b.len() as u64, *blake3::hash(b).as_bytes())))
    }

    fn send_to_recycle_bin(&self, path: &Path) -> std::io::Result<()> {
        let mut g = self.files.lock().unwrap();
        if g.remove(&path_key(path)).is_some() {
            Ok(())
        } else {
            Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"))
        }
    }

    fn move_safe(
        &self,
        src: &Path,
        desired_dst: &Path,
        expected_hash: &[u8; 32],
    ) -> std::io::Result<PathBuf> {
        let mut g = self.files.lock().unwrap();
        let sk = path_key(src);
        let data = g
            .get(&sk)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "missing"))?
            .clone();
        if *blake3::hash(&data).as_bytes() != *expected_hash {
            return Err(std::io::Error::other("hash mismatch"));
        }
        for s in 0..1000u32 {
            let cand = actions::with_collision_suffix(desired_dst, s);
            let ck = path_key(&cand);
            if let std::collections::hash_map::Entry::Vacant(e) = g.entry(ck) {
                e.insert(data);
                g.remove(&sk);
                return Ok(cand);
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "collision",
        ))
    }

    fn restore_exact(
        &self,
        dst: &Path,
        src: &Path,
        expected_hash: &[u8; 32],
    ) -> std::io::Result<bool> {
        let mut g = self.files.lock().unwrap();
        let sk = path_key(src);
        if g.contains_key(&sk) {
            return Ok(false);
        }
        let dk = path_key(dst);
        let data = g
            .get(&dk)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "missing"))?
            .clone();
        if *blake3::hash(&data).as_bytes() != *expected_hash {
            return Err(std::io::Error::other("hash mismatch"));
        }
        g.insert(sk, data);
        g.remove(&dk);
        Ok(true)
    }

    fn remove_empty_parents(&self, _start_dir: &Path, _stop_at: &Path) {}
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn manifest_bytes_parser_never_panics(data in proptest::collection::vec(any::<u8>(), 0..2048)) {
        let _ = actions::parse_manifest_bytes(&data);
    }

    /// Multi-group + hard-link survivor invariant: across 1..5 groups with 2..5 physical copies
    /// each (and 1..3 hard-link paths per physical copy), either `plan_actions` rejects the whole
    /// batch with `NoSurvivor` before touching ANY file, or execution preserves >= 1 physical copy
    /// in EVERY group.
    #[test]
    fn multi_group_hard_link_survivor_invariant(
        group_specs in proptest::collection::vec(
            proptest::collection::vec(1usize..=3, 2..=5),
            1..=4
        ),
        discard_seed in any::<u64>(),
    ) {
        let backend = InMemBackend::default();
        let mut groups = Vec::new();
        let mut discard = HashSet::new();
        let mut expected_fail = false;
        let mut bit_idx = 0u32;

        for (gi, copy_link_counts) in group_specs.iter().enumerate() {
            let gid = (gi + 1) as u64;
            let mut members = Vec::new();
            let mut surviving_phys = 0usize;

            for (ci, &links) in copy_link_counts.iter().enumerate() {
                let payload = vec![(gi * 17 + ci + 1) as u8; 24 + ci];
                let h = *blake3::hash(&payload).as_bytes();
                let mut paths = Vec::new();
                let mut any_marked = false;
                for li in 0..links {
                    let p = PathBuf::from(format!(r"F:\lib\g{gi}\c{ci}_l{li}.png"));
                    backend.put(&p, &payload);
                    if ((discard_seed >> (bit_idx % 64)) & 1) == 1 {
                        discard.insert(path_key(&p));
                        any_marked = true;
                    }
                    bit_idx = bit_idx.wrapping_add(1);
                    paths.push(p);
                }
                if !any_marked {
                    surviving_phys += 1;
                }
                members.push(GreenMember {
                    content_hash: h,
                    kind: Kind::Png,
                    width: 64,
                    height: 64,
                    attrs: GreenAttrs::default(),
                    relation: if ci == 0 {
                        GreenRelation::Reference
                    } else {
                        GreenRelation::Reencoded
                    },
                    copies: vec![PhysicalCopy {
                        paths,
                        size: payload.len() as u64,
                        file_key: None,
                    }],
                    frame: None,
                    sscd_cosine: None,
                });
            }
            if surviving_phys == 0 {
                expected_fail = true;
            }
            groups.push(GreenGroup {
                id: gid,
                kind: GreenGroupKind::Reencoded,
                members,
            });
        }

        let roots = [PathBuf::from(r"F:\lib")];
        let plan_res = actions::plan_actions(&groups, &discard, &roots, ActionKind::RecycleBin);
        if expected_fail {
            let is_no_surv = matches!(plan_res, Err(ActionError::NoSurvivor { .. }));
            prop_assert!(is_no_surv, "expected NoSurvivor when any group loses all physical copies");
        } else {
            let plan = plan_res.unwrap();
            let _ = actions::execute_plan(&backend, &plan, None).unwrap();
            for g in &groups {
                let alive = g
                    .members
                    .iter()
                    .flat_map(|m| &m.copies)
                    .filter(|c| c.paths.iter().all(|p| backend.has(p)))
                    .count();
                prop_assert!(alive >= 1, "group {} lost all physical copies!", g.id);
            }
        }
    }

    /// Grouping with both `same_pixels` equivalence classes and `Reencoded`/`Yellow` verdicts:
    /// order-independent, disjoint green groups, no transitive chaining across equivalence classes,
    /// no intra-group yellow alerts.
    #[test]
    fn groups_with_same_pixels_equivalence_classes_preserve_invariants(
        n in 3usize..10,
        sp_links in proptest::collection::vec((0usize..10, 0usize..10), 0..4),
        edges in proptest::collection::vec((0usize..10, 0usize..10, 0u8..4), 0..20),
    ) {
        let mut contents = HashMap::new();
        for i in 0..n {
            let kind = if i % 2 == 0 { Kind::Png } else { Kind::Jpeg };
            contents.insert(
                [i as u8 + 1; 32],
                ContentMeta {
                    kind,
                    features: Some(ImageFeatures {
                        width: 100 + (i as u32) * 32,
                        height: 100 + (i as u32) * 24,
                        attrs: GreenAttrs::default(),
                        pixel_hash: Some([i as u8 + 1; 32]),
                        phash8: [[0; 4]; 8],
                        dhash8: [[0; 4]; 8],
                    }),
                    copies: vec![PhysicalCopy {
                        paths: vec![PathBuf::from(format!(r"F:\img_{i:02}.png"))],
                        size: 1000 + i as u64 * 100,
                        file_key: None,
                    }],
                },
            );
        }
        let mut same_pixels = Vec::new();
        for (idx, (u, v)) in sp_links.into_iter().enumerate() {
            let (u, v) = (u % n, v % n);
            if u == v {
                continue;
            }
            same_pixels.push(SamePixelsGroup {
                pixel_hash: [idx as u8 + 100; 32],
                width: 100,
                height: 100,
                members: vec![
                    SamePixelsMember {
                        content_hash: [u as u8 + 1; 32],
                        representative: PathBuf::from(format!(r"F:\img_{u:02}.png")),
                    },
                    SamePixelsMember {
                        content_hash: [v as u8 + 1; 32],
                        representative: PathBuf::from(format!(r"F:\img_{v:02}.png")),
                    },
                ],
            });
        }
        let mut verdicts = Vec::new();
        let mut seen = HashSet::new();
        for (u, v, k) in edges {
            let (u, v) = (u % n, v % n);
            if u == v {
                continue;
            }
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            if !seen.insert((lo, hi)) {
                continue;
            }
            let class = match k {
                0 => PairClass::Reencoded,
                1 => PairClass::Edited,
                2 => PairClass::Similar,
                _ => PairClass::Different,
            };
            verdicts.push(PairVerdict {
                hash_a: [lo as u8 + 1; 32],
                hash_b: [hi as u8 + 1; 32],
                rep_a: Arc::from(Path::new(&format!(r"F:\img_{lo:02}.png"))),
                rep_b: Arc::from(Path::new(&format!(r"F:\img_{hi:02}.png"))),
                class,
                certainty: class.certainty(),
                blocking_attrs: Vec::new(),
                orient: 0,
                ar_log: 0.0,
                tiny: false,
                sscd_cosine: Some(0.9),
                sscd_csls: Some(0.7),
                phash_best8: 4,
                frame: None,
                crop: None,
                geom: None,
                reasons: Vec::new(),
            });
        }

        let out1 = groups::build_groups(&contents, &same_pixels, &verdicts);
        let rev_v: Vec<PairVerdict> = verdicts.into_iter().rev().collect();
        let rev_sp: Vec<SamePixelsGroup> = same_pixels.into_iter().rev().collect();
        let out2 = groups::build_groups(&contents, &rev_sp, &rev_v);
        prop_assert_eq!(&out1.green_groups, &out2.green_groups);
        prop_assert_eq!(&out1.yellow_alerts, &out2.yellow_alerts);

        let mut h2g: HashMap<[u8; 32], u64> = HashMap::new();
        for g in &out1.green_groups {
            for m in &g.members {
                prop_assert!(h2g.insert(m.content_hash, g.id).is_none());
            }
        }
        for y in &out1.yellow_alerts {
            if let (Some(&ga), Some(&gb)) = (h2g.get(&y.hash_a), h2g.get(&y.hash_b)) {
                prop_assert_ne!(ga, gb);
            }
        }
    }

    #[test]
    fn comparer_and_verify_primitives_never_panic_on_weird_buffers(
        w in 0u32..24,
        h in 0u32..24,
        len in 0usize..256,
        orient in 0u8..16,
        zoom in 0.25f32..10.0f32,
        cx in -0.5f32..1.5f32,
        cy in -0.5f32..1.5f32,
    ) {
        let img = RgbaImage {
            width: w,
            height: h,
            rgba: vec![128u8; len],
        };
        let _ = verify::orient_rgba(&img, orient);
        let _ = verify::box_resize_rgba(&img, w.max(1), h.max(1), true);
        let z = ZoomState {
            zoom: zoom.clamp(1.0, 8.0),
            center_x: cx.clamp(0.0, 1.0),
            center_y: cy.clamp(0.0, 1.0),
        };
        // Must never panic even on truncated/malformed buffers.
        let _ = z.slice_viewport(&img);
        let _ = comparer::diff_heatmap(&img, &img, orient);
        let _ = comparer::draw_crop_box(
            &img,
            &verify::CropMatch {
                ncc: 0.95,
                cover: 0.5,
                cell_err: 0.01,
                cell_bias: 0.001,
                a_is_larger: true,
                bbox: (0, 0, w, h),
            },
        );
        let full = RgbaImage {
            width: w,
            height: h,
            rgba: vec![90u8; (w as usize) * (h as usize) * 4],
        };
        let _ = z.slice_viewport(&full);
        if w > 0 && h > 0 {
            let _ = comparer::diff_heatmap(&full, &full, orient);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Untrusted random bytes must never panic any image decoder.
    #[test]
    fn decode_image_never_panics_on_untrusted_bytes(
        data in proptest::collection::vec(any::<u8>(), 0..512),
    ) {
        for kind in [
            Kind::Jpeg,
            Kind::Png,
            Kind::Gif,
            Kind::WebP,
            Kind::Bmp,
            Kind::Tiff,
            Kind::Ico,
        ] {
            let _ = decode::decode_image(kind, &data);
        }
    }
}
