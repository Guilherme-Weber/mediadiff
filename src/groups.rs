//! Stage 4 deterministic, non-chaining duplicate groups and separate yellow review alerts
//! (v2 plan, step 11).
//!
//! Guarantees:
//! 1. **Exact & same-pixels equivalence classes:** identical bytes and identical native pixels
//!    (with green-compatible attributes) are true equivalence relations and merge first.
//! 2. **Quality-ordered non-chaining green stars:** equivalence-class representatives are sorted
//!    deterministically by descending quality (higher resolution -> higher fidelity attributes ->
//!    lossless format -> larger file -> lowest path key -> content hash). The best unassigned
//!    representative anchors a [`GreenGroup`] and pulls in only unassigned representatives with a
//!    **direct** verified `Green` (`Reencoded`/`SamePixels`) edge to that anchor — never chaining
//!    transitively (`A ~ B, B ~ C` without `A ~ C` never puts `C` in `A`'s group).
//! 3. **Zero silent loss on unmerged green edges:** if a direct green edge connects two
//!    representatives that ended up in different green groups (because chaining was prevented),
//!    that pair is emitted as a [`YellowAlert`] (`from_unmerged_green = true`) for human review.
//! 4. **Separate yellow alerts:** `Edited` and `Similar` verdicts never enter any [`GreenGroup`]
//!    and never participate in bulk green actions.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use crate::exact::{Copy, Grouping};
use crate::features::{GreenAttrs, GreenBlock, ImageFeatures, SamePixelsGroup};
use crate::format::Kind;
use crate::paths::path_key;
use crate::verify::{Certainty, CropMatch, FrameMetrics, GeomMatch, PairClass, PairVerdict};

/// Metadata of one distinct content hash needed for quality ranking and group construction.
#[derive(Debug, Clone)]
pub struct ContentMeta {
    pub kind: Kind,
    pub features: Option<ImageFeatures>,
    /// All physical copies of this content hash (hard links collapsed into each [`Copy`]).
    pub copies: Vec<Copy>,
}

/// Lossless/format fidelity tier used in quality ranking (higher is better).
#[must_use]
pub const fn format_quality_tier(kind: Kind) -> u8 {
    match kind {
        Kind::Png | Kind::Bmp | Kind::Tiff => 2,
        Kind::WebP | Kind::Avif | Kind::Heif | Kind::JpegXl | Kind::Jpeg2000 => 1,
        _ => 0,
    }
}

/// Total-order quality key for selecting the kept reference copy (larger tuple = higher quality).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct QualityKey {
    pixels: u64,
    hdr: bool,
    high_bit_depth: bool,
    alpha_used: bool,
    lossless_tier: u8,
    max_copy_size: u64,
    /// Tie-breakers: lower path key and lower hash win (`Reverse` makes smaller compare greater).
    rep_path_key: Reverse<String>,
    content_hash: Reverse<[u8; 32]>,
}

fn quality_key(hash: [u8; 32], meta: &ContentMeta) -> QualityKey {
    let (pixels, attrs) = match &meta.features {
        Some(f) => (u64::from(f.width) * u64::from(f.height), f.attrs),
        None => (0, GreenAttrs::default()),
    };
    let max_copy_size = meta.copies.iter().map(|c| c.size).max().unwrap_or(0);
    let rep_path = meta
        .copies
        .first()
        .and_then(|c| c.paths.first())
        .map_or_else(String::new, |p| path_key(p));
    QualityKey {
        pixels,
        hdr: attrs.hdr,
        high_bit_depth: attrs.high_bit_depth,
        alpha_used: attrs.alpha_used,
        lossless_tier: format_quality_tier(meta.kind),
        max_copy_size,
        rep_path_key: Reverse(rep_path),
        content_hash: Reverse(hash),
    }
}

/// Relationship of a [`GreenMember`] to its group's reference (`members[0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GreenRelation {
    /// Highest-quality content chosen as the kept anchor of the group.
    Reference,
    /// Byte-identical copies (represented within the same `content_hash` when `copies.len() > 1`).
    Exact,
    /// Identical native premultiplied RGBA pixels and green-compatible attributes.
    SamePixels,
    /// Visually identical re-encode or downscale confirmed by Oklab worst-cell verification.
    Reencoded,
}

impl GreenRelation {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Exact => "exact",
            Self::SamePixels => "same_pixels",
            Self::Reencoded => "reencoded",
        }
    }
}

/// Highest relation tier present in a [`GreenGroup`] (for UI badges and filtering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GreenGroupKind {
    Exact,
    SamePixels,
    Reencoded,
}

impl GreenGroupKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::SamePixels => "same_pixels",
            Self::Reencoded => "reencoded",
        }
    }
}

/// One distinct content hash belonging to a [`GreenGroup`].
#[derive(Debug, Clone, PartialEq)]
pub struct GreenMember {
    pub content_hash: [u8; 32],
    pub kind: Kind,
    pub width: u32,
    pub height: u32,
    pub attrs: GreenAttrs,
    pub relation: GreenRelation,
    /// Physical copies of this content (hard links collapsed inside each [`Copy`]).
    pub copies: Vec<Copy>,
    /// Verification metrics relative to the group reference (present for `Reencoded` members).
    pub frame: Option<FrameMetrics>,
    pub sscd_cosine: Option<f32>,
}

/// One deterministic, non-chaining green duplicate group (`>= 2` physical copies).
/// `members[0]` is always the highest-quality reference copy to keep.
#[derive(Debug, Clone, PartialEq)]
pub struct GreenGroup {
    pub id: u64,
    pub kind: GreenGroupKind,
    pub members: Vec<GreenMember>,
}

impl GreenGroup {
    /// Total number of physical files across all members of this group.
    #[must_use]
    pub fn physical_copies(&self) -> u64 {
        self.members.iter().map(|m| m.copies.len() as u64).sum()
    }

    /// Number of redundant physical copies beyond the single kept reference copy.
    #[must_use]
    pub fn extra_copies(&self) -> u64 {
        self.physical_copies().saturating_sub(1)
    }

    /// Reclaimable bytes if keeping only the single reference physical copy (`members[0].copies[0]`).
    #[must_use]
    pub fn extra_bytes(&self) -> u64 {
        let mut total = 0u64;
        for (mi, m) in self.members.iter().enumerate() {
            let skip = usize::from(mi == 0);
            for c in m.copies.iter().skip(skip) {
                total = total.saturating_add(c.size);
            }
        }
        total
    }
}

/// One separate yellow review alert (edited, similar, or unmerged non-chained green edge).
/// Yellow alerts never merge into [`GreenGroup`]s and never enter bulk green actions.
#[derive(Debug, Clone, PartialEq)]
pub struct YellowAlert {
    pub id: u64,
    pub class: PairClass,
    pub hash_a: [u8; 32],
    pub hash_b: [u8; 32],
    pub rep_a: Arc<Path>,
    pub rep_b: Arc<Path>,
    pub orient: u8,
    pub blocking_attrs: Vec<GreenBlock>,
    pub sscd_cosine: Option<f32>,
    pub sscd_csls: Option<f32>,
    pub phash_best8: u32,
    pub frame: Option<FrameMetrics>,
    pub crop: Option<CropMatch>,
    pub geom: Option<GeomMatch>,
    pub reasons: Vec<String>,
    /// True when this alert originated from a direct green edge that was intentionally not
    /// chained across two separate green groups.
    pub from_unmerged_green: bool,
}

/// Summary counters produced by [`build_groups`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GroupStats {
    pub green_groups: u64,
    pub green_exact_groups: u64,
    pub green_same_pixels_groups: u64,
    pub green_reencoded_groups: u64,
    pub green_extra_copies: u64,
    pub green_extra_bytes: u64,
    pub yellow_alerts: u64,
    pub yellow_edited: u64,
    pub yellow_similar: u64,
    /// Alerts dropped by [`keep_review_sets`].
    pub yellow_omitted: u64,
}

/// Output of [`build_groups`].
#[derive(Debug, Default)]
pub struct GroupOutcome {
    pub green_groups: Vec<GreenGroup>,
    pub yellow_alerts: Vec<YellowAlert>,
    pub stats: GroupStats,
}

/// Simple deterministic disjoint-set structure for exact + `same_pixels` equivalence classes.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[hi] = lo;
        }
    }
}

/// Builds deterministic, non-chaining [`GreenGroup`]s and separate [`YellowAlert`]s from Stage 1
/// exact copies, Stage 2 `same_pixels` groups, and Stage 4 verified [`PairVerdict`]s.
#[must_use]
pub fn build_groups(
    contents: &HashMap<[u8; 32], ContentMeta>,
    same_pixels: &[SamePixelsGroup],
    verdicts: &[PairVerdict],
) -> GroupOutcome {
    // 0. Canonical list of all distinct content hashes (sorted for full determinism).
    let mut all_hashes: Vec<[u8; 32]> = contents.keys().copied().collect();
    all_hashes.sort_unstable();
    let hash_to_idx: HashMap<[u8; 32], usize> = all_hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| (h, i))
        .collect();

    // 1. Exact + SamePixels equivalence classes via Union-Find.
    let mut uf = UnionFind::new(all_hashes.len());
    for sp in same_pixels {
        let Some(first) = sp
            .members
            .first()
            .and_then(|m| hash_to_idx.get(&m.content_hash))
        else {
            continue;
        };
        for m in sp.members.iter().skip(1) {
            if let Some(&idx) = hash_to_idx.get(&m.content_hash) {
                uf.union(*first, idx);
            }
        }
    }
    // Also merge any `SamePixels` discovered lazily via on-demand `native_pixel_hash` in Stage 4.
    for v in verdicts {
        if v.class == PairClass::SamePixels
            && let (Some(&ia), Some(&ib)) = (hash_to_idx.get(&v.hash_a), hash_to_idx.get(&v.hash_b))
        {
            uf.union(ia, ib);
        }
    }

    // Collect equivalence classes: root_idx -> Vec<[u8; 32]>.
    let mut classes_map: BTreeMap<usize, Vec<[u8; 32]>> = BTreeMap::new();
    for (i, &h) in all_hashes.iter().enumerate() {
        let r = uf.find(i);
        classes_map.entry(r).or_default().push(h);
    }

    struct EqClass {
        anchor_quality: QualityKey,
        members: Vec<[u8; 32]>,
    }

    let mut classes: Vec<EqClass> = Vec::with_capacity(classes_map.len());
    let mut hash_to_class: HashMap<[u8; 32], usize> = HashMap::with_capacity(all_hashes.len());

    for mut members in classes_map.into_values() {
        members.sort_by(|a, b| quality_key(*b, &contents[b]).cmp(&quality_key(*a, &contents[a])));
        let anchor = members[0];
        let anchor_quality = quality_key(anchor, &contents[&anchor]);
        classes.push(EqClass {
            anchor_quality,
            members,
        });
    }
    // Sort equivalence classes by descending anchor quality (strictly deterministic total order).
    classes.sort_by(|a, b| b.anchor_quality.cmp(&a.anchor_quality));
    for (ci, cls) in classes.iter().enumerate() {
        for &h in &cls.members {
            hash_to_class.insert(h, ci);
        }
    }

    // 2. Index direct verified `Reencoded` (Green) edges between equivalence classes.
    //    Keep best edge (lowest `cell_err`, highest `sscd_cosine`) if multiple edges connect two classes.
    let mut green_edges: HashMap<(usize, usize), &PairVerdict> = HashMap::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); classes.len()];
    for v in verdicts {
        if v.class != PairClass::Reencoded {
            continue;
        }
        let (Some(&ca), Some(&cb)) = (hash_to_class.get(&v.hash_a), hash_to_class.get(&v.hash_b))
        else {
            continue;
        };
        if ca == cb {
            continue;
        }
        let key = if ca < cb { (ca, cb) } else { (cb, ca) };
        let replace = match green_edges.get(&key) {
            None => true,
            Some(prev) => better_green_edge(v, prev),
        };
        if replace {
            if !green_edges.contains_key(&key) {
                adj[ca].push(cb);
                adj[cb].push(ca);
            }
            green_edges.insert(key, v);
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    // 3. Non-chaining greedy star formation in descending quality order.
    let mut assigned_group: Vec<Option<usize>> = vec![None; classes.len()];
    let mut is_group_anchor: Vec<bool> = vec![false; classes.len()];
    let mut green_groups: Vec<GreenGroup> = Vec::new();
    let mut used_green_edges: HashSet<(usize, usize)> = HashSet::new();

    for ci in 0..classes.len() {
        if assigned_group[ci].is_some() {
            continue;
        }
        // Gather unassigned classes directly connected to anchor `ci` by a verified Green edge.
        let direct_nbrs: Vec<usize> = adj[ci]
            .iter()
            .copied()
            .filter(|&nb| assigned_group[nb].is_none())
            .collect();

        // Check total physical copies: emit a group if `>= 2` physical files exist.
        let mut phys_count: usize = classes[ci]
            .members
            .iter()
            .map(|h| contents[h].copies.len())
            .sum();
        for &nb in &direct_nbrs {
            phys_count += classes[nb]
                .members
                .iter()
                .map(|h| contents[h].copies.len())
                .sum::<usize>();
        }
        if phys_count < 2 {
            continue;
        }

        let gid = green_groups.len();
        assigned_group[ci] = Some(gid);
        is_group_anchor[ci] = true;
        for &nb in &direct_nbrs {
            assigned_group[nb] = Some(gid);
            let key = if ci < nb { (ci, nb) } else { (nb, ci) };
            used_green_edges.insert(key);
        }

        let mut members: Vec<GreenMember> = Vec::new();
        let mut has_same_pixels = false;
        let mut has_reencoded = false;

        // Anchor equivalence class: `members[0]` is `Reference`, siblings are `SamePixels`.
        for (mi, &h) in classes[ci].members.iter().enumerate() {
            let meta = &contents[&h];
            let (w, ht, attrs) = meta
                .features
                .as_ref()
                .map_or((0, 0, GreenAttrs::default()), |f| {
                    (f.width, f.height, f.attrs)
                });
            let relation = if mi == 0 {
                GreenRelation::Reference
            } else {
                has_same_pixels = true;
                GreenRelation::SamePixels
            };
            members.push(GreenMember {
                content_hash: h,
                kind: meta.kind,
                width: w,
                height: ht,
                attrs,
                relation,
                copies: meta.copies.clone(),
                frame: None,
                sscd_cosine: None,
            });
        }

        // Direct green neighbor classes (`Reencoded`).
        for nb in direct_nbrs {
            has_reencoded = true;
            let key = if ci < nb { (ci, nb) } else { (nb, ci) };
            let verdict = green_edges.get(&key).copied();
            for &h in &classes[nb].members {
                let meta = &contents[&h];
                let (w, ht, attrs) = meta
                    .features
                    .as_ref()
                    .map_or((0, 0, GreenAttrs::default()), |f| {
                        (f.width, f.height, f.attrs)
                    });
                members.push(GreenMember {
                    content_hash: h,
                    kind: meta.kind,
                    width: w,
                    height: ht,
                    attrs,
                    relation: GreenRelation::Reencoded,
                    copies: meta.copies.clone(),
                    frame: verdict.and_then(|v| v.frame),
                    sscd_cosine: verdict.and_then(|v| v.sscd_cosine),
                });
            }
        }

        let kind = if has_reencoded {
            GreenGroupKind::Reencoded
        } else if has_same_pixels {
            GreenGroupKind::SamePixels
        } else {
            GreenGroupKind::Exact
        };

        green_groups.push(GreenGroup {
            id: 0, // Assigned after deterministic sorting below.
            kind,
            members,
        });
    }

    // Sort green groups with highest-certainty tiers first (`Exact` -> `SamePixels` ->
    // `Reencoded`), then descending reclaimable bytes, extra copies, and anchor hash.
    sort_green_groups(&mut green_groups);
    for (i, g) in green_groups.iter_mut().enumerate() {
        g.id = (i + 1) as u64;
    }

    // 4. Separate yellow alerts (all `Yellow` verdicts between distinct groups/classes + any
    //    direct `Reencoded` edge intentionally not merged across two green groups to avoid
    //    transitive chaining). Deduplicated per `(GreenGroup | EqClass)` pair so two Reencoded
    //    copies already inside the same GreenGroup never emit duplicate Yellow alerts against
    //    the same third image; prefers the Green group's highest-quality anchor copy.
    type EntityId = (bool, usize);
    let mut yellow_by_entity_pair: BTreeMap<(EntityId, EntityId), (u8, YellowAlert)> =
        BTreeMap::new();

    for v in verdicts {
        let (Some(&ca), Some(&cb)) = (hash_to_class.get(&v.hash_a), hash_to_class.get(&v.hash_b))
        else {
            continue;
        };
        if ca == cb {
            continue;
        }
        let same_group = assigned_group[ca].is_some() && assigned_group[ca] == assigned_group[cb];
        if same_group {
            // Both endpoints are already inside the same GreenGroup; do not also emit a noisy
            // intra-group YellowAlert.
            continue;
        }
        let class_key = if ca < cb { (ca, cb) } else { (cb, ca) };
        let ea = match assigned_group[ca] {
            Some(g) => (true, g),
            None => (false, ca),
        };
        let eb = match assigned_group[cb] {
            Some(g) => (true, g),
            None => (false, cb),
        };
        let entity_key = if ea < eb { (ea, eb) } else { (eb, ea) };
        let anchor_score = u8::from(assigned_group[ca].is_none() || is_group_anchor[ca])
            + u8::from(assigned_group[cb].is_none() || is_group_anchor[cb]);
        let alert = if v.certainty == Certainty::Yellow {
            Some(YellowAlert {
                id: 0,
                class: v.class,
                hash_a: v.hash_a,
                hash_b: v.hash_b,
                rep_a: Arc::clone(&v.rep_a),
                rep_b: Arc::clone(&v.rep_b),
                orient: v.orient,
                blocking_attrs: v.blocking_attrs.clone(),
                sscd_cosine: v.sscd_cosine,
                sscd_csls: v.sscd_csls,
                phash_best8: v.phash_best8,
                frame: v.frame,
                crop: v.crop,
                geom: v.geom,
                reasons: v.reasons.clone(),
                from_unmerged_green: false,
            })
        } else if v.class == PairClass::Reencoded && !used_green_edges.contains(&class_key) {
            let mut reasons = v.reasons.clone();
            reasons.push("non_chained_green_link".into());
            Some(YellowAlert {
                id: 0,
                class: PairClass::Edited,
                hash_a: v.hash_a,
                hash_b: v.hash_b,
                rep_a: Arc::clone(&v.rep_a),
                rep_b: Arc::clone(&v.rep_b),
                orient: v.orient,
                blocking_attrs: v.blocking_attrs.clone(),
                sscd_cosine: v.sscd_cosine,
                sscd_csls: v.sscd_csls,
                phash_best8: v.phash_best8,
                frame: v.frame,
                crop: v.crop,
                geom: v.geom,
                reasons,
                from_unmerged_green: true,
            })
        } else {
            None
        };
        if let Some(cand) = alert {
            yellow_by_entity_pair
                .entry(entity_key)
                .and_modify(|(best_score, existing)| {
                    if anchor_score > *best_score
                        || (anchor_score == *best_score && better_yellow_alert(&cand, existing))
                    {
                        *best_score = anchor_score;
                        *existing = cand.clone();
                    }
                })
                .or_insert((anchor_score, cand));
        }
    }
    let mut yellow_alerts: Vec<YellowAlert> = yellow_by_entity_pair
        .into_values()
        .map(|(_, alert)| alert)
        .collect();

    // Deterministic sort of yellow alerts: Edited before Similar, then descending SSCD cosine.
    yellow_alerts.sort_by(|a, b| {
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
    for (i, y) in yellow_alerts.iter_mut().enumerate() {
        y.id = (i + 1) as u64;
    }

    let mut stats = GroupStats {
        green_groups: green_groups.len() as u64,
        ..GroupStats::default()
    };
    for g in &green_groups {
        match g.kind {
            GreenGroupKind::Exact => stats.green_exact_groups += 1,
            GreenGroupKind::SamePixels => stats.green_same_pixels_groups += 1,
            GreenGroupKind::Reencoded => stats.green_reencoded_groups += 1,
        }
        stats.green_extra_copies += g.extra_copies();
        stats.green_extra_bytes += g.extra_bytes();
    }
    stats.count_yellow(&yellow_alerts);

    GroupOutcome {
        green_groups,
        yellow_alerts,
        stats,
    }
}

impl GroupStats {
    fn count_yellow(&mut self, alerts: &[YellowAlert]) {
        self.yellow_alerts = alerts.len() as u64;
        self.yellow_similar = alerts
            .iter()
            .filter(|y| y.class == PairClass::Similar)
            .count() as u64;
        self.yellow_edited = self.yellow_alerts - self.yellow_similar;
    }
}

/// Drops the Variant and Similar alerts that a review does not need (ADR 0008). In a set of
/// near-equal images almost every pair is an alert. Kept, per queue:
/// - the pairs that make up the review sets of [`crate::sets::stars`];
/// - the strongest pair of every image.
///
/// Near-identical alerts, unmerged green links and pairs as close in pixels as a Green one (a rotated
/// copy, whose cosine is low) always stay. The rest only links two images that are both still on
/// review, and is counted in [`GroupStats::yellow_omitted`].
pub fn keep_review_sets(out: &mut GroupOutcome) {
    let alerts = &out.yellow_alerts;
    let mut keep: Vec<bool> = alerts
        .iter()
        .map(|y| {
            y.class == PairClass::NearIdentical
                || y.from_unmerged_green
                || y.frame
                    .is_some_and(|m| m.cell_err <= crate::verify::DEFAULT_GREEN_CELL_ERR)
        })
        .collect();
    for similar in [false, true] {
        let queue: Vec<usize> = (0..alerts.len())
            .filter(|&i| match alerts[i].class {
                PairClass::NearIdentical => false,
                class => (class == PairClass::Similar) == similar,
            })
            .collect();
        let ids = crate::sets::number(queue.iter().flat_map(|&i| {
            let y = &alerts[i];
            [(y.hash_a, &*y.rep_a), (y.hash_b, &*y.rep_b)]
        }));
        let pairs: Vec<(u32, u32)> = queue
            .iter()
            .map(|&i| (ids[&alerts[i].hash_a], ids[&alerts[i].hash_b]))
            .collect();
        for star in crate::sets::stars(ids.len(), &pairs, false) {
            for e in star.edges {
                keep[queue[e as usize]] = true;
            }
        }
        // Alerts are sorted strongest first.
        let mut has_best = vec![false; ids.len()];
        for (&i, &(a, b)) in queue.iter().zip(&pairs) {
            for v in [a, b] {
                keep[i] |= !std::mem::replace(&mut has_best[v as usize], true);
            }
        }
    }
    let before = out.yellow_alerts.len();
    let mut kept = keep.into_iter();
    out.yellow_alerts.retain(|_| kept.next() == Some(true));
    for (i, y) in out.yellow_alerts.iter_mut().enumerate() {
        y.id = (i + 1) as u64;
    }
    out.stats.yellow_omitted = (before - out.yellow_alerts.len()) as u64;
    out.stats.count_yellow(&out.yellow_alerts);
}

/// Sorts green groups in canonical review order: highest-certainty tier first
/// (`Exact` -> `SamePixels` -> `Reencoded`), then descending reclaimable bytes, extra copies,
/// and anchor hash. Preserves each group's existing `id`.
pub fn sort_green_groups(groups: &mut [GreenGroup]) {
    groups.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| b.extra_bytes().cmp(&a.extra_bytes()))
            .then_with(|| b.extra_copies().cmp(&a.extra_copies()))
            .then_with(|| {
                let ha = a.members.first().map(|m| m.content_hash);
                let hb = b.members.first().map(|m| m.content_hash);
                ha.cmp(&hb)
            })
    });
}

/// Deterministic total-order comparison for choosing the best direct green edge between two
/// equivalence classes (lower `cell_err` -> higher `sscd_cosine` -> lower canonical hashes).
fn better_green_edge(cand: &PairVerdict, prev: &PairVerdict) -> bool {
    let err_new = cand.frame.map_or(f32::INFINITY, |m| m.cell_err);
    let err_old = prev.frame.map_or(f32::INFINITY, |m| m.cell_err);
    let cos_new = cand.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
    let cos_old = prev.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
    err_new
        .total_cmp(&err_old)
        .then_with(|| cos_old.total_cmp(&cos_new))
        .then_with(|| cand.hash_a.cmp(&prev.hash_a))
        .then_with(|| cand.hash_b.cmp(&prev.hash_b))
        .is_lt()
}

/// Deterministic total-order comparison for deduplicating yellow alerts per class pair.
fn better_yellow_alert(cand: &YellowAlert, prev: &YellowAlert) -> bool {
    let cos_new = cand.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
    let cos_old = prev.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
    cand.class
        .cmp(&prev.class)
        .then_with(|| cos_old.total_cmp(&cos_new))
        .then_with(|| cand.phash_best8.cmp(&prev.phash_best8))
        .then_with(|| cand.hash_a.cmp(&prev.hash_a))
        .then_with(|| cand.hash_b.cmp(&prev.hash_b))
        .is_lt()
}

/// Helper to build the `ContentMeta` map from Stage 1 `Grouping` + Stage 2 features + file records.
#[must_use]
pub fn collect_content_meta(
    grouping: &Grouping,
    features: &HashMap<[u8; 32], &ImageFeatures>,
    kinds_by_hash: &HashMap<[u8; 32], Kind>,
    single_copy_sizes: &HashMap<[u8; 32], u64>,
) -> HashMap<[u8; 32], ContentMeta> {
    let mut out: HashMap<[u8; 32], ContentMeta> =
        HashMap::with_capacity(grouping.representatives.len());
    // Exact groups already hold deduplicated physical copies sorted by path key.
    for g in &grouping.groups {
        let kind = kinds_by_hash.get(&g.hash).copied().unwrap_or(Kind::Unknown);
        out.insert(
            g.hash,
            ContentMeta {
                kind,
                features: features.get(&g.hash).map(|f| (*f).clone()),
                copies: g.copies.clone(),
            },
        );
    }
    // Single-copy contents (including any single physical file with multiple hard links).
    let mut hl_by_rep: HashMap<String, &Copy> = HashMap::new();
    for c in &grouping.hard_links {
        if let Some(first) = c.paths.first() {
            hl_by_rep.insert(path_key(first), c);
        }
    }
    for (rep_path, hash) in &grouping.representatives {
        if out.contains_key(hash) {
            continue;
        }
        let kind = kinds_by_hash.get(hash).copied().unwrap_or(Kind::Unknown);
        let copy = hl_by_rep.get(&path_key(rep_path)).map_or_else(
            || Copy {
                paths: vec![rep_path.clone()],
                size: single_copy_sizes.get(hash).copied().unwrap_or(0),
                file_key: None,
            },
            |c| (*c).clone(),
        );
        out.insert(
            *hash,
            ContentMeta {
                kind,
                features: features.get(hash).map(|f| (*f).clone()),
                copies: vec![copy],
            },
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::path::PathBuf;

    fn meta(path: &str, size: u64, kind: Kind, w: u32, h: u32) -> ContentMeta {
        ContentMeta {
            kind,
            features: Some(ImageFeatures {
                width: w,
                height: h,
                attrs: GreenAttrs::default(),
                pixel_hash: None,
                phash8: [[0; 4]; 8],
                dhash8: [[0; 4]; 8],
            }),
            copies: vec![Copy {
                paths: vec![PathBuf::from(path)],
                size,
                file_key: None,
            }],
        }
    }

    fn verdict(a: u8, b: u8, pa: &str, pb: &str, class: PairClass) -> PairVerdict {
        PairVerdict {
            hash_a: [a; 32],
            hash_b: [b; 32],
            rep_a: Arc::from(Path::new(pa)),
            rep_b: Arc::from(Path::new(pb)),
            class,
            certainty: class.certainty(),
            blocking_attrs: Vec::new(),
            orient: 0,
            ar_log: 0.0,
            tiny: false,
            sscd_cosine: Some(0.95),
            sscd_csls: Some(0.8),
            phash_best8: 2,
            frame: Some(FrameMetrics {
                mean: 0.004,
                p99: 0.01,
                max: 0.02,
                cell_err: 0.008,
                cell_bias: 0.001,
                glob_bias: 0.0005,
                shift: (0, 0),
                tone_mean: 0.004,
                tone_p99: 0.01,
                tone_max: 0.02,
                tone_cell_err: 0.008,
                grad_cos: 0.99,
            }),
            crop: None,
            geom: None,
            reasons: vec![class.label().into()],
        }
    }

    #[test]
    fn no_transitive_chaining_and_highest_quality_anchors_green_group() {
        // A (4000x3000 PNG) ~green~ B (2000x1500 JPG) ~green~ C (1000x750 JPG),
        // but A and C are NOT directly verified green.
        let mut contents = HashMap::new();
        contents.insert([1; 32], meta(r"F:\a.png", 5_000_000, Kind::Png, 4000, 3000));
        contents.insert([2; 32], meta(r"F:\b.jpg", 800_000, Kind::Jpeg, 2000, 1500));
        contents.insert([3; 32], meta(r"F:\c.jpg", 200_000, Kind::Jpeg, 1000, 750));
        // D is an edited crop of A (Yellow): must NEVER enter A's green group.
        contents.insert(
            [4; 32],
            meta(r"F:\d_crop.jpg", 300_000, Kind::Jpeg, 1500, 1500),
        );

        let verdicts = vec![
            verdict(1, 2, r"F:\a.png", r"F:\b.jpg", PairClass::Reencoded),
            verdict(2, 3, r"F:\b.jpg", r"F:\c.jpg", PairClass::Reencoded),
            verdict(1, 4, r"F:\a.png", r"F:\d_crop.jpg", PairClass::Edited),
        ];

        let out = build_groups(&contents, &[], &verdicts);
        assert_eq!(out.green_groups.len(), 1);
        let g = &out.green_groups[0];
        assert_eq!(g.kind, GreenGroupKind::Reencoded);
        assert_eq!(g.members.len(), 2, "C must NOT chain into A's green group");
        assert_eq!(
            g.members[0].content_hash, [1; 32],
            "A (4000x3000 PNG) is reference"
        );
        assert_eq!(g.members[0].relation, GreenRelation::Reference);
        assert_eq!(g.members[1].content_hash, [2; 32]);
        assert_eq!(g.members[1].relation, GreenRelation::Reencoded);
        assert_eq!(g.extra_bytes(), 800_000);

        // Two yellow alerts: (A, D_crop) as Edited, plus the non-chained (B, C) link so C is not lost.
        assert_eq!(out.yellow_alerts.len(), 2);
        assert!(out.yellow_alerts.iter().any(|y| y.from_unmerged_green
            && ((y.hash_a == [2; 32] && y.hash_b == [3; 32])
                || (y.hash_a == [3; 32] && y.hash_b == [2; 32]))));
        assert!(out.yellow_alerts.iter().any(|y| !y.from_unmerged_green
            && y.class == PairClass::Edited
            && y.hash_a == [1; 32]
            && y.hash_b == [4; 32]));
    }

    #[test]
    fn yellow_verdict_between_members_of_same_green_group_is_suppressed() {
        let mut contents = HashMap::new();
        contents.insert([1; 32], meta(r"F:\a.png", 5_000, Kind::Png, 2000, 2000));
        contents.insert([2; 32], meta(r"F:\b.jpg", 2_000, Kind::Jpeg, 2000, 2000));
        contents.insert([3; 32], meta(r"F:\c.webp", 1_500, Kind::WebP, 2000, 2000));
        // A is green with B and C -> {A, B, C} all land in GreenGroup #1.
        // Direct (B, C) pair drifted slightly to Yellow: must NOT also create a YellowAlert.
        let verdicts = vec![
            verdict(1, 2, r"F:\a.png", r"F:\b.jpg", PairClass::Reencoded),
            verdict(1, 3, r"F:\a.png", r"F:\c.webp", PairClass::Reencoded),
            verdict(2, 3, r"F:\b.jpg", r"F:\c.webp", PairClass::Edited),
        ];
        let res = build_groups(&contents, &[], &verdicts);
        assert_eq!(res.green_groups.len(), 1);
        assert_eq!(res.green_groups[0].members.len(), 3);
        assert!(res.yellow_alerts.is_empty());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// Grouping is strictly deterministic under verdict permutation, never puts a copy in
        /// two green groups, and never chains non-adjacent re-encodes into one green group.
        #[test]
        fn grouping_invariants_and_order_independence(
            n in 2usize..12,
            edges in proptest::collection::vec((0usize..12, 0usize..12, 0u8..4), 0..24),
        ) {
            let mut contents = HashMap::new();
            for i in 0..n {
                let kind = if i % 2 == 0 { Kind::Png } else { Kind::Jpeg };
                let w = 100 + (i as u32) * 50;
                let h = 100 + (i as u32) * 40;
                contents.insert(
                    [i as u8 + 1; 32],
                    meta(&format!(r"F:\img_{i:02}.png"), 1000 + i as u64 * 100, kind, w, h),
                );
            }
            let mut verdicts = Vec::new();
            let mut direct_green: HashSet<(u8, u8)> = HashSet::new();
            let mut seen_pair: HashSet<(usize, usize)> = HashSet::new();
            for (u, v, kind_tag) in edges {
                let (u, v) = (u % n, v % n);
                if u == v {
                    continue;
                }
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                if !seen_pair.insert((lo, hi)) {
                    continue;
                }
                let class = match kind_tag {
                    0 => PairClass::Reencoded,
                    1 => PairClass::Edited,
                    2 => PairClass::Similar,
                    _ => PairClass::Different,
                };
                if class == PairClass::Reencoded {
                    direct_green.insert((lo as u8 + 1, hi as u8 + 1));
                    direct_green.insert((hi as u8 + 1, lo as u8 + 1));
                }
                verdicts.push(verdict(
                    lo as u8 + 1,
                    hi as u8 + 1,
                    &format!(r"F:\img_{lo:02}.png"),
                    &format!(r"F:\img_{hi:02}.png"),
                    class,
                ));
            }

            let out1 = build_groups(&contents, &[], &verdicts);
            let reversed: Vec<PairVerdict> = verdicts.into_iter().rev().collect();
            let out2 = build_groups(&contents, &[], &reversed);
            prop_assert_eq!(&out1.green_groups, &out2.green_groups);
            prop_assert_eq!(&out1.yellow_alerts, &out2.yellow_alerts);

            // Every content hash appears in at most one GreenGroup; every Reencoded member has a
            // direct green edge to the group's anchor (zero transitive chaining); no YellowAlert
            // connects two members already inside the same GreenGroup.
            let mut hash_to_gid: HashMap<[u8; 32], u64> = HashMap::new();
            for g in &out1.green_groups {
                prop_assert!(g.physical_copies() >= 2);
                let anchor = g.members[0].content_hash[0];
                for m in &g.members {
                    prop_assert!(hash_to_gid.insert(m.content_hash, g.id).is_none());
                    if m.relation == GreenRelation::Reencoded {
                        prop_assert!(direct_green.contains(&(anchor, m.content_hash[0])));
                    }
                }
            }
            for y in &out1.yellow_alerts {
                if let (Some(&ga), Some(&gb)) =
                    (hash_to_gid.get(&y.hash_a), hash_to_gid.get(&y.hash_b))
                {
                    prop_assert_ne!(ga, gb, "intra-group yellow alert emitted");
                }
            }
        }
    }

    #[test]
    fn green_group_members_do_not_emit_duplicate_yellow_alerts_against_same_third_image() {
        // A (2000x3000) and B (1200x1800) form one Reencoded GreenGroup anchored on A.
        // Both A and B have Yellow edges to C (another pose in the same room).
        // `build_groups` must emit only ONE YellowAlert against C, using anchor A.
        let mut contents = HashMap::new();
        contents.insert(
            [1; 32],
            meta(r"F:\lib\photo_a.jpg", 480_000, Kind::Jpeg, 2000, 3000),
        );
        contents.insert(
            [2; 32],
            meta(r"F:\lib\photo_a_small.jpg", 165_000, Kind::Jpeg, 1200, 1800),
        );
        contents.insert(
            [3; 32],
            meta(r"F:\lib\photo_b.jpg", 226_000, Kind::Jpeg, 2000, 3000),
        );
        let verdicts = vec![
            verdict(
                1,
                2,
                r"F:\lib\photo_a.jpg",
                r"F:\lib\photo_a_small.jpg",
                PairClass::Reencoded,
            ),
            verdict(
                2,
                3,
                r"F:\lib\photo_a_small.jpg",
                r"F:\lib\photo_b.jpg",
                PairClass::Variant,
            ),
            verdict(
                1,
                3,
                r"F:\lib\photo_a.jpg",
                r"F:\lib\photo_b.jpg",
                PairClass::Similar,
            ),
        ];
        let out = build_groups(&contents, &[], &verdicts);
        assert_eq!(out.green_groups.len(), 1);
        assert_eq!(out.yellow_alerts.len(), 1);
        assert_eq!(out.yellow_alerts[0].hash_a, [1; 32]);
        assert_eq!(out.yellow_alerts[0].hash_b, [3; 32]);
    }

    #[test]
    fn review_sets_keep_every_image_with_its_strongest_pair() {
        // 12 frames, every pair an alert, neighbors the strongest. Frames 3 and 9 also have nearly
        // the same pixels, with a low cosine, as a rotated copy has.
        let mut contents = HashMap::new();
        let path = |i: u8| format!(r"F:\lib\frame_{i:02}.png");
        for i in 1..=12u8 {
            contents.insert([i; 32], meta(&path(i), 1000, Kind::Png, 100, 100));
        }
        let mut verdicts = Vec::new();
        for a in 1..=12u8 {
            for b in a + 1..=12 {
                let mut v = verdict(a, b, &path(a), &path(b), PairClass::Variant);
                v.sscd_cosine = Some(1.0 - f32::from(b - a) / 100.0);
                if (a, b) == (3, 9) {
                    v.sscd_cosine = Some(0.5);
                } else if let Some(m) = &mut v.frame {
                    m.cell_err = 0.2;
                }
                verdicts.push(v);
            }
        }
        verdicts[5].class = PairClass::NearIdentical;
        let mut out = build_groups(&contents, &[], &verdicts);
        assert_eq!(out.yellow_alerts.len(), 66);
        keep_review_sets(&mut out);
        let n = out.yellow_alerts.len();
        assert!(n <= 1 + 1 + 11 + 12, "{n} alerts kept");
        assert_eq!(out.stats.yellow_omitted as usize, 66 - n);
        assert_eq!(out.stats.yellow_alerts as usize, n);
        assert!(
            out.yellow_alerts
                .iter()
                .any(|y| y.class == PairClass::NearIdentical)
        );
        assert!(out.yellow_alerts.iter().any(|y| y.sscd_cosine == Some(0.5)));
        for i in 1..=12u8 {
            assert!(
                out.yellow_alerts
                    .iter()
                    .any(|y| (y.hash_a == [i; 32] || y.hash_b == [i; 32])
                        && y.sscd_cosine == Some(0.99)),
                "frame {i} lost its strongest pair"
            );
        }
        assert!(out.yellow_alerts.iter().map(|y| y.id).eq(1..=n as u64));
    }
}
