//! Splits pairs of related images into review sets: one anchor and the images paired with it
//! directly (a star, never a chain). Shared by the scan, which stores only the pairs the sets need,
//! and by the review queues.

use crate::paths::path_key;
use std::collections::{BinaryHeap, HashMap};
use std::hash::Hash;
use std::path::Path;

/// Numbers the images of `ends` by path, then by `id`. A lower number wins a tie in [`stars`].
pub fn number<'a, H: Copy + Eq + Hash + Ord>(
    ends: impl Iterator<Item = (H, &'a Path)>,
) -> HashMap<H, u32> {
    let mut seen: HashMap<H, u32> = HashMap::new();
    let mut nodes: Vec<(String, H)> = Vec::new();
    for (id, path) in ends {
        seen.entry(id).or_insert_with(|| {
            nodes.push((path_key(path), id));
            0
        });
    }
    nodes.sort_unstable();
    for (i, (_, id)) in nodes.iter().enumerate() {
        seen.insert(*id, i as u32);
    }
    seen
}

/// One review set, as indexes into the pairs given to [`stars`].
#[derive(Debug, PartialEq, Eq)]
pub struct Star {
    pub anchor: u32,
    /// One pair per member: anchor and member.
    pub edges: Vec<u32>,
    /// Pairs between two members, visible in this set without a set of their own.
    pub inner: Vec<u32>,
}

struct Graph<'a> {
    pairs: &'a [(u32, u32)],
    /// `adj[start[v]..start[v + 1]]`: the pairs of image `v`, in input order.
    start: Vec<usize>,
    adj: Vec<u32>,
    covered: Vec<bool>,
    /// Pairs of each image that no set shows yet.
    left: Vec<u32>,
    /// Last star that took each image.
    stamp: Vec<u32>,
    out: Vec<Star>,
}

impl Graph<'_> {
    fn pairs_of(&self, v: u32) -> std::ops::Range<usize> {
        self.start[v as usize]..self.start[v as usize + 1]
    }

    fn other(&self, e: u32, v: u32) -> u32 {
        let (a, b) = self.pairs[e as usize];
        if a == v { b } else { a }
    }

    fn cover(&mut self, e: u32) {
        self.covered[e as usize] = true;
        let (a, b) = self.pairs[e as usize];
        self.left[a as usize] -= 1;
        self.left[b as usize] -= 1;
    }

    /// Adds the set of `anchor` with every image it still has an open pair with that `free` accepts.
    fn add(&mut self, anchor: u32, free: impl Fn(u32) -> bool) -> bool {
        let id = self.out.len() as u32 + 1;
        self.stamp[anchor as usize] = id;
        let mut star = Star {
            anchor,
            edges: Vec::new(),
            inner: Vec::new(),
        };
        for i in self.pairs_of(anchor) {
            let e = self.adj[i];
            let o = self.other(e, anchor);
            if self.covered[e as usize] || self.stamp[o as usize] == id || !free(o) {
                continue;
            }
            self.stamp[o as usize] = id;
            self.cover(e);
            star.edges.push(e);
        }
        if star.edges.is_empty() {
            self.stamp[anchor as usize] = 0;
            return false;
        }
        for k in 0..star.edges.len() {
            let m = self.other(star.edges[k], anchor);
            for i in self.pairs_of(m) {
                let e = self.adj[i];
                if !self.covered[e as usize] && self.stamp[self.other(e, m) as usize] == id {
                    self.cover(e);
                    star.inner.push(e);
                }
            }
        }
        self.out.push(star);
        true
    }
}

/// Covers `pairs` over `n` images with [`Star`]s, the best-connected image first. In a first pass an
/// image joins one set only. With `leftovers`, the pairs between two of those sets then form more
/// stars, so that every pair is in one.
///
/// # Panics
/// When a pair names an image outside `0..n` or the same image twice.
#[must_use]
pub fn stars(n: usize, pairs: &[(u32, u32)], leftovers: bool) -> Vec<Star> {
    let mut left = vec![0u32; n];
    for &(a, b) in pairs {
        assert_ne!(a, b, "an image cannot be paired with itself");
        left[a as usize] += 1;
        left[b as usize] += 1;
    }
    let mut start = vec![0usize; n + 1];
    for v in 0..n {
        start[v + 1] = start[v] + left[v] as usize;
    }
    let mut next = start.clone();
    let mut adj = vec![0u32; pairs.len() * 2];
    for (e, &(a, b)) in pairs.iter().enumerate() {
        for v in [a, b] {
            adj[next[v as usize]] = e as u32;
            next[v as usize] += 1;
        }
    }
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by_key(|&v| std::cmp::Reverse(left[v as usize]));
    let mut g = Graph {
        pairs,
        start,
        adj,
        covered: vec![false; pairs.len()],
        left,
        stamp: vec![0; n],
        out: Vec::new(),
    };
    let mut taken = vec![false; n];
    for v in order {
        if !taken[v as usize] && g.add(v, |o| !taken[o as usize]) {
            taken[v as usize] = true;
            for &e in &g.out[g.out.len() - 1].edges {
                taken[g.other(e, v) as usize] = true;
            }
        }
    }
    if leftovers {
        let mut heap: BinaryHeap<(u32, std::cmp::Reverse<u32>)> = (0..n as u32)
            .filter(|&v| g.left[v as usize] > 0)
            .map(|v| (g.left[v as usize], std::cmp::Reverse(v)))
            .collect();
        while let Some((deg, std::cmp::Reverse(v))) = heap.pop() {
            let now = g.left[v as usize];
            if now == deg {
                g.add(v, |_| true);
            } else if now > 0 {
                heap.push((now, std::cmp::Reverse(v)));
            }
        }
    }
    g.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::HashSet;

    #[test]
    fn a_set_of_frames_is_one_star_and_its_leftovers_share_stars() {
        // 0..4 all paired with each other; 5 pairs with 1, 2 and 3 only.
        let mut pairs = vec![(0, 1), (0, 2), (0, 3), (0, 4), (0, 6)];
        pairs.extend([(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]);
        pairs.extend([(1, 5), (2, 5), (3, 5)]);
        let first = stars(7, &pairs, false);
        assert_eq!(first.len(), 1);
        let all = stars(7, &pairs, true);
        assert!(all.len() <= 3, "{all:?}");
        assert_eq!(
            all.iter()
                .map(|s| s.edges.len() + s.inner.len())
                .sum::<usize>(),
            pairs.len()
        );
    }

    proptest! {
        #[test]
        fn every_pair_is_in_one_star_and_every_member_is_paired_with_the_anchor(
            raw in prop::collection::vec((0u32..14, 0u32..14), 0..60),
        ) {
            let pairs: Vec<(u32, u32)> = raw.into_iter().filter(|(a, b)| a != b).collect();
            let all = stars(14, &pairs, true);
            let mut seen = vec![0; pairs.len()];
            for s in &all {
                let mut members = HashSet::from([s.anchor]);
                for &e in &s.edges {
                    let (a, b) = pairs[e as usize];
                    prop_assert!(a == s.anchor || b == s.anchor);
                    let member = if a == s.anchor { b } else { a };
                    prop_assert!(members.insert(member));
                    seen[e as usize] += 1;
                }
                for &e in &s.inner {
                    let (a, b) = pairs[e as usize];
                    prop_assert!(members.contains(&a) && members.contains(&b));
                    seen[e as usize] += 1;
                }
            }
            prop_assert!(seen.iter().all(|&c| c == 1), "{seen:?}");
            let first = stars(14, &pairs, false);
            prop_assert_eq!(&all[..first.len()], &first[..]);
        }
    }
}
