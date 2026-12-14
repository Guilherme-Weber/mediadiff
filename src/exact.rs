//! Exact duplicates (v2 plan, step 4): images with the same content hash, after hard links are
//! collapsed into one physical file (the same file is never a duplicate of itself).
//!
//! Grouping is deterministic and does not depend on the input order: physical files are
//! identified by their volume and [`FileKey`] when known (by the path otherwise), paths inside a physical
//! file and copies inside a group are sorted by path key, and groups are sorted by the space
//! their extra copies take (then by hash).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use crate::paths::{path_key, volume_prefix};
use crate::scan::FileKey;

/// One image as the grouping sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashedFile {
    pub path: PathBuf,
    pub size: u64,
    pub file_key: Option<FileKey>,
    pub hash: [u8; 32],
}

/// One physical file: its paths (more than one when it has hard links), sorted by path key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Copy {
    pub paths: Vec<PathBuf>,
    pub size: u64,
    pub file_key: Option<FileKey>,
}

/// Physical files with the same contents. `copies[0]` is the representative (lowest path key);
/// at least two copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactGroup {
    pub hash: [u8; 32],
    pub copies: Vec<Copy>,
}

impl ExactGroup {
    /// Bytes the copies other than the representative take.
    #[must_use]
    pub fn extra_bytes(&self) -> u64 {
        self.copies
            .iter()
            .skip(1)
            .fold(0u64, |acc, c| acc.saturating_add(c.size))
    }
}

/// What [`group`] found.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Grouping {
    /// Groups of two or more physical files.
    pub groups: Vec<ExactGroup>,
    /// Physical files with more than one path (hard links), for the report: never duplicates.
    pub hard_links: Vec<Copy>,
    /// One path per distinct content: what later stages decode and compare (lowest path key of
    /// the content).
    pub representatives: Vec<(PathBuf, [u8; 32])>,
}

/// A physical file being built: its (path key, path) pairs, size, key and hash.
type PhysicalEntry = (Vec<(String, PathBuf)>, u64, Option<FileKey>, [u8; 32]);

/// Identity of a physical file: its volume prefix and key (with the hash: two records of one key
/// that disagree are never merged), or its path when the key is unknown.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Physical {
    Key(String, FileKey, [u8; 32]),
    Path(String),
}

/// Groups `files` by content. Two paths with the same file key are one physical file.
#[must_use]
pub fn group(files: &[HashedFile]) -> Grouping {
    // Physical files: identity -> (path keys and paths, size, key, hash).
    let mut physical: HashMap<Physical, PhysicalEntry> = HashMap::new();
    for f in files {
        let key = path_key(&f.path);
        let id = f.file_key.map_or_else(
            || Physical::Path(key.clone()),
            |k| Physical::Key(volume_prefix(&f.path), k, f.hash),
        );
        let entry = physical
            .entry(id)
            .or_insert_with(|| (Vec::new(), f.size, f.file_key, f.hash));
        if !entry.0.iter().any(|(k, _)| *k == key) {
            entry.0.push((key, f.path.clone()));
        }
    }

    let mut by_hash: BTreeMap<[u8; 32], Vec<(String, Copy)>> = BTreeMap::new();
    let mut hard_links = Vec::new();
    for (mut paths, size, file_key, hash) in physical.into_values() {
        paths.sort_by(|a, b| a.0.cmp(&b.0));
        let first_key = paths[0].0.clone();
        let copy = Copy {
            paths: paths.into_iter().map(|(_, p)| p).collect(),
            size,
            file_key,
        };
        if copy.paths.len() > 1 {
            hard_links.push((first_key.clone(), copy.clone()));
        }
        by_hash.entry(hash).or_default().push((first_key, copy));
    }

    let mut groups = Vec::new();
    let mut representatives = Vec::new();
    for (hash, mut copies) in by_hash {
        copies.sort_by(|a, b| a.0.cmp(&b.0));
        representatives.push((copies[0].1.paths[0].clone(), hash));
        if copies.len() > 1 {
            groups.push(ExactGroup {
                hash,
                copies: copies.into_iter().map(|(_, c)| c).collect(),
            });
        }
    }
    groups.sort_by(|a, b| {
        b.extra_bytes()
            .cmp(&a.extra_bytes())
            .then_with(|| a.hash.cmp(&b.hash))
    });
    hard_links.sort_by(|a, b| a.0.cmp(&b.0));
    representatives.sort_by_cached_key(|(p, _)| path_key(p));
    Grouping {
        groups,
        hard_links: hard_links.into_iter().map(|(_, c)| c).collect(),
        representatives,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::HashSet;

    fn f(path: &str, hash: u8, key: Option<u128>) -> HashedFile {
        HashedFile {
            path: PathBuf::from(path),
            size: 100,
            file_key: key.map(|id| FileKey { volume: 7, id }),
            hash: [hash; 32],
        }
    }

    #[test]
    fn groups_equal_contents_and_collapses_hard_links() {
        let files = [
            f(r"F:\b\x.png", 1, Some(1)),
            f(r"F:\a\x.png", 1, Some(2)),
            // A hard link of the first: same physical file, never its own duplicate.
            f(r"F:\c\link.png", 1, Some(1)),
            // Hard links only: no group.
            f(r"F:\h1.png", 2, Some(3)),
            f(r"F:\h2.png", 2, Some(3)),
            f(r"F:\alone.png", 3, None),
        ];
        let g = group(&files);
        assert_eq!(g.groups.len(), 1);
        let copies = &g.groups[0].copies;
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[0].paths, [PathBuf::from(r"F:\a\x.png")]);
        assert_eq!(
            copies[1].paths,
            [
                PathBuf::from(r"F:\b\x.png"),
                PathBuf::from(r"F:\c\link.png")
            ]
        );
        assert_eq!(g.groups[0].extra_bytes(), 100);
        assert_eq!(g.hard_links.len(), 2);
        assert_eq!(g.representatives.len(), 3);
    }

    #[test]
    fn one_key_with_two_hashes_is_never_merged() {
        // A stale record for one hard link must not drag its physical file into another group.
        let files = [
            f(r"F:\a.png", 1, Some(1)),
            f(r"F:\link.png", 2, Some(1)),
            f(r"F:\other.png", 2, Some(9)),
        ];
        let g = group(&files);
        assert_eq!(g.groups.len(), 1);
        let paths: Vec<&PathBuf> = g.groups[0].copies.iter().map(|c| &c.paths[0]).collect();
        assert_eq!(
            paths,
            [
                &PathBuf::from(r"F:\link.png"),
                &PathBuf::from(r"F:\other.png")
            ]
        );
    }

    #[test]
    fn cloned_volumes_are_not_hard_links() {
        let files = [f(r"D:\x.png", 1, Some(1)), f(r"E:\x.png", 1, Some(1))];
        let g = group(&files);
        assert_eq!(g.groups.len(), 1);
        assert!(g.hard_links.is_empty());
    }

    #[test]
    fn unknown_keys_fall_back_to_the_path() {
        let files = [
            f(r"F:\a.png", 1, None),
            f(r"f:/A.PNG", 1, None),
            f(r"F:\b.png", 1, None),
        ];
        let g = group(&files);
        assert_eq!(
            g.groups[0].copies.len(),
            2,
            "one path listed twice is one file"
        );
    }

    fn arb_files() -> impl Strategy<Value = Vec<HashedFile>> {
        proptest::collection::vec((0u8..12, 0u8..4, proptest::option::of(0u128..8)), 0..40)
            .prop_map(|v| {
                v.into_iter()
                    .map(|(name, hash, key)| {
                        // Hard links share contents: derive the hash from the key when known.
                        let h = key.map_or(hash, |k| u8::try_from(k % 4).unwrap());
                        HashedFile {
                            path: PathBuf::from(format!(r"F:\d{}\f{name}.png", name % 3)),
                            size: u64::from(h) * 10 + 1,
                            hash: [h; 32],
                            file_key: key.map(|id| FileKey { volume: 1, id }),
                        }
                    })
                    .collect()
            })
    }

    proptest! {
        #[test]
        fn grouping_invariants(files in arb_files(), seed in any::<u64>()) {
            // A path names one physical file: keep the first occurrence of each path, as a
            // listing would (it never lists a path twice).
            let mut seen = HashSet::new();
            let files: Vec<HashedFile> = files
                .into_iter()
                .filter(|x| seen.insert(path_key(&x.path)))
                .collect();
            let g = group(&files);
            let mut in_groups = HashSet::new();
            for grp in &g.groups {
                prop_assert!(grp.copies.len() >= 2);
                let mut keys = HashSet::new();
                for c in &grp.copies {
                    for p in &c.paths {
                        // Every path at most once in all groups, and with the group's hash.
                        prop_assert!(in_groups.insert(path_key(p)));
                        let src = files.iter().find(|x| path_key(&x.path) == path_key(p));
                        prop_assert_eq!(src.map(|x| x.hash), Some(grp.hash));
                    }
                    // Two copies of one group are never the same physical file.
                    if let Some(k) = c.file_key {
                        prop_assert!(keys.insert(k));
                    }
                }
            }
            // Exactly one representative per distinct content.
            let hashes: HashSet<[u8; 32]> = files.iter().map(|x| x.hash).collect();
            prop_assert_eq!(g.representatives.len(), hashes.len());

            // The order of the input does not change the result.
            let mut shuffled = files;
            let mut s = seed | 1;
            for i in (1..shuffled.len()).rev() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let j = usize::try_from(s % (i as u64 + 1)).unwrap();
                shuffled.swap(i, j);
            }
            prop_assert_eq!(group(&shuffled), g);
        }
    }
}
