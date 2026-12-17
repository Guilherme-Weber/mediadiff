//! Path comparison as Windows sees it (adapted from mediaopti `engine/scan.rs`).

use std::path::Path;

/// A path as Windows compares it: case-insensitive, either slash, no trailing one.
#[must_use]
pub fn path_key(p: &Path) -> String {
    p.to_string_lossy()
        .replace('/', "\\")
        .trim_end_matches('\\')
        .to_lowercase()
}

/// The same path as Windows sees it.
#[must_use]
pub fn same_path(a: &Path, b: &Path) -> bool {
    path_key(a) == path_key(b)
}

/// The drive or share part of a path (`f:`, `\\server\share`), as a key; empty when the path
/// has none. Two volumes cloned from one disk keep the same serial and file ids, so a file key
/// alone does not tell `D:\x` from `E:\x`: the prefix does. Strips verbatim `\\?\` prefixes so
/// `\\?\D:\x` and `D:\x` normalize to the same volume key.
#[must_use]
pub fn volume_prefix(p: &Path) -> String {
    match p.components().next() {
        Some(std::path::Component::Prefix(prefix)) => {
            let key = path_key(Path::new(prefix.as_os_str()));
            if let Some(unc) = key.strip_prefix(r"\\?\unc\") {
                format!(r"\\{unc}")
            } else if let Some(rest) = key.strip_prefix(r"\\?\") {
                rest.to_owned()
            } else {
                key
            }
        }
        _ => String::new(),
    }
}

/// Whether `child` is `parent` itself or lies inside it (component-wise, so `C:\fotos2` is not
/// inside `C:\fotos`).
#[must_use]
pub fn is_within(child: &Path, parent: &Path) -> bool {
    let child = path_key(child);
    let parent = path_key(parent);
    child == parent
        || (child.starts_with(&parent) && child.as_bytes().get(parent.len()) == Some(&b'\\'))
}

/// Whether `path` is the root of a drive or share (`C:\`, `\`, `\\server\share`). A scan of a
/// whole drive is allowed, but only after asking. An empty path counts as one.
#[must_use]
pub fn is_drive_root(path: &Path) -> bool {
    std::path::absolute(path).map_or(true, |abs| abs.parent().is_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_ignore_case_slashes_and_trailing_separator() {
        assert!(same_path(
            Path::new(r"F:\USER\Fotos\"),
            Path::new("f:/user/fotos")
        ));
        assert!(!same_path(
            Path::new(r"F:\USER\Fotos"),
            Path::new(r"F:\USER\Fotos2")
        ));
    }

    #[test]
    fn within_is_component_wise() {
        assert!(is_within(Path::new(r"F:\a\b\c.jpg"), Path::new(r"F:\A\b")));
        assert!(is_within(Path::new(r"F:\a\b"), Path::new(r"f:\a\b\")));
        assert!(!is_within(Path::new(r"F:\a\bc"), Path::new(r"F:\a\b")));
        assert!(!is_within(Path::new(r"F:\a"), Path::new(r"F:\a\b")));
    }

    #[cfg(windows)]
    #[test]
    fn volume_prefixes() {
        assert_eq!(volume_prefix(Path::new(r"F:\USER\a.png")), "f:");
        assert_eq!(
            volume_prefix(Path::new(r"\\Server\Share\a.png")),
            r"\\server\share"
        );
        assert_eq!(volume_prefix(Path::new(r"relative\a.png")), "");
    }

    #[cfg(windows)]
    #[test]
    fn drive_roots() {
        assert!(is_drive_root(Path::new(r"F:\")));
        assert!(is_drive_root(Path::new(r"\\server\share\")));
        assert!(is_drive_root(Path::new("")));
        assert!(!is_drive_root(Path::new(r"F:\USER")));
    }
}
