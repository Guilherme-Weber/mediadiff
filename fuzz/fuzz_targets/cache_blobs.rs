#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;
use mediadiff::{embed, features, phash};

fuzz_target!(|data: &[u8]| {
    let _ = features::Stage2Result::decode(data);
    let _ = embed::decode_embedding(data);
    if let Ok(arr) = <&[u8; 32]>::try_from(data.get(..32).unwrap_or(&[])) {
        let _ = phash::from_bytes(arr);
    }
    #[cfg(windows)]
    {
        let mut out = Vec::new();
        mediadiff::win::parse_extd_dir_info(data, Path::new(r"F:\dir"), 1, &mut out);
    }
});
