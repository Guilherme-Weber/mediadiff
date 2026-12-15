#![no_main]

use std::path::Path;

use libfuzzer_sys::fuzz_target;
use mediadiff::format::{self, Kind};

fuzz_target!(|data: &[u8]| {
    let p = Path::new("sample.tif");
    let kind = format::sniff(data, p);
    let _ = format::header_says_animated(kind, data);
    let _ = format::tail_looks_complete(kind, data);
    let _ = format::gif_frame_count(data);
    for k in Kind::ALL {
        let _ = format::header_says_animated(k, data);
        let _ = format::tail_looks_complete(k, data);
    }
});
