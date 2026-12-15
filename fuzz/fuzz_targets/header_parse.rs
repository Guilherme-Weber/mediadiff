#![no_main]

use libfuzzer_sys::fuzz_target;
use mediadiff::format::Kind;
use mediadiff::header::{self, ColorProfile};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let idx = usize::from(data[0]) % Kind::ALL.len();
    let kind = Kind::ALL[idx];
    let payload = &data[1..];
    let _ = header::parse(kind, payload);
    let _ = ColorProfile::from_icc(payload);
});
