#![no_main]

use libfuzzer_sys::fuzz_target;
use mediadiff::actions;

fuzz_target!(|data: &[u8]| {
    let _ = actions::parse_manifest_bytes(data);
});
