#![no_main]

use libfuzzer_sys::fuzz_target;
use mediadiff::decode;
use mediadiff::format::Kind;

const KINDS: [Kind; 7] = [
    Kind::Jpeg,
    Kind::Png,
    Kind::Gif,
    Kind::WebP,
    Kind::Bmp,
    Kind::Tiff,
    Kind::Ico,
];

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 64 * 1024 {
        return;
    }
    let kind = KINDS[usize::from(data[0]) % KINDS.len()];
    let payload = &data[1..];
    let _ = decode::decode_image(kind, payload);
    let _ = decode::decode_for_verify(kind, payload, true);
    let _ = decode::decode_preview(kind, payload);
});
