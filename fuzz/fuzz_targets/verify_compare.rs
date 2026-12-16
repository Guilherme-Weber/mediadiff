#![no_main]

use libfuzzer_sys::fuzz_target;
use mediadiff::comparer::{self, ZoomState};
use mediadiff::decode::RgbaImage;
use mediadiff::verify;

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let w = u32::from(data[0] % 32);
    let h = u32::from(data[1] % 32);
    let orient = data[2];
    let zoom = 1.0 + f32::from(data[3]) / 32.0;
    let cx = f32::from(data[4]) / 255.0;
    let cy = f32::from(data[5]) / 255.0;
    let alpha = (data[6] & 1) != 0;
    let tiny = (data[6] & 2) != 0;
    let raw = data[7..].to_vec();

    let img = RgbaImage {
        width: w,
        height: h,
        rgba: raw,
    };
    let _ = verify::orient_rgba(&img, orient);
    let _ = verify::box_resize_rgba(&img, w.max(1), h.max(1), alpha);
    let z = ZoomState {
        zoom,
        center_x: cx,
        center_y: cy,
    };
    let _ = z.slice_viewport(&img);
    // Malformed/truncated buffers must never panic in compare_frame or register_crop.
    let _ = verify::compare_frame(&img, &img, alpha, tiny);
    let _ = verify::register_crop(&img, &img, alpha, true);

    let full_len = (w as usize) * (h as usize) * 4;
    if w > 0 && h > 0 && img.rgba.len() >= full_len {
        let valid = RgbaImage {
            width: w,
            height: h,
            rgba: img.rgba[..full_len].to_vec(),
        };
        let _ = verify::compare_frame(&valid, &valid, alpha, tiny);
        let _ = verify::register_crop(&valid, &valid, alpha, true);
        let _ = comparer::diff_heatmap(&valid, &valid, orient);
    }
});
