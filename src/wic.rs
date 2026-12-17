//! Windows Imaging Component (WIC) decoder for HEIF/HEIC and AVIF (v2 plan, step 7; spike b).
//!
//! Isolated `unsafe` module: all COM calls live here, wrapped in safe functions that check header
//! dimensions before copying pixels and convert to tightly packed RGBA8.

#![expect(
    unsafe_code,
    reason = "Windows Imaging Component (WIC) is a COM API with no safe Rust binding"
)]

use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_WICPixelFormat16bppGray, GUID_WICPixelFormat16bppGrayHalf,
    GUID_WICPixelFormat32bppBGRA, GUID_WICPixelFormat32bppRGBA,
    GUID_WICPixelFormat32bppRGBA1010102, GUID_WICPixelFormat32bppRGBE, GUID_WICPixelFormat48bppBGR,
    GUID_WICPixelFormat48bppRGB, GUID_WICPixelFormat64bppBGRA, GUID_WICPixelFormat64bppPRGBA,
    GUID_WICPixelFormat64bppRGBA, GUID_WICPixelFormat64bppRGBAHalf,
    GUID_WICPixelFormat128bppRGBAFloat, IWICBitmapSource, IWICImagingFactory,
    WICBitmapDitherTypeNone, WICBitmapInterpolationModeFant, WICBitmapPaletteTypeCustom,
    WICDecodeMetadataCacheOnDemand,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};

/// Pixel output of a WIC decode (tightly packed RGBA8).
#[derive(Debug)]
pub struct WicDecoded {
    pub width: u32,
    pub height: u32,
    /// Native width before any WIC-side downscaling.
    pub native_width: u32,
    /// Native height before any WIC-side downscaling.
    pub native_height: u32,
    /// True if WIC scaled the image down (i.e. pixels are not at native resolution).
    pub scaled: bool,
    /// Frame count reported by WIC.
    pub frames: u32,
    /// True if WIC reported a >8-bit pixel format.
    pub high_bit_depth: bool,
    /// Tightly packed RGBA8 (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Why WIC could not decode a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WicError {
    /// The required Windows codec extension (HEIF/AV1) is missing or did not recognize the file.
    CodecUnavailable(String),
    /// Image dimensions are zero or exceed `max_pixels`.
    TooLarge { width: u32, height: u32 },
    /// Any other WIC / COM error while decoding.
    Decode(String),
}

impl std::fmt::Display for WicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CodecUnavailable(e) => write!(f, "WIC codec unavailable: {e}"),
            Self::TooLarge { width, height } => {
                write!(f, "{width}x{height} exceeds pixel limit")
            }
            Self::Decode(e) => write!(f, "WIC decode error: {e}"),
        }
    }
}

struct ComGuard(bool);
impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: `_guard` is declared before `factory` and every WIC COM object in `decode`;
            // Rust drops locals in reverse declaration order so all COM interfaces release before
            // `CoUninitialize` runs on the same thread (never during TLS teardown).
            unsafe { CoUninitialize() };
        }
    }
}

/// `WINCODEC_ERR_COMPONENTNOTFOUND` (0x88982F50).
const WINCODEC_ERR_COMPONENTNOTFOUND: i32 = 0x8898_2F50_u32 as i32;

fn map_open_err(e: &windows::core::Error) -> WicError {
    if e.code().0 == WINCODEC_ERR_COMPONENTNOTFOUND {
        WicError::CodecUnavailable(e.to_string())
    } else {
        WicError::Decode(e.to_string())
    }
}

fn is_high_bit_depth_guid(g: &windows::core::GUID) -> bool {
    *g == GUID_WICPixelFormat16bppGray
        || *g == GUID_WICPixelFormat16bppGrayHalf
        || *g == GUID_WICPixelFormat32bppRGBA1010102
        || *g == GUID_WICPixelFormat32bppRGBE
        || *g == GUID_WICPixelFormat48bppRGB
        || *g == GUID_WICPixelFormat48bppBGR
        || *g == GUID_WICPixelFormat64bppRGBA
        || *g == GUID_WICPixelFormat64bppBGRA
        || *g == GUID_WICPixelFormat64bppPRGBA
        || *g == GUID_WICPixelFormat64bppRGBAHalf
        || *g == GUID_WICPixelFormat128bppRGBAFloat
}

/// Decodes frame 0 of `data` using WIC.
///
/// Refuses images whose pixel count exceeds `max_pixels` before copying pixels. If the pixel
/// count exceeds `full_decode_limit` (but is `<= max_pixels`), scales down inside WIC so the
/// longest side is `thumb_max`.
///
/// # Errors
/// Returns [`WicError`] if the codec is unavailable, dimensions exceed limits, or WIC fails.
pub fn decode(
    data: &[u8],
    max_pixels: u64,
    full_decode_limit: u64,
    thumb_max: u32,
) -> Result<WicDecoded, WicError> {
    if u32::try_from(data.len()).is_err() {
        return Err(WicError::Decode(
            "input exceeds 4 GiB WIC buffer limit".into(),
        ));
    }
    // SAFETY: Initializes COM MTA for this call when not already initialized on this thread.
    // `ComGuard` drops after `f` and all local WIC interfaces, balancing `CoInitializeEx`.
    let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let need_uninit = if hr.is_ok() {
        true
    } else if hr == RPC_E_CHANGED_MODE {
        false
    } else {
        return Err(WicError::CodecUnavailable(format!(
            "CoInitializeEx failed: {hr:?}"
        )));
    };
    let _com_guard = ComGuard(need_uninit);

    // SAFETY: COM is initialized on this thread; `f` drops before `_com_guard`.
    let factory: IWICImagingFactory =
        unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
            .map_err(|e| WicError::CodecUnavailable(e.to_string()))?;
    let f = &factory;

    // SAFETY: COM is active for this call. `data` is borrowed for the entire call and strictly
    // outlives `stream`, `dec`, `frame`, `converted`, and `source` (all local COM objects drop
    // before `decode` returns, so `InitializeFromMemory` never reads dangling memory). All
    // output pointers (`&mut w`, `&mut h`, `&mut rgba`) point to live, properly sized local
    // storage; `stride` and `total` are checked against `u32` and `usize` overflow.
    unsafe {
        let stream = f
            .CreateStream()
            .map_err(|e| WicError::Decode(e.to_string()))?;
        stream
            .InitializeFromMemory(data)
            .map_err(|e| WicError::Decode(e.to_string()))?;
        let dec = f
            .CreateDecoderFromStream(&stream, std::ptr::null(), WICDecodeMetadataCacheOnDemand)
            .map_err(|e| map_open_err(&e))?;
        let frames = dec.GetFrameCount().unwrap_or(1).max(1);
        let frame = dec
            .GetFrame(0)
            .map_err(|e| WicError::Decode(e.to_string()))?;
        let (mut w, mut h) = (0u32, 0u32);
        frame
            .GetSize(&mut w, &mut h)
            .map_err(|e| WicError::Decode(e.to_string()))?;
        let pixels = u64::from(w) * u64::from(h);
        if w == 0 || h == 0 || pixels > max_pixels {
            return Err(WicError::TooLarge {
                width: w,
                height: h,
            });
        }
        let high_bit_depth = frame
            .GetPixelFormat()
            .is_ok_and(|g| is_high_bit_depth_guid(&g));

        // Convert to 32bppRGBA (or fallback 32bppBGRA) BEFORE scaling: some HEIF codecs expose
        // pixel formats that IWICBitmapScaler rejects with E_INVALIDARG if scaled directly.
        let (converted, is_bgra) = convert_to_32bpp(f, &frame.into())?;

        let (out_w, out_h, scaled, source) = if pixels > full_decode_limit {
            let (tw, th) = fit_max_side(w, h, thumb_max);
            let scaler = f
                .CreateBitmapScaler()
                .map_err(|e| WicError::Decode(e.to_string()))?;
            scaler
                .Initialize(&converted, tw, th, WICBitmapInterpolationModeFant)
                .map_err(|e| WicError::Decode(e.to_string()))?;
            (tw, th, true, IWICBitmapSource::from(scaler))
        } else {
            (w, h, false, converted)
        };

        let stride = out_w.checked_mul(4).ok_or(WicError::TooLarge {
            width: out_w,
            height: out_h,
        })?;
        let total = (stride as usize)
            .checked_mul(out_h as usize)
            .ok_or(WicError::TooLarge {
                width: out_w,
                height: out_h,
            })?;
        if u32::try_from(total).is_err() {
            return Err(WicError::TooLarge {
                width: out_w,
                height: out_h,
            });
        }
        let mut rgba = vec![0u8; total];
        source
            .CopyPixels(std::ptr::null(), stride, &mut rgba)
            .map_err(|e| WicError::Decode(e.to_string()))?;
        if is_bgra {
            for px in rgba.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }

        Ok(WicDecoded {
            width: out_w,
            height: out_h,
            native_width: w,
            native_height: h,
            scaled,
            frames,
            high_bit_depth,
            rgba,
        })
    }
}

/// Converts `src` to `32bppRGBA`, falling back to `32bppBGRA` if the codec/converter requires it.
///
/// # Safety
/// Must be called on a thread with an initialized COM apartment and valid WIC `f` and `src`.
unsafe fn convert_to_32bpp(
    f: &IWICImagingFactory,
    src: &IWICBitmapSource,
) -> Result<(IWICBitmapSource, bool), WicError> {
    // SAFETY: caller guarantees COM initialization and live WIC references.
    unsafe {
        let conv = f
            .CreateFormatConverter()
            .map_err(|e| WicError::Decode(e.to_string()))?;
        if conv
            .Initialize(
                src,
                &GUID_WICPixelFormat32bppRGBA,
                WICBitmapDitherTypeNone,
                None,
                0.0,
                WICBitmapPaletteTypeCustom,
            )
            .is_ok()
        {
            return Ok((conv.into(), false));
        }
        let conv2 = f
            .CreateFormatConverter()
            .map_err(|e| WicError::Decode(e.to_string()))?;
        conv2
            .Initialize(
                src,
                &GUID_WICPixelFormat32bppBGRA,
                WICBitmapDitherTypeNone,
                None,
                0.0,
                WICBitmapPaletteTypeCustom,
            )
            .map_err(|e| WicError::Decode(e.to_string()))?;
        Ok((conv2.into(), true))
    }
}

fn fit_max_side(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= max_side {
        return (w, h);
    }
    let s = f64::from(max_side) / f64::from(long);
    (
        ((f64::from(w) * s).round() as u32).max(1),
        ((f64::from(h) * s).round() as u32).max(1),
    )
}
