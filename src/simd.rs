//! Runtime CPU dispatch for hot loops: the release targets baseline `x86-64` (SSE2, no `POPCNT`),
//! so loops that matter are compiled twice and the AVX2 + POPCNT copy runs where the CPU has it.
//!
//! Results never depend on the copy that runs: both come from the same Rust code, and FMA stays
//! off, so every float operation rounds the same way.

#![expect(
    unsafe_code,
    reason = "calling a #[target_feature] function needs unsafe; the CPU check is right here"
)]

/// Runs `f` compiled for AVX2 + POPCNT when this CPU has them, else as compiled for the baseline.
///
/// Only code inlined into `f` gains anything: mark the hot helpers `#[inline(always)]`.
#[inline]
pub fn dispatch<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        fn wide<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
        {
            // SAFETY: every feature `wide` enables was just detected on this CPU.
            return unsafe { wide(f) };
        }
    }
    f()
}
