//! mediadiff executable. The engine and the interface come in later stages (see the roadmap);
//! for now it only reports its version.

use std::process::ExitCode;

fn main() -> ExitCode {
    println!("mediadiff {}", env!("CARGO_PKG_VERSION"));
    ExitCode::SUCCESS
}
