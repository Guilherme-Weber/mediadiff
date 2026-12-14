//! Spike a: whole-file reads from the HDD library, serial vs parallel, and in which order.
//!
//! Input: the inventory CSV of spike 0 (images only). The folders are shuffled with a fixed seed
//! and dealt round-robin to the variants, so every variant reads **different** files with a
//! similar mix (no variant gets the cache of another). Reads bypass the Windows file cache
//! (`FILE_FLAG_NO_BUFFERING`, sector-aligned buffer), so the numbers are the disk's.
//!
//! Orders: the listing (folder by folder, names sorted), the NTFS file id (MFT record order),
//! the first logical cluster of the data (LCN, from `FSCTL_GET_RETRIEVAL_POINTERS`) and random
//! (the worst case).
//!
//! Usage: cargo run --release --features spikes-native --example hdd_read -- <inventory.csv>
//!        <out.md> [--files-per-variant N]

#![expect(
    unsafe_code,
    reason = "FSCTL_GET_RETRIEVAL_POINTERS through DeviceIoControl (spike only)"
)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::IO::DeviceIoControl;
use windows::Win32::System::Ioctl::{
    FSCTL_GET_RETRIEVAL_POINTERS, RETRIEVAL_POINTERS_BUFFER, STARTING_VCN_INPUT_BUFFER,
};

const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
const ALIGN: usize = 4096;
const CHUNK: usize = 1 << 20;

#[derive(Clone)]
struct Item {
    path: PathBuf,
    size: u64,
    file_index: u64,
    lcn: i64,
}

#[derive(Clone, Copy, Debug)]
enum Order {
    Listing,
    FileId,
    Lcn,
    Random,
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let csv = std::fs::read_to_string(args.get(1).expect("inventory.csv"))?;
    let out_path = PathBuf::from(args.get(2).expect("output .md"));
    let per_variant: usize = args
        .iter()
        .position(|a| a == "--files-per-variant")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(3000);

    // Folders of image files, in listing order.
    let mut folders: BTreeMap<String, Vec<Item>> = BTreeMap::new();
    let mut folder_order: Vec<String> = Vec::new();
    for line in csv.lines().skip(1) {
        let Some((path, rest)) = split_path(line) else {
            continue;
        };
        let cols: Vec<&str> = rest.split(',').collect();
        // ext,kind,size,width,height,animated,alpha,bits,hdr_hint,orientation,tail_ok,volume,file_index,links,error
        let kind = cols.get(1).copied().unwrap_or("");
        if !matches!(
            kind,
            "jpeg" | "png" | "gif" | "webp" | "bmp" | "tiff" | "heif" | "avif"
        ) {
            continue;
        }
        let size: u64 = cols.get(2).and_then(|v| v.parse().ok()).unwrap_or(0);
        let file_index: u64 = cols.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
        let path = PathBuf::from(path);
        let folder = path
            .parent()
            .map_or_default(|p| p.to_string_lossy().into_owned());
        if !folders.contains_key(&folder) {
            folder_order.push(folder.clone());
        }
        folders.entry(folder).or_default().push(Item {
            path,
            size,
            file_index,
            lcn: -1,
        });
    }

    // `--variants Listing:8,FileId:16,...` replaces the default set.
    let parse_order = |o: &str| match o {
        "Listing" => Order::Listing,
        "FileId" => Order::FileId,
        "Lcn" => Order::Lcn,
        _ => Order::Random,
    };
    let variants: Vec<(Order, usize)> = args
        .iter()
        .position(|a| a == "--variants")
        .and_then(|i| args.get(i + 1))
        .map_or_else(
            || {
                vec![
                    (Order::Listing, 1),
                    (Order::Listing, 2),
                    (Order::Listing, 4),
                    (Order::Listing, 8),
                    (Order::FileId, 1),
                    (Order::FileId, 4),
                    (Order::Lcn, 1),
                    (Order::Lcn, 4),
                    (Order::Random, 1),
                    (Order::Random, 4),
                ]
            },
            |v| {
                v.split(',')
                    .map(|p| {
                        let (o, t) = p.split_once(':').expect("Order:threads");
                        (parse_order(o), t.parse().expect("threads"))
                    })
                    .collect()
            },
        );

    // Deal shuffled folders round-robin until every variant has enough files.
    // `--seed` deals other folders (a second round never rereads the first one's files).
    let mut rng = args
        .iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x2545_F491_4F6C_DD1Du64);
    let mut shuffled = folder_order.clone();
    shuffle(&mut shuffled, &mut rng);
    let mut sets: Vec<Vec<Item>> = vec![Vec::new(); variants.len()];
    let mut v = 0;
    for folder in shuffled {
        if sets.iter().all(|s| s.len() >= per_variant) {
            break;
        }
        while sets[v].len() >= per_variant {
            v = (v + 1) % sets.len();
        }
        sets[v].extend(folders[&folder].iter().cloned());
        v = (v + 1) % sets.len();
    }

    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&out_path)?;
    writeln!(
        out,
        "| order | threads | files | MiB | mean KiB | s | MiB/s | files/s | order prep s |"
    )?;
    writeln!(
        out,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )?;
    out.flush()?;

    for ((order, threads), mut set) in variants.into_iter().zip(sets) {
        // Listing order = the folders in listing order, files in listing order.
        set.sort_by(|a, b| a.path.cmp(&b.path));
        let prep = Instant::now();
        match order {
            Order::Listing => {}
            Order::FileId => set.sort_by_key(|i| i.file_index),
            Order::Lcn => {
                for item in &mut set {
                    item.lcn = first_lcn(&item.path).unwrap_or(-1);
                }
                set.sort_by_key(|i| i.lcn);
            }
            Order::Random => shuffle(&mut set, &mut rng),
        }
        let prep_secs = prep.elapsed().as_secs_f64();
        let (secs, bytes, errors) = read_all(&set, threads);
        let mib = bytes as f64 / (1024.0 * 1024.0);
        let line = format!(
            "| {order:?} | {threads} | {} | {mib:.0} | {:.0} | {secs:.1} | {:.1} | {:.0} | {prep_secs:.1} |{}",
            set.len(),
            set.iter().map(|i| i.size).sum::<u64>() as f64 / 1024.0 / set.len().max(1) as f64,
            mib / secs,
            set.len() as f64 / secs,
            if errors > 0 {
                format!(" {errors} errors")
            } else {
                String::new()
            }
        );
        println!("{line}");
        writeln!(out, "{line}")?;
        out.flush()?;
    }
    Ok(())
}

/// The path (first CSV field, quoted) and the rest of the line.
fn split_path(line: &str) -> Option<(String, &str)> {
    let body = line.strip_prefix('"')?;
    let mut path = String::new();
    let mut chars = body.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c == '"' {
            if chars.peek().map(|&(_, n)| n) == Some('"') {
                path.push('"');
                chars.next();
            } else {
                return Some((path, body.get(i + 2..)?));
            }
        } else {
            path.push(c);
        }
    }
    None
}

fn shuffle<T>(v: &mut [T], state: &mut u64) {
    for i in (1..v.len()).rev() {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let j = (*state % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

/// Reads every file whole, `threads` readers pulling the next file of the shared order.
fn read_all(set: &[Item], threads: usize) -> (f64, u64, u64) {
    let next = AtomicUsize::new(0);
    let bytes = AtomicU64::new(0);
    let errors = AtomicU64::new(0);
    let t = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut buf = vec![0u8; CHUNK + ALIGN];
                let off = buf.as_ptr().align_offset(ALIGN);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = set.get(i) else { break };
                    match read_unbuffered(&item.path, &mut buf[off..off + CHUNK]) {
                        Ok(n) => bytes.fetch_add(n, Ordering::Relaxed),
                        Err(_) => errors.fetch_add(1, Ordering::Relaxed),
                    };
                }
            });
        }
    });
    (
        t.elapsed().as_secs_f64(),
        bytes.into_inner(),
        errors.into_inner(),
    )
}

fn read_unbuffered(path: &std::path::Path, buf: &mut [u8]) -> std::io::Result<u64> {
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)
        .open(path)?;
    let mut total = 0u64;
    loop {
        let n = f.read(buf)?;
        if n == 0 {
            return Ok(total);
        }
        total += n as u64;
        if n < buf.len() {
            return Ok(total);
        }
    }
}

/// The first logical cluster of the file's data, or `None` for data resident in the MFT.
fn first_lcn(path: &std::path::Path) -> Option<i64> {
    let f = File::open(path).ok()?;
    let input = STARTING_VCN_INPUT_BUFFER::default();
    let mut output = [0u64; 8]; // RETRIEVAL_POINTERS_BUFFER with room for one extent
    let mut returned = 0u32;
    // SAFETY: the handle is open for the duration of the call; input and output point to live
    // buffers of the sizes passed; `returned` is a valid out pointer. ERROR_MORE_DATA (more
    // extents than fit) still fills the first extent, which is all we read.
    let r = unsafe {
        DeviceIoControl(
            HANDLE(f.as_raw_handle()),
            FSCTL_GET_RETRIEVAL_POINTERS,
            Some((&raw const input).cast()),
            size_of::<STARTING_VCN_INPUT_BUFFER>() as u32,
            Some(output.as_mut_ptr().cast()),
            size_of_val(&output) as u32,
            Some(&raw mut returned),
            None,
        )
    };
    if r.is_err() && returned == 0 {
        return None;
    }
    // SAFETY: `output` is 8-byte aligned and large enough for the header plus one extent.
    let rp = unsafe { &*output.as_ptr().cast::<RETRIEVAL_POINTERS_BUFFER>() };
    (rp.ExtentCount > 0).then(|| rp.Extents[0].Lcn)
}
