
use std::env;
use std::fs::File;
use std::io::{Read, Write};

#[path = "../../../Rust/AdaptiveNoiseRemoval.rs"]
mod adaptive_noise_removal;
use adaptive_noise_removal::{AdaptiveNoiseRemoval, Config, ImageView};

struct ImageData { width: usize, height: usize, channels: usize, data: Vec<u8> }

fn next_token(bytes: &[u8], idx: &mut usize) -> String {
    while *idx < bytes.len() {
        let c = bytes[*idx];
        if c == b'#' {
            while *idx < bytes.len() && bytes[*idx] != b'\n' { *idx += 1; }
        }
        if *idx < bytes.len() && !bytes[*idx].is_ascii_whitespace() { break; }
        *idx += 1;
    }
    let start = *idx;
    while *idx < bytes.len() && !bytes[*idx].is_ascii_whitespace() { *idx += 1; }
    String::from_utf8(bytes[start..*idx].to_vec()).unwrap()
}

fn read_pnm(path: &str) -> ImageData {
    let mut bytes = Vec::new();
    File::open(path).unwrap().read_to_end(&mut bytes).unwrap();
    let mut idx = 0usize;
    let magic = next_token(&bytes, &mut idx);
    let channels = if magic == "P6" { 3 } else { 1 };
    let width: usize = next_token(&bytes, &mut idx).parse().unwrap();
    let height: usize = next_token(&bytes, &mut idx).parse().unwrap();
    let maxval: usize = next_token(&bytes, &mut idx).parse().unwrap();
    assert_eq!(maxval, 255);
    // Consume only the header delimiter; pixel bytes can also be whitespace.
    assert!(idx < bytes.len() && bytes[idx].is_ascii_whitespace());
    if bytes[idx] == b'\r' && bytes.get(idx + 1) == Some(&b'\n') { idx += 2; } else { idx += 1; }
    let expected = width * height * channels;
    let data = bytes[idx..idx+expected].to_vec();
    ImageData { width, height, channels, data }
}

fn write_pnm(path: &str, width: usize, height: usize, channels: usize, planes: &[adaptive_noise_removal::AlignedBuffer]) {
    let mut out = File::create(path).unwrap();
    out.write_all(if channels == 1 { b"P5\n" } else { b"P6\n" }).unwrap();
    out.write_all(format!("{} {}\n255\n", width, height).as_bytes()).unwrap();
    let n = width * height;
    let mut raw = vec![0u8; n * channels];
    if channels == 1 {
        let p = planes[0].as_slice();
        for i in 0..n { raw[i] = (p[i].clamp(0.0,1.0)*255.0).round() as u8; }
    } else {
        let r = planes[0].as_slice(); let g = planes[1].as_slice(); let b = planes[2].as_slice();
        for i in 0..n {
            raw[3*i] = (r[i].clamp(0.0,1.0)*255.0).round() as u8;
            raw[3*i+1] = (g[i].clamp(0.0,1.0)*255.0).round() as u8;
            raw[3*i+2] = (b[i].clamp(0.0,1.0)*255.0).round() as u8;
        }
    }
    out.write_all(&raw).unwrap();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: anr_rust_runner <input.pnm> <output.pnm> <metrics.json> [runs] [warmup]");
        std::process::exit(2);
    }
    let runs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
    let warmup: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
    let img = read_pnm(&args[1]);
    let mut engine = AdaptiveNoiseRemoval::new(Config::default());
    let view = ImageView { data: &img.data, width: img.width, height: img.height, channels: img.channels, stride_elems: img.width * img.channels };
    let mut times = Vec::<f64>::new();
    let mut last = None;
    for i in 0..(warmup + runs) {
        let res = engine.process_u8(view);
        if i >= warmup { times.push(res.diagnostics.elapsed_ms); }
        last = Some(res);
    }
    times.sort_by(|a,b| a.partial_cmp(b).unwrap());
    let median = times[times.len()/2];
    let res = last.unwrap();
    write_pnm(&args[2], res.denoised.width, res.denoised.height, res.denoised.channels, &res.denoised.planes);
    let mut js = File::create(&args[3]).unwrap();
    write!(js,
        "{{\n  \"engine\": \"rust\",\n  \"median_elapsed_ms\": {:.6},\n  \"warmup\": {},\n  \"runs\": {},\n  \"diagnostics\": {{\n    \"estimated_global_sigma\": {:.8},\n    \"poisson_a\": {:.8},\n    \"gaussian_b\": {:.8},\n    \"baseline_autocorr_rho0\": {:.8},\n    \"impulse_pixel_ratio\": {:.8},\n    \"rollback_pixel_ratio\": {:.8},\n    \"iterations_executed\": {},\n    \"elapsed_ms_last\": {:.6}\n  }}\n}}\n",
        median, warmup, runs,
        res.diagnostics.estimated_global_sigma,
        res.diagnostics.poisson_a,
        res.diagnostics.gaussian_b,
        res.diagnostics.baseline_autocorr_rho0,
        res.diagnostics.impulse_pixel_ratio,
        res.diagnostics.rollback_pixel_ratio,
        res.diagnostics.iterations_executed,
        res.diagnostics.elapsed_ms).unwrap();
}
