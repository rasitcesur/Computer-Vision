use adaptive_edge::{AdaptiveEdgeDetection, ImageView, PixelFormat};
use std::{env, fs, time::Instant};

fn run(engine: &mut AdaptiveEdgeDetection, view: &ImageView<'_>) -> (Vec<u8>, f64) {
    let start = Instant::now();
    let bit = engine.apply_canny(view).expect("detector rejected image");
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let (w, h) = (view.width, view.height);
    assert_eq!((bit.width, bit.height, bit.row_bytes), (w, h, (w + 7) / 8));
    assert_eq!(bit.data.len(), bit.row_bytes * h);
    let unpacked: Vec<u8> = (0..w*h).map(|i| {
        (bit.data[(i/w)*bit.row_bytes+(i%w)/8] >> (7-(i%w)%8)) & 1
    }).collect();
    assert_eq!(unpacked.as_slice(), engine.flat_edge_map(), "packed/flat mismatch");
    for (i, &v) in unpacked.iter().enumerate() {
        if v == 1 {
            assert!(engine.get_sub_pixel_x(i%w,i/w).is_finite());
            assert!(engine.get_sub_pixel_y(i%w,i/w).is_finite());
        }
    }
    (unpacked, ms)
}

fn main() {
    let a: Vec<String> = env::args().collect();
    assert_eq!(a.len(), 8, "usage: aed-test WIDTH HEIGHT INPUT.rgb OUTPUT.bin adaptive|global WARMUP RUNS");
    let (w,h) = (a[1].parse::<usize>().unwrap(),a[2].parse::<usize>().unwrap());
    let rgb = fs::read(&a[3]).unwrap();
    assert!(w>0 && h>0 && rgb.len()==w.checked_mul(h).unwrap().checked_mul(3).unwrap());
    let warmup = a[6].parse::<usize>().unwrap();
    let runs = a[7].parse::<usize>().unwrap();
    assert!(runs > 0);
    let view = ImageView { data:&rgb,width:w,height:h,stride_bytes:w*3,format:PixelFormat::Rgb24 };
    let mut engine = AdaptiveEdgeDetection::new();
    match a[5].as_str() { "adaptive" => {}, "global" => engine.spatial_adaptation=false, "adaptive_ridge" => engine.ridge_detection=true, "global_ridge" => {engine.spatial_adaptation=false; engine.ridge_detection=true;}, _ => panic!("invalid mode") }
    let (first,_) = run(&mut engine,&view);
    for _ in 0..warmup { assert_eq!(first,run(&mut engine,&view).0); }
    let mut ms=Vec::new();
    for _ in 0..runs { let (result,t)=run(&mut engine,&view); assert_eq!(first,result,"non-deterministic output"); ms.push(t); }
    fs::write(&a[4],first).unwrap();
    let samples = ms.iter().map(|v|format!("{:.9}",v)).collect::<Vec<_>>().join(",");
    println!("{{\"samples_ms\":[{}],\"packed_flat_consistent\":true,\"deterministic\":true,\"finite_subpixel\":true,\"effective_sigma\":{},\"noise_std\":{}}}",samples,engine.last_effective_sigma(),engine.last_noise_std());
}
