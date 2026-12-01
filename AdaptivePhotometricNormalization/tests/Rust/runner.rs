#[path = "../../Rust/AdaptivePhotometricNormalization.rs"]
mod apn;
use apn::{AdaptivePhotometricNormalization,ApnConfig};
use std::{env,fs,io::{BufWriter,Write},path::Path,time::Instant};
fn floats(dir:&Path,name:&str,v:&[f32])->std::io::Result<()> { let mut f=BufWriter::new(fs::File::create(dir.join(format!("{}.bin",name)))?);for x in v{f.write_all(&x.to_le_bytes())?;}f.flush() }
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<String>=env::args().collect(); let w:usize=a[3].parse()?;let h:usize=a[4].parse()?;let c:usize=a[5].parse()?;let warm:usize=a[6].parse()?;let runs:usize=a[7].parse()?;
 let input=fs::read(&a[1])?;assert_eq!(input.len(),w*h*c);let out=Path::new(&a[2]);fs::create_dir_all(out)?;
 let engine=AdaptivePhotometricNormalization::new(ApnConfig::default());let mut last=None;let mut t=BufWriter::new(fs::File::create(out.join("timings.txt"))?);
 for i in 0..warm+runs {drop(last.take());let start=Instant::now();let r=engine.normalize_with_diagnostics(&input,w,h,c)?;let elapsed=start.elapsed().as_secs_f64()*1000.;if i>=warm{writeln!(t,"{}",elapsed)?;}last=Some(r);}
 let r=last.unwrap();fs::write(out.join("image.bin"),r.normalized_image)?;floats(out,"illumination_map",&r.illumination_map)?;floats(out,"transmission_map",&r.transmission_map)?;floats(out,"gain_map",&r.gain_map)?;floats(out,"rollback_alpha_map",&r.rollback_alpha_map)?;fs::write(out.join("status_bitmask.bin"),r.status_bitmask)?;fs::write(out.join("validity_class.bin"),r.validity_class)?;
 let mut d=BufWriter::new(fs::File::create(out.join("diagnostics.txt"))?);writeln!(d,"{}",r.estimated_sigma)?;for x in r.estimated_illuminant{writeln!(d,"{}",x)?;}for x in r.estimated_airlight{writeln!(d,"{}",x)?;}writeln!(d,"{}",r.applied_polarizer_strength)?;Ok(())
}
