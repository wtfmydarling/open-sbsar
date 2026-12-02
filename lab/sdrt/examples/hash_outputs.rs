//! Regression hashes: render every image output of a .sbsar and print one line per output with
//! a hash of its exact bytes (in the output's own format), for comparing two builds of the engine.
//!
//! cargo run --release --example hash_outputs -- FILE.sbsar LOG2SIZE [cpu|gpu|incr-cpu|incr-gpu]
//!
//! `incr-*` renders through an `Instance`: seed 0, seed 1, then seed 0 again (lines tagged r0..r2).
use open_sbsar::{Instance, Package, Parameters, Renderer, Value};

fn fnv(data: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut h = std::hash::DefaultHasher::new();
    h.write(data);
    h.finish() ^ ((crc32fast::hash(data) as u64) << 17)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let size: i32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(7);
    let mode = args.get(2).map_or("cpu", String::as_str);
    let package = match Package::open(path) {
        Ok(p) => p,
        Err(e) => {
            println!("{path}\topen error\t{e}");
            return;
        }
    };
    let mut renderer = if mode.ends_with("gpu") {
        match Renderer::new_gpu() {
            Ok(r) => r,
            Err(e) => {
                println!("{path}\tgpu error\t{e}");
                std::process::exit(2);
            }
        }
    } else {
        Renderer::new_cpu()
    };
    for (g, graph) in package.graphs().iter().enumerate() {
        let mut params = Parameters::new();
        params.set("$outputsize", Value::Int(vec![size, size]));
        let mut instance = Instance::new(graph);
        let seeds: &[i32] = if mode.starts_with("incr") { &[0, 1, 0] } else { &[0] };
        for (r, &seed) in seeds.iter().enumerate() {
            params.set("$randomseed", Value::Int(vec![seed]));
            let t = std::time::Instant::now();
            let res = if mode.starts_with("incr") { instance.render(&mut renderer, graph, &params, None) } else { renderer.render(graph, &params, None) };
            let dt = t.elapsed().as_secs_f64();
            match res {
                Ok(outs) => {
                    for o in outs {
                        println!("{path}\tg{g}\tr{r}\t{}\t{}x{}x{}\t{:?}\t{:016x}\t{dt:.2}", o.identifier, o.width, o.height, o.channels, o.format, fnv(&o.data));
                        // HASH_DUMP=DIR: the output's values as raw little-endian f32 (DIR/<identifier>.f32)
                        if let Ok(dir) = std::env::var("HASH_DUMP") {
                            let bytes: Vec<u8> = o.as_f32().iter().flat_map(|v| v.to_le_bytes()).collect();
                            let _ = std::fs::create_dir_all(&dir);
                            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{}.f32", o.identifier)), bytes);
                        }
                    }
                }
                Err(e) => println!("{path}\tg{g}\tr{r}\trender error\t{e}"),
            }
        }
    }
}
