//! Research scan: per file, the FX-Maps drawing Gaussian patterns and the pixel processors
//! calling exp (function op 42), the nodes whose GPU form uses expf.rs.
//! scan_exp LIST (one .sbsar path per line); prints "gaussian_fxmaps pp_exp path" for files with any.
use open_sbsar::{package, program::Program, vm::Func};

fn main() {
    let list = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    for path in list.lines().filter(|l| !l.is_empty()) {
        let Ok((b, _)) = package::load_path(std::path::Path::new(path)) else { continue };
        let Ok(p) = Program::parse(b) else { continue };
        let gauss = p.nodes.iter().filter(|n| n.op == 0x08 && open_sbsar::fxmap::pattern_kinds(&p, n.data).contains(&4)).count();
        let exp = p.nodes.iter().filter(|n| n.op == 0x28 && n.flags >> 16 == 0 && Func::decode(&p, n.data).ins.iter().any(|i| i.op == 42)).count();
        if gauss + exp > 0 {
            println!("{gauss} {exp} {path}");
        }
    }
}
