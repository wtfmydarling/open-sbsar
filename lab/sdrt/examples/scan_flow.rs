//! Research scan: per file, the pixel processors whose function writes variables (op 7) or
//! loops (op 11), the cases that need the GPU generator's control-flow form.
//! scan_flow LIST (one .sbsar path per line); prints "count instructions path" for files with any.
use open_sbsar::{package, program::Program, vm::Func};

fn main() {
    let list = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    for path in list.lines().filter(|l| !l.is_empty()) {
        let Ok((b, _)) = package::load_path(std::path::Path::new(path)) else { continue };
        let Ok(p) = Program::parse(b) else { continue };
        let (mut count, mut ins) = (0, 0);
        for n in p.nodes.iter().filter(|n| n.op == 0x28 && n.flags >> 16 == 0) {
            let f = Func::decode(&p, n.data);
            if f.ins.iter().any(|i| i.op == 7 || i.op == 11) {
                count += 1;
                ins += f.ins.len();
            }
        }
        if count > 0 {
            println!("{count} {ins} {path}");
        }
    }
}
