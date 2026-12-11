use mj_burn::validation::{Result, fixture};
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, dir] if cmd == "fixture" => fixture::create(dir.as_ref()),
        _ => Err("expected fixture DIR".into()),
    }
}
