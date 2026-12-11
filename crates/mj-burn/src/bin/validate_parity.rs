use mj_burn::validation::{Result, fixture, parity};
use std::path::Path;
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice(){
 [cmd,dir] if cmd=="fixture"=>fixture::create(dir.as_ref()),
 [cmd,dir,backend,index,out,rest @ ..] if cmd=="snapshot" && rest.len()<=1=>{
 let dir=Path::new(dir);let cp=rest.first().map(std::path::PathBuf::from).unwrap_or_else(||dir.join("initial"));
 parity::save(out.as_ref(),&parity::snapshot(dir,parity::kind(backend,index)?,&cp)?)
 }
 [cmd,a,b,j,c,rest @ ..] if cmd=="compare" && (rest.is_empty()||rest.len()==2)=>{
 let (atol,rtol)=if rest.is_empty(){(1e-5,1e-4)}else{(rest[0].parse()?,rest[1].parse()?)};
 parity::report(&parity::load(a.as_ref())?,&parity::load(b.as_ref())?,j.as_ref(),c.as_ref(),atol,rtol)
 }
 _=>Err("expected fixture DIR | snapshot DIR cpu|cuda INDEX OUTPUT [CHECKPOINT] | compare REF CAND JSON CSV [ATOL RTOL]".into())
 }
}
