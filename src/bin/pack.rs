use anyhow::{Result, ensure};
use std::path::PathBuf;
fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(
        args.len() == 3,
        "Usage: pack INPUT.exe model.safetensors OUTPUT.exe"
    );
    real_or_ai::package::pack(&args[0], &args[1], &args[2])?;
    println!("Packaged {} bytes", std::fs::metadata(&args[2])?.len());
    Ok(())
}
