use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub const MAGIC: &[u8; 16] = b"REALAI_MODEL_V1!";
pub const SHA256: &str = "4f5d0d4e8e6475faccca9385a2869648bb1f18d3f64c0239ad2bca909d3adc50";
pub const MODEL_SIZE: u64 = 343223968;

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    // The application maps its own executable (immutable during execution), or
    // a trusted local developer model. We never mmap uploaded image files.
    Ok(unsafe { MmapOptions::new().map(&file)? })
}

pub fn embedded_model(bytes: &[u8]) -> Result<&[u8]> {
    let footer = 24usize;
    ensure!(bytes.len() >= footer, "Incorrect executable footer");
    let end = bytes.len() - footer;
    if &bytes[end + 8..] != MAGIC {
        bail!("Model is not embedded; use the official packaged executable");
    }
    let size = u64::from_le_bytes(bytes[end..end + 8].try_into()?);
    ensure!(size == MODEL_SIZE, "Incorrect model size");
    let size = usize::try_from(size)?;
    ensure!(size <= end, "Model offset is outside executable");
    Ok(&bytes[end - size..end])
}

pub fn pack(binary: &Path, weights: &Path, output: &Path) -> Result<()> {
    ensure!(
        binary != output && weights != output,
        "Output must be a new file"
    );
    let mapped = map_file(weights)?;
    ensure!(
        mapped.len() as u64 == MODEL_SIZE,
        "Unexpected model size: {}",
        mapped.len()
    );
    ensure!(sha256(&mapped) == SHA256, "Weight SHA-256 mismatch");
    let mut source = File::open(binary)?;
    let mut signature = [0; 2];
    source.read_exact(&mut signature)?;
    ensure!(&signature == b"MZ", "Expected a Windows executable");
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    out.write_all(&signature)?;
    std::io::copy(&mut source, &mut out)?;
    out.write_all(&mapped)?;
    out.write_all(&MODEL_SIZE.to_le_bytes())?;
    out.write_all(MAGIC)?;
    out.sync_all()?;
    Ok(())
}
