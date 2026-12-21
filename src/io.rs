//! Zero-dependency binary tensor archive (`LEWM` format) for loading PyTorch weights and fixtures.
//!
//! Layout (all little-endian):
//! - Magic: `b"LEWM0001"` (8 bytes)
//! - `num_tensors: u32`
//! - Repeated `num_tensors` times:
//!   - `name_len: u32`, followed by UTF-8 `name` bytes
//!   - `ndim: u32`, followed by `ndim` × `u32` shape dimensions
//!   - `numel` × `f32` (little-endian IEEE 754)

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::tensor::Tensor;

const MAGIC: &[u8; 8] = b"LEWM0001";

/// Named collection of tensors (equivalent to a PyTorch `state_dict`).
#[derive(Debug, Default, Clone)]
pub struct StateDict {
    pub tensors: BTreeMap<String, Tensor>,
}

impl StateDict {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, tensor: Tensor) {
        self.tensors.insert(name.into(), tensor);
    }

    pub fn get(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("Missing tensor '{name}' in StateDict"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn save_to_file(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        w.write_all(&(self.tensors.len() as u32).to_le_bytes())?;
        for (name, tensor) in &self.tensors {
            let name_bytes = name.as_bytes();
            w.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
            w.write_all(name_bytes)?;
            w.write_all(&(tensor.shape.len() as u32).to_le_bytes())?;
            for &d in &tensor.shape {
                w.write_all(&(d as u32).to_le_bytes())?;
            }
            for &v in &tensor.data {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()
    }

    pub fn load_from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut remaining = file.metadata()?.len();
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid LEWM tensor dimensions or length",
            )
        };
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid LEWM tensor archive magic",
            ));
        }
        let num_tensors = read_u32(&mut r)? as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..num_tensors {
            let name_len = read_u32(&mut r)? as usize;
            if name_len > 4096 {
                return Err(invalid());
            }
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf)?;
            let name = String::from_utf8(name_buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let ndim = read_u32(&mut r)? as usize;
            if ndim > 32 {
                return Err(invalid());
            }
            let mut shape = Vec::with_capacity(ndim);
            let mut numel = 1usize;
            for _ in 0..ndim {
                let d = read_u32(&mut r)? as usize;
                shape.push(d);
                numel = numel.checked_mul(d).ok_or_else(invalid)?;
            }
            let bytes = numel
                .checked_mul(4)
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(invalid)?;
            remaining = remaining.checked_sub(bytes as u64).ok_or_else(invalid)?;
            let mut raw = vec![0u8; bytes];
            r.read_exact(&mut raw)?;
            let data: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            tensors.insert(name, Tensor::from_vec(data, shape));
        }
        Ok(Self { tensors })
    }
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}
