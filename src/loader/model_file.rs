use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::tensor::Tensor;

const MAGIC: [u8; 8] = *b"MAGICENG";
const VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct NamedTensor {
    pub name: String,
    pub tensor: Tensor,
}

pub fn write_model(path: &Path, tensors: &[NamedTensor]) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    writer.write_all(&MAGIC)?;
    write_u32(&mut writer, VERSION)?;

    let tensor_count =
        u32::try_from(tensors.len()).map_err(|_| invalid_data("too many tensors"))?;

    write_u32(&mut writer, tensor_count)?;

    for named in tensors {
        write_tensor(&mut writer, named)?;
    }

    writer.flush()
}

pub fn read_model(path: &Path) -> io::Result<Vec<NamedTensor>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0_u8; 8];
    reader.read_exact(&mut magic)?;

    if magic != MAGIC {
        return Err(invalid_data("invalid magic-engine model file"));
    }

    let version = read_u32(&mut reader)?;

    if version != VERSION {
        return Err(invalid_data("unsupported model version"));
    }

    let tensor_count = usize::try_from(read_u32(&mut reader)?)
        .map_err(|_| invalid_data("tensor count does not fit usize"))?;

    let mut tensors = Vec::with_capacity(tensor_count);

    for _ in 0..tensor_count {
        tensors.push(read_tensor(&mut reader)?);
    }

    Ok(tensors)
}

fn write_tensor<W: Write>(writer: &mut W, named: &NamedTensor) -> io::Result<()> {
    if named.name.is_empty() {
        return Err(invalid_data("tensor name must not be empty"));
    }

    let name_bytes = named.name.as_bytes();

    let name_len =
        u32::try_from(name_bytes.len()).map_err(|_| invalid_data("tensor name is too long"))?;

    write_u32(writer, name_len)?;
    writer.write_all(name_bytes)?;

    let rank = u32::try_from(named.tensor.shape.len())
        .map_err(|_| invalid_data("tensor rank is too large"))?;

    write_u32(writer, rank)?;

    for &dim in &named.tensor.shape {
        let dim = u64::try_from(dim).map_err(|_| invalid_data("tensor dimension is too large"))?;

        write_u64(writer, dim)?;
    }

    let element_count = u64::try_from(named.tensor.data.len())
        .map_err(|_| invalid_data("tensor element count is too large"))?;

    write_u64(writer, element_count)?;

    for &value in &named.tensor.data {
        writer.write_all(&value.to_le_bytes())?;
    }

    Ok(())
}

fn read_tensor<R: Read>(reader: &mut R) -> io::Result<NamedTensor> {
    let name_len = usize::try_from(read_u32(reader)?)
        .map_err(|_| invalid_data("tensor name length does not fit usize"))?;

    if name_len == 0 {
        return Err(invalid_data("tensor name must not be empty"));
    }

    let mut name_bytes = vec![0_u8; name_len];

    reader.read_exact(&mut name_bytes)?;

    let name = String::from_utf8(name_bytes)
        .map_err(|_| invalid_data("tensor name is not valid UTF-8"))?;

    let rank = usize::try_from(read_u32(reader)?)
        .map_err(|_| invalid_data("tensor rank does not fit usize"))?;

    let mut shape = Vec::with_capacity(rank);

    for _ in 0..rank {
        let dim = usize::try_from(read_u64(reader)?)
            .map_err(|_| invalid_data("tensor dimension does not fit usize"))?;

        shape.push(dim);
    }

    let element_count = usize::try_from(read_u64(reader)?)
        .map_err(|_| invalid_data("tensor element count does not fit usize"))?;

    let expected_count = shape
        .iter()
        .try_fold(1_usize, |total, &dim| total.checked_mul(dim))
        .ok_or_else(|| invalid_data("tensor shape overflow"))?;

    if expected_count != element_count {
        return Err(invalid_data("tensor shape and element count mismatch"));
    }

    let mut data = Vec::with_capacity(element_count);

    for _ in 0..element_count {
        data.push(read_f32(reader)?);
    }

    Ok(NamedTensor {
        name,
        tensor: Tensor::new(&shape, data),
    })
}

fn write_u32<W: Write>(writer: &mut W, value: u32) -> io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

fn write_u64<W: Write>(writer: &mut W, value: u64) -> io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut bytes = [0_u8; 4];

    reader.read_exact(&mut bytes)?;

    Ok(u32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut bytes = [0_u8; 8];

    reader.read_exact(&mut bytes)?;

    Ok(u64::from_le_bytes(bytes))
}

fn read_f32<R: Read>(reader: &mut R) -> io::Result<f32> {
    let mut bytes = [0_u8; 4];

    reader.read_exact(&mut bytes)?;

    Ok(f32::from_le_bytes(bytes))
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> std::path::PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!("magic-engine-{}-{id}.mge", std::process::id(),))
    }

    #[test]
    fn model_file_round_trip_works() {
        let path = temp_model_path();

        let tensors = vec![
            NamedTensor {
                name: "embedding.weight".to_string(),

                tensor: Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            },
            NamedTensor {
                name: "norm.weight".to_string(),

                tensor: Tensor::new(&[2], vec![5.0, 6.0]),
            },
        ];

        write_model(&path, &tensors).expect("failed to write model");

        let loaded = read_model(&path).expect("failed to read model");

        fs::remove_file(&path).expect("failed to remove test model");

        assert_eq!(loaded.len(), 2);

        assert_eq!(loaded[0].name, "embedding.weight");

        assert_eq!(loaded[0].tensor.shape, vec![2, 2]);

        assert_eq!(loaded[0].tensor.data, vec![1.0, 2.0, 3.0, 4.0,]);

        assert_eq!(loaded[1].name, "norm.weight");

        assert_eq!(loaded[1].tensor.shape, vec![2]);

        assert_eq!(loaded[1].tensor.data, vec![5.0, 6.0]);
    }

    #[test]
    fn model_file_rejects_bad_magic() {
        let path = temp_model_path();

        fs::write(&path, b"NOTMODEL").expect("failed to write test file");

        let error = read_model(&path).expect_err("invalid model should fail");

        fs::remove_file(&path).expect("failed to remove test file");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
}
