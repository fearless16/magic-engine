use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::tensor::Tensor;

const MAGIC: [u8; 8] = *b"MAGICENG";
const VERSION: u32 = 1;
const F32_BYTES: u64 = 4;

#[derive(Debug, Clone)]
pub struct NamedTensor {
    pub name: String,
    pub tensor: Tensor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorIndexEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub byte_len: u64,
}

struct TensorMetadata {
    name: String,
    shape: Vec<usize>,
    element_count: usize,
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

    let tensor_count = read_header(&mut reader)?;

    let mut tensors = Vec::with_capacity(tensor_count);

    for _ in 0..tensor_count {
        tensors.push(read_tensor(&mut reader)?);
    }

    Ok(tensors)
}

pub fn scan_model(path: &Path) -> io::Result<Vec<TensorIndexEntry>> {
    let file = File::open(path)?;

    let file_len = file.metadata()?.len();

    let mut reader = BufReader::new(file);

    let tensor_count = read_header(&mut reader)?;

    let mut entries = Vec::with_capacity(tensor_count);

    for _ in 0..tensor_count {
        let metadata = read_tensor_metadata(&mut reader)?;

        /*
        At this exact position the tensor's
        raw f32 data begins.

        We record the position instead of
        reading the weight bytes.
        */
        let data_offset = reader.stream_position()?;

        let element_count = u64::try_from(metadata.element_count)
            .map_err(|_| invalid_data("tensor element count does not fit u64"))?;

        let byte_len = element_count
            .checked_mul(F32_BYTES)
            .ok_or_else(|| invalid_data("tensor byte length overflow"))?;

        let data_end = data_offset
            .checked_add(byte_len)
            .ok_or_else(|| invalid_data("tensor data offset overflow"))?;

        if data_end > file_len {
            return Err(invalid_data("tensor data extends past end of file"));
        }

        entries.push(TensorIndexEntry {
            name: metadata.name,
            shape: metadata.shape,
            data_offset,
            byte_len,
        });

        /*
        Skip over the raw weight bytes.

        No f32 values are decoded here.
        */
        reader.seek(SeekFrom::Start(data_end))?;
    }

    Ok(entries)
}

fn read_header<R: Read>(reader: &mut R) -> io::Result<usize> {
    let mut magic = [0_u8; 8];

    reader.read_exact(&mut magic)?;

    if magic != MAGIC {
        return Err(invalid_data("invalid magic-engine model file"));
    }

    let version = read_u32(reader)?;

    if version != VERSION {
        return Err(invalid_data("unsupported model version"));
    }

    usize::try_from(read_u32(reader)?).map_err(|_| invalid_data("tensor count does not fit usize"))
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
    let metadata = read_tensor_metadata(reader)?;

    let mut data = Vec::with_capacity(metadata.element_count);

    for _ in 0..metadata.element_count {
        data.push(read_f32(reader)?);
    }

    Ok(NamedTensor {
        name: metadata.name,
        tensor: Tensor::new(&metadata.shape, data),
    })
}

fn read_tensor_metadata<R: Read>(reader: &mut R) -> io::Result<TensorMetadata> {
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

    Ok(TensorMetadata {
        name,
        shape,
        element_count,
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
    use std::fs::OpenOptions;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FILE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_model_path() -> std::path::PathBuf {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!("magic-engine-{}-{id}.mge", std::process::id(),))
    }

    fn test_tensors() -> Vec<NamedTensor> {
        vec![
            NamedTensor {
                name: "embedding.weight".to_string(),

                tensor: Tensor::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            },
            NamedTensor {
                name: "norm.weight".to_string(),

                tensor: Tensor::new(&[2], vec![5.0, 6.0]),
            },
        ]
    }

    #[test]
    fn model_file_round_trip_works() {
        let path = temp_model_path();

        write_model(&path, &test_tensors()).expect("failed to write model");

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

    #[test]
    fn model_index_scans_tensor_metadata() {
        let path = temp_model_path();

        write_model(&path, &test_tensors()).expect("failed to write model");

        let entries = scan_model(&path).expect("failed to scan model");

        fs::remove_file(&path).expect("failed to remove test model");

        assert_eq!(entries.len(), 2);

        assert_eq!(entries[0].name, "embedding.weight");

        assert_eq!(entries[0].shape, vec![2, 2]);

        assert_eq!(entries[0].byte_len, 16);

        assert!(entries[0].data_offset > 0);

        assert_eq!(entries[1].name, "norm.weight");

        assert_eq!(entries[1].shape, vec![2]);

        assert_eq!(entries[1].byte_len, 8);

        assert!(entries[1].data_offset > entries[0].data_offset);
    }

    #[test]
    fn model_index_rejects_truncated_tensor_data() {
        let path = temp_model_path();

        write_model(&path, &test_tensors()).expect("failed to write model");

        let file_len = fs::metadata(&path).expect("failed to inspect model").len();

        let file = OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("failed to open model");

        file.set_len(file_len - 1)
            .expect("failed to truncate model");

        let error = scan_model(&path).expect_err("truncated model should fail");

        fs::remove_file(&path).expect("failed to remove test model");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        assert_eq!(error.to_string(), "tensor data extends past end of file");
    }
}
