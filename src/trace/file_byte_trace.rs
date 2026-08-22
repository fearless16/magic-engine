use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;

use crate::loader::gguf::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GgufFileIndex, GgufTensorInfo,
};
use crate::loader::model_file::{TensorDType, TensorIndexEntry};
use crate::trace::byte_trace::{self, RequiredByteRegion, TokenContext};

const F32_BYTES: u64 = 4;
const F16_BYTES: u64 = 2;
const Q8_SCALE_BYTES: u64 = 4;
const GGUF_Q8_0_BLOCK_ELEMENTS: u64 = 32;
const GGUF_Q8_0_BLOCK_BYTES: u64 = 34;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileByteRegion {
    pub tensor: String,
    pub file_offset: u64,
    pub bytes: u64,
}

impl FileByteRegion {
    pub fn end_offset(&self) -> u64 {
        self.file_offset
            .checked_add(self.bytes)
            .expect("file byte region overflow")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenRequiredBytesReport {
    pub token: TokenContext,
    pub logical_regions: Vec<RequiredByteRegion>,
    pub file_regions: Vec<FileByteRegion>,
    pub logical_bytes: u64,
    pub file_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufReuseReport {
    pub token_count: usize,
    pub first_token_file_bytes: u64,
    pub cumulative_file_bytes: u64,
    pub unique_file_bytes: u64,
    pub repeated_file_bytes: u64,
    pub new_bytes_after_first_token: u64,
    pub all_token_region_sets_identical: bool,
}

impl GgufReuseReport {
    pub fn aggregate_reuse_percent(&self) -> f64 {
        if self.cumulative_file_bytes == 0 {
            return 0.0;
        }

        self.repeated_file_bytes as f64 * 100.0 / self.cumulative_file_bytes as f64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRegionPattern {
    Stable,
    Variable,
    Intermittent,
}

impl TensorRegionPattern {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Variable => "variable",
            Self::Intermittent => "intermittent",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorAccessPattern {
    pub tensor: String,
    pub total_tokens: usize,
    pub touched_tokens: usize,
    pub token_mask: Vec<bool>,
    pub region_pattern: TensorRegionPattern,
}

impl TensorAccessPattern {
    pub fn frequency_percent(&self) -> f64 {
        if self.total_tokens == 0 {
            return 0.0;
        }

        self.touched_tokens as f64 * 100.0 / self.total_tokens as f64
    }

    pub fn is_every_token(&self) -> bool {
        self.total_tokens > 0 && self.touched_tokens == self.total_tokens
    }
}

pub fn map_required_regions(
    index: &[TensorIndexEntry],
    logical_regions: &[RequiredByteRegion],
) -> io::Result<Vec<FileByteRegion>> {
    let entries = build_entry_map(index)?;

    let mut file_regions = Vec::new();

    for logical in logical_regions {
        let entry = entries.get(logical.tensor.as_str()).ok_or_else(|| {
            invalid_data(format!(
                "byte trace references tensor missing from model index: {}",
                logical.tensor
            ))
        })?;

        validate_logical_region(entry, logical)?;

        match entry.dtype {
            TensorDType::F32 => {
                map_f32_region(entry, logical, &mut file_regions)?;
            }

            TensorDType::Q8 => {
                map_q8_region(entry, logical, &mut file_regions)?;
            }
        }
    }

    Ok(merge_file_regions(file_regions))
}

pub fn map_required_regions_gguf(
    index: &GgufFileIndex,
    logical_regions: &[RequiredByteRegion],
) -> io::Result<Vec<FileByteRegion>> {
    let mut file_regions = Vec::new();

    for logical in logical_regions {
        let source_name = gguf_source_tensor_name(index, &logical.tensor)?;

        let info = index.tensor(&source_name).ok_or_else(|| {
            invalid_data(format!(
                "GGUF byte trace mapping references missing source tensor: runtime={} source={source_name}",
                logical.tensor
            ))
        })?;

        validate_gguf_logical_region(info, logical)?;

        match info.ggml_type {
            GGML_TYPE_F32 => {
                map_gguf_dense_region(info, logical, F32_BYTES, &mut file_regions)?;
            }

            GGML_TYPE_F16 => {
                map_gguf_dense_region(info, logical, F16_BYTES, &mut file_regions)?;
            }

            GGML_TYPE_Q8_0 => {
                map_gguf_q8_0_region(info, logical, &mut file_regions)?;
            }

            ggml_type => {
                return Err(unsupported(format!(
                    "GGUF byte trace mapping does not support ggml type {ggml_type}: {}",
                    info.name
                )));
            }
        }
    }

    Ok(merge_file_regions(file_regions))
}

pub fn gguf_regions_for_token(
    index: &GgufFileIndex,
    token_index: usize,
) -> io::Result<Vec<FileByteRegion>> {
    let logical_regions = byte_trace::unique_regions_for_token(token_index);

    map_required_regions_gguf(index, &logical_regions)
}

pub fn required_gguf_file_bytes_for_token(
    index: &GgufFileIndex,
    token_index: usize,
) -> io::Result<u64> {
    let regions = gguf_regions_for_token(index, token_index)?;

    total_file_bytes(&regions)
}

pub fn build_gguf_token_report(
    index: &GgufFileIndex,
    token: TokenContext,
) -> io::Result<TokenRequiredBytesReport> {
    let logical_regions = byte_trace::unique_regions_for_token(token.token_index);

    let logical_bytes = total_logical_bytes(&logical_regions)?;

    let file_regions = map_required_regions_gguf(index, &logical_regions)?;

    let file_bytes = total_file_bytes(&file_regions)?;

    Ok(TokenRequiredBytesReport {
        token,
        logical_regions,
        file_regions,
        logical_bytes,
        file_bytes,
    })
}

pub fn build_gguf_token_reports(
    index: &GgufFileIndex,
) -> io::Result<Vec<TokenRequiredBytesReport>> {
    byte_trace::tokens()
        .into_iter()
        .map(|token| build_gguf_token_report(index, token))
        .collect()
}

pub fn build_gguf_reuse_report(index: &GgufFileIndex) -> io::Result<GgufReuseReport> {
    let reports = build_gguf_token_reports(index)?;

    if reports.is_empty() {
        return Ok(GgufReuseReport {
            token_count: 0,
            first_token_file_bytes: 0,
            cumulative_file_bytes: 0,
            unique_file_bytes: 0,
            repeated_file_bytes: 0,
            new_bytes_after_first_token: 0,
            all_token_region_sets_identical: false,
        });
    }

    let first_token_file_bytes = reports[0].file_bytes;

    let cumulative_file_bytes = reports.iter().try_fold(0_u64, |total, report| {
        total
            .checked_add(report.file_bytes)
            .ok_or_else(|| invalid_data("cumulative GGUF byte demand overflow"))
    })?;

    let all_regions = reports
        .iter()
        .flat_map(|report| report.file_regions.iter().cloned())
        .collect::<Vec<_>>();

    let unique_regions = merge_file_regions(all_regions);
    let unique_file_bytes = total_file_bytes(&unique_regions)?;

    let repeated_file_bytes = cumulative_file_bytes
        .checked_sub(unique_file_bytes)
        .ok_or_else(|| invalid_data("GGUF repeated-byte accounting underflow"))?;

    let new_bytes_after_first_token = unique_file_bytes
        .checked_sub(first_token_file_bytes)
        .ok_or_else(|| invalid_data("GGUF post-first-token byte accounting underflow"))?;

    let first_regions = &reports[0].file_regions;

    let all_token_region_sets_identical = reports
        .iter()
        .skip(1)
        .all(|report| report.file_regions.as_slice() == first_regions.as_slice());

    Ok(GgufReuseReport {
        token_count: reports.len(),
        first_token_file_bytes,
        cumulative_file_bytes,
        unique_file_bytes,
        repeated_file_bytes,
        new_bytes_after_first_token,
        all_token_region_sets_identical,
    })
}

pub fn print_gguf_reuse_report(index: &GgufFileIndex) -> io::Result<()> {
    let report = build_gguf_reuse_report(index)?;

    println!();
    println!("GGUF cross-token reuse");
    println!("======================");

    if report.token_count == 0 {
        println!("no token-scoped byte trace events");
        return Ok(());
    }

    println!("token steps                 : {}", report.token_count);
    println!(
        "first-token GGUF bytes      : {}",
        report.first_token_file_bytes
    );
    println!(
        "cumulative GGUF byte demand : {}",
        report.cumulative_file_bytes
    );
    println!("unique GGUF bytes across all: {}", report.unique_file_bytes);
    println!(
        "repeated GGUF byte demand   : {}",
        report.repeated_file_bytes
    );
    println!(
        "new bytes after token 0     : {}",
        report.new_bytes_after_first_token
    );
    println!(
        "aggregate reuse             : {:.2}%",
        report.aggregate_reuse_percent()
    );
    println!(
        "exact region sets identical : {}",
        if report.all_token_region_sets_identical {
            "YES"
        } else {
            "NO"
        }
    );

    if report.token_count > 1 && report.all_token_region_sets_identical {
        println!("subsequent-token byte reuse : 100.00%");
    }

    Ok(())
}

pub fn print_required_gguf_model_bytes(index: &GgufFileIndex) -> io::Result<()> {
    let reports = build_gguf_token_reports(index)?;

    println!();
    println!("required GGUF bytes by token");
    println!("============================");

    if reports.is_empty() {
        println!("no token-scoped byte trace events");
        return Ok(());
    }

    for report in &reports {
        println!();
        println!(
            "TOKEN {} input_token={}",
            report.token.token_index, report.token.token_id
        );

        println!();
        println!("  logical runtime tensor bytes");

        for region in &report.logical_regions {
            println!(
                "    {}: {}..{} bytes={}",
                region.tensor,
                region.tensor_offset,
                region.end_offset(),
                region.bytes
            );
        }

        println!();
        println!("  required original GGUF bytes");

        for region in &report.file_regions {
            println!(
                "    {}: {}..{} bytes={}",
                region.tensor,
                region.file_offset,
                region.end_offset(),
                region.bytes
            );
        }

        println!();
        println!("  unique logical runtime bytes: {}", report.logical_bytes);
        println!("  required GGUF payload bytes : {}", report.file_bytes);
    }

    Ok(())
}

fn gguf_source_tensor_name(index: &GgufFileIndex, runtime_name: &str) -> io::Result<String> {
    if index.tensor(runtime_name).is_some() {
        return Ok(runtime_name.to_string());
    }

    let source_name = match runtime_name {
        "tok_embeddings.weight" => "token_embd.weight".to_string(),

        "model.norm.weight" => "output_norm.weight".to_string(),

        "lm_head.weight" => {
            if index.tensor("output.weight").is_some() {
                "output.weight".to_string()
            } else {
                "token_embd.weight".to_string()
            }
        }

        _ => gguf_layer_tensor_name(runtime_name)?,
    };

    if index.tensor(&source_name).is_none() {
        return Err(invalid_data(format!(
            "runtime tensor {runtime_name} maps to missing GGUF tensor {source_name}"
        )));
    }

    Ok(source_name)
}

fn gguf_layer_tensor_name(runtime_name: &str) -> io::Result<String> {
    let rest = runtime_name.strip_prefix("layers.").ok_or_else(|| {
        invalid_data(format!(
            "no GGUF source mapping exists for runtime tensor: {runtime_name}"
        ))
    })?;

    let (layer, suffix) = rest.split_once('.').ok_or_else(|| {
        invalid_data(format!(
            "invalid canonical layer tensor name: {runtime_name}"
        ))
    })?;

    layer.parse::<usize>().map_err(|_| {
        invalid_data(format!(
            "invalid layer number in canonical tensor name: {runtime_name}"
        ))
    })?;

    let gguf_suffix = match suffix {
        "attn.norm.weight" => "attn_norm.weight",
        "attn.q_proj.weight" => "attn_q.weight",
        "attn.k_proj.weight" => "attn_k.weight",
        "attn.v_proj.weight" => "attn_v.weight",
        "attn.o_proj.weight" => "attn_output.weight",
        "ffn.norm.weight" => "ffn_norm.weight",
        "ffn.gate.weight" => "ffn_gate.weight",
        "ffn.up.weight" => "ffn_up.weight",
        "ffn.down.weight" => "ffn_down.weight",

        _ => {
            return Err(invalid_data(format!(
                "no GGUF layer mapping exists for runtime tensor: {runtime_name}"
            )));
        }
    };

    Ok(format!("blk.{layer}.{gguf_suffix}"))
}

fn validate_gguf_logical_region(
    info: &GgufTensorInfo,
    logical: &RequiredByteRegion,
) -> io::Result<()> {
    if logical.bytes == 0 {
        return Err(invalid_data(format!(
            "logical byte region for {} must not be empty",
            logical.tensor
        )));
    }

    if !logical.tensor_offset.is_multiple_of(F32_BYTES) {
        return Err(invalid_data(format!(
            "logical byte offset for {} is not f32 aligned: {}",
            logical.tensor, logical.tensor_offset
        )));
    }

    if !logical.bytes.is_multiple_of(F32_BYTES) {
        return Err(invalid_data(format!(
            "logical byte length for {} is not f32 aligned: {}",
            logical.tensor, logical.bytes
        )));
    }

    let logical_end = logical
        .tensor_offset
        .checked_add(logical.bytes)
        .ok_or_else(|| {
            invalid_data(format!(
                "logical byte range overflow for {}",
                logical.tensor
            ))
        })?;

    let resident_bytes = info
        .element_count()?
        .checked_mul(F32_BYTES)
        .ok_or_else(|| {
            invalid_data(format!(
                "GGUF runtime tensor byte size overflow: {}",
                info.name
            ))
        })?;

    if logical_end > resident_bytes {
        return Err(invalid_data(format!(
            "logical byte range for {} exceeds GGUF runtime tensor size: end={} resident_bytes={resident_bytes}",
            logical.tensor, logical_end
        )));
    }

    Ok(())
}

fn map_gguf_dense_region(
    info: &GgufTensorInfo,
    logical: &RequiredByteRegion,
    storage_bytes_per_element: u64,
    output: &mut Vec<FileByteRegion>,
) -> io::Result<()> {
    let first_element = logical.tensor_offset / F32_BYTES;
    let required_elements = logical.bytes / F32_BYTES;

    let relative_offset = first_element
        .checked_mul(storage_bytes_per_element)
        .ok_or_else(|| {
            invalid_data(format!(
                "GGUF source byte offset overflow for {}",
                info.name
            ))
        })?;

    let source_bytes = required_elements
        .checked_mul(storage_bytes_per_element)
        .ok_or_else(|| {
            invalid_data(format!(
                "GGUF source byte length overflow for {}",
                info.name
            ))
        })?;

    let file_offset = info
        .data_offset
        .checked_add(relative_offset)
        .ok_or_else(|| invalid_data(format!("GGUF file byte offset overflow for {}", info.name)))?;

    let file_end = file_offset
        .checked_add(source_bytes)
        .ok_or_else(|| invalid_data(format!("GGUF file byte range overflow for {}", info.name)))?;

    let tensor_range = info.file_range()?;

    if file_end > tensor_range.end {
        return Err(invalid_data(format!(
            "mapped GGUF range exceeds tensor payload for {}",
            info.name
        )));
    }

    output.push(FileByteRegion {
        tensor: info.name.clone(),
        file_offset,
        bytes: source_bytes,
    });

    Ok(())
}

fn map_gguf_q8_0_region(
    info: &GgufTensorInfo,
    logical: &RequiredByteRegion,
    output: &mut Vec<FileByteRegion>,
) -> io::Result<()> {
    let element_count = info.element_count()?;

    if !element_count.is_multiple_of(GGUF_Q8_0_BLOCK_ELEMENTS) {
        return Err(invalid_data(format!(
            "GGUF Q8_0 tensor element count is not block aligned: {}",
            info.name
        )));
    }

    let first_element = logical.tensor_offset / F32_BYTES;
    let required_elements = logical.bytes / F32_BYTES;

    let last_element = first_element
        .checked_add(required_elements)
        .ok_or_else(|| {
            invalid_data(format!(
                "GGUF Q8_0 logical element range overflow for {}",
                info.name
            ))
        })?;

    let first_block = first_element / GGUF_Q8_0_BLOCK_ELEMENTS;
    let last_block = last_element.div_ceil(GGUF_Q8_0_BLOCK_ELEMENTS);

    let block_count = last_block.checked_sub(first_block).ok_or_else(|| {
        invalid_data(format!("GGUF Q8_0 block range underflow for {}", info.name))
    })?;

    let relative_offset = first_block
        .checked_mul(GGUF_Q8_0_BLOCK_BYTES)
        .ok_or_else(|| {
            invalid_data(format!(
                "GGUF Q8_0 source offset overflow for {}",
                info.name
            ))
        })?;

    let source_bytes = block_count
        .checked_mul(GGUF_Q8_0_BLOCK_BYTES)
        .ok_or_else(|| {
            invalid_data(format!(
                "GGUF Q8_0 source byte length overflow for {}",
                info.name
            ))
        })?;

    let file_offset = info
        .data_offset
        .checked_add(relative_offset)
        .ok_or_else(|| invalid_data(format!("GGUF Q8_0 file offset overflow for {}", info.name)))?;

    let file_end = file_offset
        .checked_add(source_bytes)
        .ok_or_else(|| invalid_data(format!("GGUF Q8_0 file range overflow for {}", info.name)))?;

    let tensor_range = info.file_range()?;

    if file_end > tensor_range.end {
        return Err(invalid_data(format!(
            "mapped GGUF Q8_0 range exceeds tensor payload for {}",
            info.name
        )));
    }

    output.push(FileByteRegion {
        tensor: info.name.clone(),
        file_offset,
        bytes: source_bytes,
    });

    Ok(())
}

pub fn regions_for_token(
    index: &[TensorIndexEntry],
    token_index: usize,
) -> io::Result<Vec<FileByteRegion>> {
    let logical_regions = byte_trace::unique_regions_for_token(token_index);

    map_required_regions(index, &logical_regions)
}

pub fn required_file_bytes_for_token(
    index: &[TensorIndexEntry],
    token_index: usize,
) -> io::Result<u64> {
    let regions = regions_for_token(index, token_index)?;

    total_file_bytes(&regions)
}

pub fn total_file_bytes(regions: &[FileByteRegion]) -> io::Result<u64> {
    regions.iter().try_fold(0_u64, |total, region| {
        total
            .checked_add(region.bytes)
            .ok_or_else(|| invalid_data("required file byte total overflow"))
    })
}

pub fn build_token_report(
    index: &[TensorIndexEntry],
    token: TokenContext,
) -> io::Result<TokenRequiredBytesReport> {
    let logical_regions = byte_trace::unique_regions_for_token(token.token_index);

    let logical_bytes = total_logical_bytes(&logical_regions)?;

    let file_regions = map_required_regions(index, &logical_regions)?;

    let file_bytes = total_file_bytes(&file_regions)?;

    Ok(TokenRequiredBytesReport {
        token,
        logical_regions,
        file_regions,
        logical_bytes,
        file_bytes,
    })
}

pub fn build_token_reports(
    index: &[TensorIndexEntry],
) -> io::Result<Vec<TokenRequiredBytesReport>> {
    byte_trace::tokens()
        .into_iter()
        .map(|token| build_token_report(index, token))
        .collect()
}

pub fn analyze_tensor_patterns() -> Vec<TensorAccessPattern> {
    let tokens = byte_trace::tokens();

    if tokens.is_empty() {
        return Vec::new();
    }

    let mut tensor_names = BTreeSet::new();

    let mut regions_by_token = BTreeMap::<usize, BTreeMap<String, Vec<RequiredByteRegion>>>::new();

    for token in &tokens {
        let regions = byte_trace::unique_regions_for_token(token.token_index);

        let mut by_tensor = BTreeMap::<String, Vec<RequiredByteRegion>>::new();

        for region in regions {
            tensor_names.insert(region.tensor.clone());

            by_tensor
                .entry(region.tensor.clone())
                .or_default()
                .push(region);
        }

        regions_by_token.insert(token.token_index, by_tensor);
    }

    tensor_names
        .into_iter()
        .map(|tensor| build_tensor_pattern(&tensor, &tokens, &regions_by_token))
        .collect()
}

pub fn print_tensor_pattern_matrix() {
    let tokens = byte_trace::tokens();

    let patterns = analyze_tensor_patterns();

    println!();
    println!("tensor access pattern");
    println!("=====================");

    if tokens.is_empty() {
        println!("no token-scoped byte trace events");
        return;
    }

    let tensor_width = patterns
        .iter()
        .map(|pattern| pattern.tensor.len())
        .max()
        .unwrap_or(6)
        .max("Tensor".len());

    print!("{:<tensor_width$}", "Tensor");

    for token in &tokens {
        print!("  T{}", token.token_index);
    }

    println!("  Frequency  Region");

    for pattern in &patterns {
        print!("{:<tensor_width$}", pattern.tensor);

        for touched in &pattern.token_mask {
            if *touched {
                print!("   Y");
            } else {
                print!("   .");
            }
        }

        println!(
            "  {:>8.1}%  {}",
            pattern.frequency_percent(),
            pattern.region_pattern.as_str()
        );
    }

    println!();
    println!("region meanings");
    println!("===============");
    println!("stable       = same exact logical byte region whenever required");
    println!("variable     = required every token, but exact byte region changes");
    println!("intermittent = tensor is absent on one or more token steps");
}

pub fn print_required_model_bytes(index: &[TensorIndexEntry]) -> io::Result<()> {
    let reports = build_token_reports(index)?;

    println!();
    println!("required model bytes by token");
    println!("=============================");

    if reports.is_empty() {
        println!("no token-scoped byte trace events");
        return Ok(());
    }

    for report in &reports {
        println!();
        println!(
            "TOKEN {} input_token={}",
            report.token.token_index, report.token.token_id
        );

        println!();
        println!("  logical tensor bytes");

        for region in &report.logical_regions {
            println!(
                "    {}: {}..{} bytes={}",
                region.tensor,
                region.tensor_offset,
                region.end_offset(),
                region.bytes
            );
        }

        println!();
        println!("  required model-file bytes");

        for region in &report.file_regions {
            println!(
                "    {}: {}..{} bytes={}",
                region.tensor,
                region.file_offset,
                region.end_offset(),
                region.bytes
            );
        }

        println!();
        println!("  unique logical bytes: {}", report.logical_bytes);

        println!("  required file bytes : {}", report.file_bytes);
    }

    Ok(())
}

fn build_tensor_pattern(
    tensor: &str,
    tokens: &[TokenContext],
    regions_by_token: &BTreeMap<usize, BTreeMap<String, Vec<RequiredByteRegion>>>,
) -> TensorAccessPattern {
    let mut token_mask = Vec::with_capacity(tokens.len());

    let mut touched_regions = Vec::<Vec<RequiredByteRegion>>::new();

    for token in tokens {
        let regions = regions_by_token
            .get(&token.token_index)
            .and_then(|by_tensor| by_tensor.get(tensor));

        match regions {
            Some(regions) => {
                token_mask.push(true);
                touched_regions.push(regions.clone());
            }

            None => {
                token_mask.push(false);
            }
        }
    }

    let touched_tokens = touched_regions.len();

    let region_pattern = if touched_tokens != tokens.len() {
        TensorRegionPattern::Intermittent
    } else if all_region_sets_equal(&touched_regions) {
        TensorRegionPattern::Stable
    } else {
        TensorRegionPattern::Variable
    };

    TensorAccessPattern {
        tensor: tensor.to_string(),
        total_tokens: tokens.len(),
        touched_tokens,
        token_mask,
        region_pattern,
    }
}

fn all_region_sets_equal(regions: &[Vec<RequiredByteRegion>]) -> bool {
    let Some(first) = regions.first() else {
        return true;
    };

    regions.iter().skip(1).all(|current| current == first)
}

fn total_logical_bytes(regions: &[RequiredByteRegion]) -> io::Result<u64> {
    regions.iter().try_fold(0_u64, |total, region| {
        total
            .checked_add(region.bytes)
            .ok_or_else(|| invalid_data("required logical byte total overflow"))
    })
}

fn build_entry_map(index: &[TensorIndexEntry]) -> io::Result<HashMap<&str, &TensorIndexEntry>> {
    let mut entries = HashMap::with_capacity(index.len());

    for entry in index {
        if entries.insert(entry.name.as_str(), entry).is_some() {
            return Err(invalid_data(format!(
                "duplicate tensor in model index: {}",
                entry.name
            )));
        }
    }

    Ok(entries)
}

fn validate_logical_region(
    entry: &TensorIndexEntry,
    logical: &RequiredByteRegion,
) -> io::Result<()> {
    if logical.bytes == 0 {
        return Err(invalid_data(format!(
            "logical byte region for {} must not be empty",
            logical.tensor
        )));
    }

    if !logical.tensor_offset.is_multiple_of(F32_BYTES) {
        return Err(invalid_data(format!(
            "logical byte offset for {} is not f32 aligned: {}",
            logical.tensor, logical.tensor_offset
        )));
    }

    if !logical.bytes.is_multiple_of(F32_BYTES) {
        return Err(invalid_data(format!(
            "logical byte length for {} is not f32 aligned: {}",
            logical.tensor, logical.bytes
        )));
    }

    let logical_end = logical
        .tensor_offset
        .checked_add(logical.bytes)
        .ok_or_else(|| {
            invalid_data(format!(
                "logical byte range overflow for {}",
                logical.tensor
            ))
        })?;

    let resident_bytes = entry.resident_byte_len()?;

    if logical_end > resident_bytes {
        return Err(invalid_data(format!(
            "logical byte range for {} exceeds resident tensor size: end={} resident_bytes={resident_bytes}",
            logical.tensor, logical_end
        )));
    }

    Ok(())
}

fn map_f32_region(
    entry: &TensorIndexEntry,
    logical: &RequiredByteRegion,
    output: &mut Vec<FileByteRegion>,
) -> io::Result<()> {
    let resident_bytes = entry.resident_byte_len()?;

    if entry.byte_len != resident_bytes {
        return Err(invalid_data(format!(
            "f32 tensor storage size mismatch for {}: storage={} resident={resident_bytes}",
            entry.name, entry.byte_len
        )));
    }

    let file_offset = entry
        .data_offset
        .checked_add(logical.tensor_offset)
        .ok_or_else(|| invalid_data(format!("file byte offset overflow for {}", entry.name)))?;

    let file_end = file_offset
        .checked_add(logical.bytes)
        .ok_or_else(|| invalid_data(format!("file byte range overflow for {}", entry.name)))?;

    let tensor_file_end = entry
        .data_offset
        .checked_add(entry.byte_len)
        .ok_or_else(|| invalid_data(format!("tensor file range overflow for {}", entry.name)))?;

    if file_end > tensor_file_end {
        return Err(invalid_data(format!(
            "mapped f32 range exceeds tensor payload for {}",
            entry.name
        )));
    }

    output.push(FileByteRegion {
        tensor: entry.name.clone(),
        file_offset,
        bytes: logical.bytes,
    });

    Ok(())
}

fn map_q8_region(
    entry: &TensorIndexEntry,
    logical: &RequiredByteRegion,
    output: &mut Vec<FileByteRegion>,
) -> io::Result<()> {
    let resident_bytes = entry.resident_byte_len()?;

    let element_count = resident_bytes / F32_BYTES;

    let expected_storage_bytes = element_count
        .checked_add(Q8_SCALE_BYTES)
        .ok_or_else(|| invalid_data(format!("q8 storage size overflow for {}", entry.name)))?;

    if entry.byte_len != expected_storage_bytes {
        return Err(invalid_data(format!(
            "q8 tensor storage size mismatch for {}: storage={} expected={expected_storage_bytes}",
            entry.name, entry.byte_len
        )));
    }

    output.push(FileByteRegion {
        tensor: entry.name.clone(),
        file_offset: entry.data_offset,
        bytes: Q8_SCALE_BYTES,
    });

    let first_element = logical.tensor_offset / F32_BYTES;

    let required_elements = logical.bytes / F32_BYTES;

    let values_base = entry
        .data_offset
        .checked_add(Q8_SCALE_BYTES)
        .ok_or_else(|| invalid_data(format!("q8 value base offset overflow for {}", entry.name)))?;

    let values_offset = values_base
        .checked_add(first_element)
        .ok_or_else(|| invalid_data(format!("q8 value offset overflow for {}", entry.name)))?;

    let values_end = values_offset
        .checked_add(required_elements)
        .ok_or_else(|| invalid_data(format!("q8 value range overflow for {}", entry.name)))?;

    let tensor_file_end = entry
        .data_offset
        .checked_add(entry.byte_len)
        .ok_or_else(|| invalid_data(format!("q8 tensor file range overflow for {}", entry.name)))?;

    if values_end > tensor_file_end {
        return Err(invalid_data(format!(
            "mapped q8 range exceeds tensor payload for {}",
            entry.name
        )));
    }

    output.push(FileByteRegion {
        tensor: entry.name.clone(),
        file_offset: values_offset,
        bytes: required_elements,
    });

    Ok(())
}

fn merge_file_regions(mut regions: Vec<FileByteRegion>) -> Vec<FileByteRegion> {
    regions.sort_by(|left, right| {
        left.tensor
            .cmp(&right.tensor)
            .then_with(|| left.file_offset.cmp(&right.file_offset))
    });

    let mut merged: Vec<FileByteRegion> = Vec::new();

    for region in regions {
        let Some(last) = merged.last_mut() else {
            merged.push(region);
            continue;
        };

        if last.tensor == region.tensor && region.file_offset <= last.end_offset() {
            let merged_end = last.end_offset().max(region.end_offset());

            last.bytes = merged_end - last.file_offset;

            continue;
        }

        merged.push(region);
    }

    merged
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn unsupported(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_entry() -> TensorIndexEntry {
        TensorIndexEntry {
            name: "embedding.weight".to_string(),
            shape: vec![3, 2],
            dtype: TensorDType::F32,
            data_offset: 100,
            byte_len: 24,
        }
    }

    fn q8_entry() -> TensorIndexEntry {
        TensorIndexEntry {
            name: "embedding.weight".to_string(),
            shape: vec![3, 2],
            dtype: TensorDType::Q8,
            data_offset: 100,
            byte_len: 10,
        }
    }

    #[test]
    fn maps_f32_logical_range_directly_into_file() {
        let index = vec![f32_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 8,
            bytes: 8,
        }];

        let mapped = map_required_regions(&index, &logical).expect("failed to map f32 region");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "embedding.weight".to_string(),
                file_offset: 108,
                bytes: 8,
            }]
        );
    }

    #[test]
    fn maps_first_q8_row_to_scale_and_quantized_values() {
        let index = vec![q8_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 0,
            bytes: 8,
        }];

        let mapped = map_required_regions(&index, &logical).expect("failed to map q8 region");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "embedding.weight".to_string(),
                file_offset: 100,
                bytes: 6,
            }]
        );
    }

    #[test]
    fn maps_middle_q8_row_to_scale_plus_non_adjacent_values() {
        let index = vec![q8_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 8,
            bytes: 8,
        }];

        let mapped = map_required_regions(&index, &logical).expect("failed to map q8 region");

        assert_eq!(
            mapped,
            vec![
                FileByteRegion {
                    tensor: "embedding.weight".to_string(),
                    file_offset: 100,
                    bytes: 4,
                },
                FileByteRegion {
                    tensor: "embedding.weight".to_string(),
                    file_offset: 106,
                    bytes: 2,
                },
            ]
        );

        assert_eq!(total_file_bytes(&mapped).unwrap(), 6);
    }

    #[test]
    fn maps_complete_q8_tensor_to_complete_encoded_payload() {
        let index = vec![q8_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 0,
            bytes: 24,
        }];

        let mapped = map_required_regions(&index, &logical).expect("failed to map q8 tensor");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "embedding.weight".to_string(),
                file_offset: 100,
                bytes: 10,
            }]
        );
    }

    #[test]
    fn builds_per_token_report() {
        byte_trace::init();

        byte_trace::begin_token(0, 2);
        byte_trace::record("embedding.weight", 16, 8);
        byte_trace::end_token();

        let index = vec![f32_entry()];

        let reports = build_token_reports(&index).expect("failed to build report");

        assert_eq!(reports.len(), 1);

        let report = &reports[0];

        assert_eq!(report.token.token_index, 0);
        assert_eq!(report.token.token_id, 2);

        assert_eq!(report.logical_bytes, 8);
        assert_eq!(report.file_bytes, 8);

        assert_eq!(
            report.logical_regions,
            vec![RequiredByteRegion {
                tensor: "embedding.weight".to_string(),
                tensor_offset: 16,
                bytes: 8,
            }]
        );

        assert_eq!(
            report.file_regions,
            vec![FileByteRegion {
                tensor: "embedding.weight".to_string(),
                file_offset: 116,
                bytes: 8,
            }]
        );
    }

    #[test]
    fn reports_different_embedding_rows_for_different_tokens() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);
        byte_trace::record("embedding.weight", 0, 8);
        byte_trace::end_token();

        byte_trace::begin_token(1, 2);
        byte_trace::record("embedding.weight", 16, 8);
        byte_trace::end_token();

        let reports = build_token_reports(&[f32_entry()]).expect("failed to build token reports");

        assert_eq!(reports.len(), 2);

        assert_eq!(reports[0].token.token_id, 0);
        assert_eq!(reports[0].logical_regions[0].tensor_offset, 0);
        assert_eq!(reports[0].file_regions[0].file_offset, 100);

        assert_eq!(reports[1].token.token_id, 2);
        assert_eq!(reports[1].logical_regions[0].tensor_offset, 16);
        assert_eq!(reports[1].file_regions[0].file_offset, 116);
    }

    #[test]
    fn q8_report_distinguishes_logical_and_storage_bytes() {
        byte_trace::init();

        byte_trace::begin_token(0, 1);
        byte_trace::record("embedding.weight", 8, 8);
        byte_trace::end_token();

        let reports = build_token_reports(&[q8_entry()]).expect("failed to build q8 report");

        assert_eq!(reports.len(), 1);

        assert_eq!(reports[0].logical_bytes, 8);
        assert_eq!(reports[0].file_bytes, 6);
    }

    #[test]
    fn stable_region_is_detected_across_tokens() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);
        byte_trace::record("dense.weight", 0, 16);
        byte_trace::end_token();

        byte_trace::begin_token(1, 1);
        byte_trace::record("dense.weight", 0, 16);
        byte_trace::end_token();

        byte_trace::begin_token(2, 2);
        byte_trace::record("dense.weight", 0, 16);
        byte_trace::end_token();

        let patterns = analyze_tensor_patterns();

        assert_eq!(patterns.len(), 1);

        let pattern = &patterns[0];

        assert_eq!(pattern.tensor, "dense.weight");
        assert_eq!(pattern.total_tokens, 3);
        assert_eq!(pattern.touched_tokens, 3);
        assert_eq!(pattern.token_mask, vec![true, true, true]);

        assert_eq!(pattern.region_pattern, TensorRegionPattern::Stable);

        assert!(pattern.is_every_token());
        assert_eq!(pattern.frequency_percent(), 100.0);
    }

    #[test]
    fn variable_region_is_detected_across_tokens() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);
        byte_trace::record("embedding.weight", 0, 8);
        byte_trace::end_token();

        byte_trace::begin_token(1, 2);
        byte_trace::record("embedding.weight", 16, 8);
        byte_trace::end_token();

        byte_trace::begin_token(2, 1);
        byte_trace::record("embedding.weight", 8, 8);
        byte_trace::end_token();

        let patterns = analyze_tensor_patterns();

        assert_eq!(patterns.len(), 1);

        let pattern = &patterns[0];

        assert_eq!(pattern.region_pattern, TensorRegionPattern::Variable);

        assert_eq!(pattern.frequency_percent(), 100.0);
    }

    #[test]
    fn intermittent_tensor_is_detected() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);
        byte_trace::record("expert.weight", 0, 16);
        byte_trace::end_token();

        byte_trace::begin_token(1, 1);
        byte_trace::record("dense.weight", 0, 16);
        byte_trace::end_token();

        byte_trace::begin_token(2, 2);
        byte_trace::record("expert.weight", 0, 16);
        byte_trace::end_token();

        let patterns = analyze_tensor_patterns();

        let expert = patterns
            .iter()
            .find(|pattern| pattern.tensor == "expert.weight")
            .expect("missing expert pattern");

        assert_eq!(expert.total_tokens, 3);
        assert_eq!(expert.touched_tokens, 2);

        assert_eq!(expert.token_mask, vec![true, false, true]);

        assert_eq!(expert.region_pattern, TensorRegionPattern::Intermittent);

        assert!((expert.frequency_percent() - 66.666_666).abs() < 0.001);
    }

    #[test]
    fn empty_trace_has_no_patterns() {
        byte_trace::init();

        assert!(analyze_tensor_patterns().is_empty());
    }

    #[test]
    fn maps_multiple_tensors_independently() {
        let index = vec![
            TensorIndexEntry {
                name: "a.weight".to_string(),
                shape: vec![2],
                dtype: TensorDType::F32,
                data_offset: 100,
                byte_len: 8,
            },
            TensorIndexEntry {
                name: "b.weight".to_string(),
                shape: vec![2],
                dtype: TensorDType::F32,
                data_offset: 200,
                byte_len: 8,
            },
        ];

        let logical = vec![
            RequiredByteRegion {
                tensor: "a.weight".to_string(),
                tensor_offset: 0,
                bytes: 8,
            },
            RequiredByteRegion {
                tensor: "b.weight".to_string(),
                tensor_offset: 0,
                bytes: 8,
            },
        ];

        let mapped = map_required_regions(&index, &logical).expect("failed to map regions");

        assert_eq!(mapped.len(), 2);

        assert_eq!(mapped[0].tensor, "a.weight");
        assert_eq!(mapped[0].file_offset, 100);
        assert_eq!(mapped[0].bytes, 8);

        assert_eq!(mapped[1].tensor, "b.weight");
        assert_eq!(mapped[1].file_offset, 200);
        assert_eq!(mapped[1].bytes, 8);

        assert_eq!(total_file_bytes(&mapped).unwrap(), 16);
    }

    #[test]
    fn rejects_missing_tensor() {
        let index = vec![f32_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "missing.weight".to_string(),
            tensor_offset: 0,
            bytes: 8,
        }];

        let error = map_required_regions(&index, &logical).expect_err("missing tensor should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_unaligned_logical_offset() {
        let index = vec![f32_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 2,
            bytes: 8,
        }];

        let error =
            map_required_regions(&index, &logical).expect_err("unaligned offset should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_unaligned_logical_length() {
        let index = vec![f32_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 0,
            bytes: 6,
        }];

        let error =
            map_required_regions(&index, &logical).expect_err("unaligned length should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_logical_range_past_tensor_end() {
        let index = vec![f32_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 20,
            bytes: 8,
        }];

        let error =
            map_required_regions(&index, &logical).expect_err("out of bounds range should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_duplicate_tensor_names_in_index() {
        let index = vec![f32_entry(), f32_entry()];

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 0,
            bytes: 8,
        }];

        let error =
            map_required_regions(&index, &logical).expect_err("duplicate index should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_invalid_q8_storage_length() {
        let mut entry = q8_entry();

        entry.byte_len = 9;

        let logical = vec![RequiredByteRegion {
            tensor: "embedding.weight".to_string(),
            tensor_offset: 0,
            bytes: 8,
        }];

        let error = map_required_regions(&[entry], &logical)
            .expect_err("invalid q8 storage length should fail");

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    fn gguf_index(tensors: Vec<GgufTensorInfo>) -> GgufFileIndex {
        GgufFileIndex {
            version: 3,
            alignment: 32,
            tensor_data_offset: 100,
            metadata: HashMap::new(),
            tensors,
        }
    }

    fn gguf_tensor(
        name: &str,
        dimensions: &[u64],
        ggml_type: u32,
        data_offset: u64,
    ) -> GgufTensorInfo {
        GgufTensorInfo {
            name: name.to_string(),
            dimensions: dimensions.to_vec(),
            ggml_type,
            relative_offset: data_offset - 100,
            data_offset,
        }
    }

    #[test]
    fn maps_f16_runtime_bytes_to_half_sized_gguf_source_range() {
        let index = gguf_index(vec![gguf_tensor(
            "token_embd.weight",
            &[6],
            GGML_TYPE_F16,
            100,
        )]);

        let logical = vec![RequiredByteRegion {
            tensor: "tok_embeddings.weight".to_string(),
            tensor_offset: 8,
            bytes: 8,
        }];

        let mapped =
            map_required_regions_gguf(&index, &logical).expect("failed to map GGUF F16 region");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "token_embd.weight".to_string(),
                file_offset: 104,
                bytes: 4,
            }]
        );
    }

    #[test]
    fn maps_canonical_layer_name_to_original_gguf_tensor() {
        let index = gguf_index(vec![gguf_tensor(
            "blk.3.attn_q.weight",
            &[4],
            GGML_TYPE_F16,
            200,
        )]);

        let logical = vec![RequiredByteRegion {
            tensor: "layers.3.attn.q_proj.weight".to_string(),
            tensor_offset: 0,
            bytes: 16,
        }];

        let mapped =
            map_required_regions_gguf(&index, &logical).expect("failed to map canonical layer");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "blk.3.attn_q.weight".to_string(),
                file_offset: 200,
                bytes: 8,
            }]
        );
    }

    #[test]
    fn tied_lm_head_and_embedding_collapse_to_one_gguf_tensor() {
        let index = gguf_index(vec![gguf_tensor(
            "token_embd.weight",
            &[4],
            GGML_TYPE_F16,
            100,
        )]);

        let logical = vec![
            RequiredByteRegion {
                tensor: "tok_embeddings.weight".to_string(),
                tensor_offset: 4,
                bytes: 4,
            },
            RequiredByteRegion {
                tensor: "lm_head.weight".to_string(),
                tensor_offset: 0,
                bytes: 16,
            },
        ];

        let mapped =
            map_required_regions_gguf(&index, &logical).expect("failed to collapse tied weights");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "token_embd.weight".to_string(),
                file_offset: 100,
                bytes: 8,
            }]
        );

        assert_eq!(total_file_bytes(&mapped).unwrap(), 8);
    }

    #[test]
    fn explicit_output_weight_wins_over_tied_embedding_fallback() {
        let index = gguf_index(vec![
            gguf_tensor("token_embd.weight", &[4], GGML_TYPE_F16, 100),
            gguf_tensor("output.weight", &[4], GGML_TYPE_F16, 200),
        ]);

        let logical = vec![RequiredByteRegion {
            tensor: "lm_head.weight".to_string(),
            tensor_offset: 0,
            bytes: 16,
        }];

        let mapped =
            map_required_regions_gguf(&index, &logical).expect("failed to map explicit output");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "output.weight".to_string(),
                file_offset: 200,
                bytes: 8,
            }]
        );
    }

    #[test]
    fn q8_0_mapping_reads_every_intersected_encoded_block() {
        let index = gguf_index(vec![gguf_tensor(
            "token_embd.weight",
            &[64],
            GGML_TYPE_Q8_0,
            100,
        )]);

        let logical = vec![RequiredByteRegion {
            tensor: "tok_embeddings.weight".to_string(),
            tensor_offset: 31 * F32_BYTES,
            bytes: 2 * F32_BYTES,
        }];

        let mapped =
            map_required_regions_gguf(&index, &logical).expect("failed to map GGUF Q8_0 blocks");

        assert_eq!(
            mapped,
            vec![FileByteRegion {
                tensor: "token_embd.weight".to_string(),
                file_offset: 100,
                bytes: 68,
            }]
        );
    }

    #[test]
    fn gguf_reuse_report_deduplicates_identical_tied_weight_ranges_across_tokens() {
        byte_trace::init();

        byte_trace::begin_token(0, 1);
        byte_trace::record("tok_embeddings.weight", 0, 4);
        byte_trace::record("lm_head.weight", 0, 16);
        byte_trace::end_token();

        byte_trace::begin_token(1, 2);
        byte_trace::record("tok_embeddings.weight", 8, 4);
        byte_trace::record("lm_head.weight", 0, 16);
        byte_trace::end_token();

        let index = gguf_index(vec![gguf_tensor(
            "token_embd.weight",
            &[4],
            GGML_TYPE_F16,
            100,
        )]);

        let report = build_gguf_reuse_report(&index).expect("failed to build GGUF reuse report");

        assert_eq!(report.token_count, 2);
        assert_eq!(report.first_token_file_bytes, 8);
        assert_eq!(report.cumulative_file_bytes, 16);
        assert_eq!(report.unique_file_bytes, 8);
        assert_eq!(report.repeated_file_bytes, 8);
        assert_eq!(report.new_bytes_after_first_token, 0);
        assert!(report.all_token_region_sets_identical);
        assert_eq!(report.aggregate_reuse_percent(), 50.0);
    }

    #[test]
    fn gguf_reuse_report_detects_new_source_bytes_on_later_tokens() {
        byte_trace::init();

        byte_trace::begin_token(0, 1);
        byte_trace::record("tok_embeddings.weight", 0, 4);
        byte_trace::end_token();

        byte_trace::begin_token(1, 2);
        byte_trace::record("tok_embeddings.weight", 8, 4);
        byte_trace::end_token();

        let index = gguf_index(vec![gguf_tensor(
            "token_embd.weight",
            &[4],
            GGML_TYPE_F16,
            100,
        )]);

        let report = build_gguf_reuse_report(&index).expect("failed to build GGUF reuse report");

        assert_eq!(report.token_count, 2);
        assert_eq!(report.first_token_file_bytes, 2);
        assert_eq!(report.cumulative_file_bytes, 4);
        assert_eq!(report.unique_file_bytes, 4);
        assert_eq!(report.repeated_file_bytes, 0);
        assert_eq!(report.new_bytes_after_first_token, 2);
        assert!(!report.all_token_region_sets_identical);
        assert_eq!(report.aggregate_reuse_percent(), 0.0);
    }
}
