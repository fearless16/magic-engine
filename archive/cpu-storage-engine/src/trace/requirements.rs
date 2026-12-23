use std::collections::HashMap;
use std::io;

use crate::loader::model_file::TensorIndexEntry;
use crate::trace::file_byte_trace::{self, TensorRegionPattern};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequirementClass {
    StableEveryToken,
    VariableEveryToken,
    Intermittent,
}

impl RequirementClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StableEveryToken => "stable-every-token",
            Self::VariableEveryToken => "variable-every-token",
            Self::Intermittent => "intermittent",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorRequirement {
    pub tensor: String,
    pub class: RequirementClass,
    pub total_tokens: usize,
    pub touched_tokens: usize,
    pub min_file_bytes_per_touch: u64,
    pub max_file_bytes_per_touch: u64,
    pub total_observed_file_bytes: u64,
    pub storage_bytes: u64,
    pub resident_bytes: u64,
    pub whole_storage_required_per_touch: bool,
}

impl TensorRequirement {
    pub fn frequency_percent(&self) -> f64 {
        if self.total_tokens == 0 {
            return 0.0;
        }

        self.touched_tokens as f64 * 100.0 / self.total_tokens as f64
    }
}

pub fn analyze(index: &[TensorIndexEntry]) -> io::Result<Vec<TensorRequirement>> {
    let reports = file_byte_trace::build_token_reports(index)?;

    let patterns = file_byte_trace::analyze_tensor_patterns();

    let entries = build_entry_map(index)?;

    let mut requirements = Vec::with_capacity(patterns.len());

    for pattern in patterns {
        let entry = entries.get(pattern.tensor.as_str()).ok_or_else(|| {
            invalid_data(format!(
                "requirement analysis references tensor missing from model index: {}",
                pattern.tensor
            ))
        })?;

        let mut bytes_per_touch = Vec::new();

        for report in &reports {
            let bytes = report
                .file_regions
                .iter()
                .filter(|region| region.tensor.as_str() == pattern.tensor.as_str())
                .try_fold(0_u64, |total, region| {
                    total.checked_add(region.bytes).ok_or_else(|| {
                        invalid_data(format!(
                            "per-token file byte total overflow for {}",
                            pattern.tensor
                        ))
                    })
                })?;

            if bytes > 0 {
                bytes_per_touch.push(bytes);
            }
        }

        if bytes_per_touch.len() != pattern.touched_tokens {
            return Err(invalid_data(format!(
                "touch count mismatch for {}: pattern={} measured={}",
                pattern.tensor,
                pattern.touched_tokens,
                bytes_per_touch.len()
            )));
        }

        let min_file_bytes_per_touch = bytes_per_touch.iter().copied().min().unwrap_or(0);

        let max_file_bytes_per_touch = bytes_per_touch.iter().copied().max().unwrap_or(0);

        let total_observed_file_bytes =
            bytes_per_touch.iter().try_fold(0_u64, |total, bytes| {
                total.checked_add(*bytes).ok_or_else(|| {
                    invalid_data(format!(
                        "observed file byte total overflow for {}",
                        pattern.tensor
                    ))
                })
            })?;

        let class = match pattern.region_pattern {
            TensorRegionPattern::Stable => RequirementClass::StableEveryToken,

            TensorRegionPattern::Variable => RequirementClass::VariableEveryToken,

            TensorRegionPattern::Intermittent => RequirementClass::Intermittent,
        };

        let resident_bytes = entry.resident_byte_len()?;

        let whole_storage_required_per_touch = min_file_bytes_per_touch == entry.byte_len
            && max_file_bytes_per_touch == entry.byte_len;

        requirements.push(TensorRequirement {
            tensor: pattern.tensor,
            class,
            total_tokens: pattern.total_tokens,
            touched_tokens: pattern.touched_tokens,
            min_file_bytes_per_touch,
            max_file_bytes_per_touch,
            total_observed_file_bytes,
            storage_bytes: entry.byte_len,
            resident_bytes,
            whole_storage_required_per_touch,
        });
    }

    Ok(requirements)
}

pub fn print_report(index: &[TensorIndexEntry]) -> io::Result<()> {
    let requirements = analyze(index)?;

    println!();
    println!("model byte requirements");
    println!("=======================");

    if requirements.is_empty() {
        println!("no observed tensor requirements");
        return Ok(());
    }

    println!(
        "Tensor                       Class                 Freq    Need/touch  Storage  Resident  Whole"
    );

    for requirement in &requirements {
        let required_range =
            if requirement.min_file_bytes_per_touch == requirement.max_file_bytes_per_touch {
                requirement.min_file_bytes_per_touch.to_string()
            } else {
                format!(
                    "{}..{}",
                    requirement.min_file_bytes_per_touch, requirement.max_file_bytes_per_touch
                )
            };

        println!(
            "{:<28} {:<21} {:>6.1}% {:>11} {:>8} {:>9} {:>6}",
            requirement.tensor,
            requirement.class.as_str(),
            requirement.frequency_percent(),
            required_range,
            requirement.storage_bytes,
            requirement.resident_bytes,
            if requirement.whole_storage_required_per_touch {
                "yes"
            } else {
                "no"
            }
        );
    }

    let stable_file_bytes = requirements
        .iter()
        .filter(|requirement| requirement.class == RequirementClass::StableEveryToken)
        .try_fold(0_u64, |total, requirement| {
            total
                .checked_add(requirement.max_file_bytes_per_touch)
                .ok_or_else(|| invalid_data("stable requirement byte total overflow"))
        })?;

    let variable_file_bytes = requirements
        .iter()
        .filter(|requirement| requirement.class == RequirementClass::VariableEveryToken)
        .try_fold(0_u64, |total, requirement| {
            total
                .checked_add(requirement.max_file_bytes_per_touch)
                .ok_or_else(|| invalid_data("variable requirement byte total overflow"))
        })?;

    let intermittent_observed_bytes = requirements
        .iter()
        .filter(|requirement| requirement.class == RequirementClass::Intermittent)
        .try_fold(0_u64, |total, requirement| {
            total
                .checked_add(requirement.total_observed_file_bytes)
                .ok_or_else(|| invalid_data("intermittent requirement byte total overflow"))
        })?;

    println!();
    println!("requirement summary");
    println!("===================");

    println!("stable exact bytes required every token : {stable_file_bytes}");

    println!("variable bytes required every token     : {variable_file_bytes}");

    println!("intermittent bytes observed total       : {intermittent_observed_bytes}");

    Ok(())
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

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::loader::model_file::{TensorDType, TensorIndexEntry};
    use crate::trace::byte_trace;

    fn f32_entry(
        name: &str,
        shape: Vec<usize>,
        data_offset: u64,
        byte_len: u64,
    ) -> TensorIndexEntry {
        TensorIndexEntry {
            name: name.to_string(),
            shape,
            dtype: TensorDType::F32,
            data_offset,
            byte_len,
        }
    }

    #[test]
    fn stable_every_token_requirement_is_detected() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);
        byte_trace::record("dense.weight", 0, 8);
        byte_trace::end_token();

        byte_trace::begin_token(1, 1);
        byte_trace::record("dense.weight", 0, 8);
        byte_trace::end_token();

        let index = vec![f32_entry("dense.weight", vec![2], 100, 8)];

        let requirements = analyze(&index).expect("requirement analysis failed");

        assert_eq!(requirements.len(), 1);

        let requirement = &requirements[0];

        assert_eq!(requirement.class, RequirementClass::StableEveryToken);

        assert_eq!(requirement.frequency_percent(), 100.0);

        assert_eq!(requirement.min_file_bytes_per_touch, 8);

        assert_eq!(requirement.max_file_bytes_per_touch, 8);

        assert_eq!(requirement.storage_bytes, 8);

        assert_eq!(requirement.resident_bytes, 8);

        assert!(requirement.whole_storage_required_per_touch);
    }

    #[test]
    fn variable_every_token_requirement_is_detected() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);
        byte_trace::record("embedding.weight", 0, 8);
        byte_trace::end_token();

        byte_trace::begin_token(1, 2);
        byte_trace::record("embedding.weight", 16, 8);
        byte_trace::end_token();

        let index = vec![f32_entry("embedding.weight", vec![3, 2], 100, 24)];

        let requirements = analyze(&index).expect("requirement analysis failed");

        assert_eq!(requirements.len(), 1);

        let requirement = &requirements[0];

        assert_eq!(requirement.class, RequirementClass::VariableEveryToken);

        assert_eq!(requirement.frequency_percent(), 100.0);

        assert_eq!(requirement.min_file_bytes_per_touch, 8);

        assert_eq!(requirement.max_file_bytes_per_touch, 8);

        assert_eq!(requirement.storage_bytes, 24);

        assert_eq!(requirement.resident_bytes, 24);

        assert!(!requirement.whole_storage_required_per_touch);
    }

    #[test]
    fn intermittent_requirement_is_detected() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);

        byte_trace::record("expert.weight", 0, 8);

        byte_trace::record("dense.weight", 0, 8);

        byte_trace::end_token();

        byte_trace::begin_token(1, 1);

        byte_trace::record("dense.weight", 0, 8);

        byte_trace::end_token();

        let index = vec![
            f32_entry("expert.weight", vec![2], 100, 8),
            f32_entry("dense.weight", vec![2], 200, 8),
        ];

        let requirements = analyze(&index).expect("requirement analysis failed");

        let expert = requirements
            .iter()
            .find(|requirement| requirement.tensor == "expert.weight")
            .expect("expert requirement missing");

        assert_eq!(expert.class, RequirementClass::Intermittent);

        assert_eq!(expert.touched_tokens, 1);

        assert_eq!(expert.total_tokens, 2);

        assert_eq!(expert.frequency_percent(), 50.0);

        assert_eq!(expert.total_observed_file_bytes, 8);
    }

    #[test]
    fn partial_tensor_access_is_not_marked_whole() {
        byte_trace::init();

        byte_trace::begin_token(0, 0);

        byte_trace::record("embedding.weight", 8, 8);

        byte_trace::end_token();

        let index = vec![f32_entry("embedding.weight", vec![3, 2], 100, 24)];

        let requirements = analyze(&index).expect("requirement analysis failed");

        assert!(!requirements[0].whole_storage_required_per_touch);
    }
}
