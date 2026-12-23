use std::io;

use crate::loader::model_file::TensorIndexEntry;
use crate::trace::byte_trace::TokenContext;
use crate::trace::file_byte_trace::{self, FileByteRegion, TokenRequiredBytesReport};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictionStepReport {
    pub token: TokenContext,
    pub required_file_bytes: u64,
    pub predicted_file_bytes: u64,
    pub correctly_predicted_bytes: u64,
    pub missed_file_bytes: u64,
    pub false_positive_bytes: u64,
    pub predicted_regions: Vec<FileByteRegion>,
}

impl PredictionStepReport {
    pub fn coverage_percent(&self) -> f64 {
        if self.required_file_bytes == 0 {
            return 0.0;
        }

        self.correctly_predicted_bytes as f64 * 100.0 / self.required_file_bytes as f64
    }

    pub fn precision_percent(&self) -> Option<f64> {
        if self.predicted_file_bytes == 0 {
            return None;
        }

        Some(self.correctly_predicted_bytes as f64 * 100.0 / self.predicted_file_bytes as f64)
    }
}

pub fn analyze(index: &[TensorIndexEntry]) -> io::Result<Vec<PredictionStepReport>> {
    let reports = file_byte_trace::build_token_reports(index)?;

    analyze_reports(&reports)
}

pub fn analyze_reports(
    reports: &[TokenRequiredBytesReport],
) -> io::Result<Vec<PredictionStepReport>> {
    let mut history = Vec::<TokenRequiredBytesReport>::new();

    let mut results = Vec::with_capacity(reports.len());

    for current in reports {
        /*
        Prediction happens before current is added
        to history.

        So current-token observations cannot leak
        into the prediction.
        */
        let predicted_regions = predict_regions(current.token.token_id, &history);

        let predicted_file_bytes = total_region_bytes(&predicted_regions)?;

        let correctly_predicted_bytes = overlap_bytes(&predicted_regions, &current.file_regions)?;

        let missed_file_bytes = current
            .file_bytes
            .checked_sub(correctly_predicted_bytes)
            .ok_or_else(|| invalid_data("correctly predicted bytes exceed required bytes"))?;

        let false_positive_bytes = predicted_file_bytes
            .checked_sub(correctly_predicted_bytes)
            .ok_or_else(|| invalid_data("correctly predicted bytes exceed predicted bytes"))?;

        results.push(PredictionStepReport {
            token: current.token,
            required_file_bytes: current.file_bytes,
            predicted_file_bytes,
            correctly_predicted_bytes,
            missed_file_bytes,
            false_positive_bytes,
            predicted_regions,
        });

        history.push(current.clone());
    }

    Ok(results)
}

pub fn print_report(index: &[TensorIndexEntry]) -> io::Result<()> {
    let reports = analyze(index)?;

    println!();
    println!("historical byte predictability");
    println!("==============================");

    println!("stable rule: exact region must survive at least 2 prior token observations");

    println!("token rule : a previously seen input token may reuse its prior exact regions");

    if reports.is_empty() {
        println!();
        println!("no token-scoped byte trace events");
        return Ok(());
    }

    println!();

    let mut total_required = 0_u64;
    let mut total_predicted = 0_u64;
    let mut total_correct = 0_u64;
    let mut total_missed = 0_u64;
    let mut total_false_positive = 0_u64;

    for report in &reports {
        total_required = checked_add(
            total_required,
            report.required_file_bytes,
            "total required bytes overflow",
        )?;

        total_predicted = checked_add(
            total_predicted,
            report.predicted_file_bytes,
            "total predicted bytes overflow",
        )?;

        total_correct = checked_add(
            total_correct,
            report.correctly_predicted_bytes,
            "total correctly predicted bytes overflow",
        )?;

        total_missed = checked_add(
            total_missed,
            report.missed_file_bytes,
            "total missed bytes overflow",
        )?;

        total_false_positive = checked_add(
            total_false_positive,
            report.false_positive_bytes,
            "total false-positive bytes overflow",
        )?;

        match report.precision_percent() {
            Some(precision) => {
                println!(
                    "T{} token={} required={} predicted={} correct={} missed={} false={} coverage={:.1}% precision={precision:.1}%",
                    report.token.token_index,
                    report.token.token_id,
                    report.required_file_bytes,
                    report.predicted_file_bytes,
                    report.correctly_predicted_bytes,
                    report.missed_file_bytes,
                    report.false_positive_bytes,
                    report.coverage_percent(),
                );
            }

            None => {
                println!(
                    "T{} token={} required={} predicted={} correct={} missed={} false={} coverage={:.1}% precision=n/a",
                    report.token.token_index,
                    report.token.token_id,
                    report.required_file_bytes,
                    report.predicted_file_bytes,
                    report.correctly_predicted_bytes,
                    report.missed_file_bytes,
                    report.false_positive_bytes,
                    report.coverage_percent(),
                );
            }
        }
    }

    let overall_coverage = if total_required == 0 {
        0.0
    } else {
        total_correct as f64 * 100.0 / total_required as f64
    };

    println!();
    println!("prediction summary");
    println!("==================");

    println!("required bytes       : {total_required}");
    println!("predicted bytes      : {total_predicted}");
    println!("correct predictions  : {total_correct}");
    println!("missed required bytes: {total_missed}");
    println!("false-positive bytes : {total_false_positive}");
    println!("overall coverage     : {overall_coverage:.1}%");

    Ok(())
}

fn predict_regions(token_id: usize, history: &[TokenRequiredBytesReport]) -> Vec<FileByteRegion> {
    let mut predicted = Vec::new();

    /*
    Do not call something "stable" after seeing
    exactly one token.

    Humans do that enough already.
    */
    if history.len() >= 2 {
        let stable = intersect_reports(history.iter());

        predicted.extend(stable);
    }

    /*
    Current input token is already known before
    forward execution.

    If this token id was observed before, use the
    exact file regions that consistently appeared
    for that same input token.
    */
    let matching_token_regions = intersect_reports(
        history
            .iter()
            .filter(|report| report.token.token_id == token_id),
    );

    predicted.extend(matching_token_regions);

    merge_regions(predicted)
}

fn intersect_reports<'a>(
    mut reports: impl Iterator<Item = &'a TokenRequiredBytesReport>,
) -> Vec<FileByteRegion> {
    let Some(first) = reports.next() else {
        return Vec::new();
    };

    let mut intersection = first.file_regions.clone();

    for report in reports {
        intersection = intersect_region_sets(&intersection, &report.file_regions);

        if intersection.is_empty() {
            break;
        }
    }

    intersection
}

fn intersect_region_sets(left: &[FileByteRegion], right: &[FileByteRegion]) -> Vec<FileByteRegion> {
    let mut intersections = Vec::new();

    for left_region in left {
        for right_region in right {
            if left_region.tensor != right_region.tensor {
                continue;
            }

            let start = left_region.file_offset.max(right_region.file_offset);

            let end = left_region.end_offset().min(right_region.end_offset());

            if start >= end {
                continue;
            }

            intersections.push(FileByteRegion {
                tensor: left_region.tensor.clone(),
                file_offset: start,
                bytes: end - start,
            });
        }
    }

    merge_regions(intersections)
}

fn overlap_bytes(predicted: &[FileByteRegion], actual: &[FileByteRegion]) -> io::Result<u64> {
    let mut total = 0_u64;

    for predicted_region in predicted {
        for actual_region in actual {
            if predicted_region.tensor != actual_region.tensor {
                continue;
            }

            let start = predicted_region.file_offset.max(actual_region.file_offset);

            let end = predicted_region
                .end_offset()
                .min(actual_region.end_offset());

            if start >= end {
                continue;
            }

            total = checked_add(total, end - start, "prediction overlap byte total overflow")?;
        }
    }

    Ok(total)
}

fn total_region_bytes(regions: &[FileByteRegion]) -> io::Result<u64> {
    regions.iter().try_fold(0_u64, |total, region| {
        checked_add(total, region.bytes, "predicted file byte total overflow")
    })
}

fn merge_regions(mut regions: Vec<FileByteRegion>) -> Vec<FileByteRegion> {
    regions.sort_by(|left, right| {
        left.tensor
            .cmp(&right.tensor)
            .then_with(|| left.file_offset.cmp(&right.file_offset))
    });

    let mut merged = Vec::<FileByteRegion>::new();

    for region in regions {
        let Some(last) = merged.last_mut() else {
            merged.push(region);
            continue;
        };

        if last.tensor == region.tensor && region.file_offset <= last.end_offset() {
            let end = last.end_offset().max(region.end_offset());

            last.bytes = end - last.file_offset;

            continue;
        }

        merged.push(region);
    }

    merged
}

fn checked_add(left: u64, right: u64, message: &'static str) -> io::Result<u64> {
    left.checked_add(right).ok_or_else(|| invalid_data(message))
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(tensor: &str, file_offset: u64, bytes: u64) -> FileByteRegion {
        FileByteRegion {
            tensor: tensor.to_string(),
            file_offset,
            bytes,
        }
    }

    fn token_report(
        token_index: usize,
        token_id: usize,
        file_regions: Vec<FileByteRegion>,
    ) -> TokenRequiredBytesReport {
        let file_bytes = file_regions.iter().map(|region| region.bytes).sum();

        TokenRequiredBytesReport {
            token: TokenContext {
                token_index,
                token_id,
            },
            logical_regions: Vec::new(),
            file_regions,
            logical_bytes: 0,
            file_bytes,
        }
    }

    #[test]
    fn first_token_has_no_historical_prediction() {
        let reports = vec![token_report(
            0,
            0,
            vec![
                region("dense.weight", 100, 8),
                region("embedding.weight", 200, 8),
            ],
        )];

        let prediction = analyze_reports(&reports).expect("prediction analysis failed");

        assert_eq!(prediction.len(), 1);

        assert_eq!(prediction[0].predicted_file_bytes, 0);

        assert_eq!(prediction[0].correctly_predicted_bytes, 0);

        assert_eq!(prediction[0].missed_file_bytes, 16);
    }

    #[test]
    fn one_prior_token_is_not_enough_to_claim_stability() {
        let reports = vec![
            token_report(
                0,
                0,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 200, 8),
                ],
            ),
            token_report(
                1,
                2,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 216, 8),
                ],
            ),
        ];

        let prediction = analyze_reports(&reports).expect("prediction analysis failed");

        assert_eq!(prediction[1].predicted_file_bytes, 0);

        assert_eq!(prediction[1].correctly_predicted_bytes, 0);
    }

    #[test]
    fn stable_region_becomes_predictable_after_two_prior_tokens() {
        let reports = vec![
            token_report(
                0,
                0,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 200, 8),
                ],
            ),
            token_report(
                1,
                2,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 216, 8),
                ],
            ),
            token_report(
                2,
                1,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 208, 8),
                ],
            ),
        ];

        let prediction = analyze_reports(&reports).expect("prediction analysis failed");

        let third = &prediction[2];

        assert_eq!(
            third.predicted_regions,
            vec![region("dense.weight", 100, 8),]
        );

        assert_eq!(third.required_file_bytes, 16);

        assert_eq!(third.predicted_file_bytes, 8);

        assert_eq!(third.correctly_predicted_bytes, 8);

        assert_eq!(third.missed_file_bytes, 8);

        assert_eq!(third.false_positive_bytes, 0);

        assert_eq!(third.coverage_percent(), 50.0);

        assert_eq!(third.precision_percent(), Some(100.0));
    }

    #[test]
    fn repeated_input_token_recovers_variable_region() {
        let reports = vec![
            token_report(
                0,
                0,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 200, 8),
                ],
            ),
            token_report(
                1,
                2,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 216, 8),
                ],
            ),
            token_report(
                2,
                1,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 208, 8),
                ],
            ),
            token_report(
                3,
                0,
                vec![
                    region("dense.weight", 100, 8),
                    region("embedding.weight", 200, 8),
                ],
            ),
        ];

        let prediction = analyze_reports(&reports).expect("prediction analysis failed");

        let fourth = &prediction[3];

        assert_eq!(fourth.required_file_bytes, 16);

        assert_eq!(fourth.predicted_file_bytes, 16);

        assert_eq!(fourth.correctly_predicted_bytes, 16);

        assert_eq!(fourth.missed_file_bytes, 0);

        assert_eq!(fourth.false_positive_bytes, 0);

        assert_eq!(fourth.coverage_percent(), 100.0);

        assert_eq!(fourth.precision_percent(), Some(100.0));
    }

    #[test]
    fn changed_region_is_not_predicted_as_stable() {
        let reports = vec![
            token_report(0, 0, vec![region("variable.weight", 100, 8)]),
            token_report(1, 1, vec![region("variable.weight", 108, 8)]),
            token_report(2, 2, vec![region("variable.weight", 116, 8)]),
        ];

        let prediction = analyze_reports(&reports).expect("prediction analysis failed");

        assert_eq!(prediction[2].predicted_file_bytes, 0);
    }

    #[test]
    fn partial_overlap_counts_only_actual_predicted_bytes() {
        let predicted = vec![region("a.weight", 100, 8)];

        let actual = vec![region("a.weight", 104, 8)];

        assert_eq!(
            overlap_bytes(&predicted, &actual).expect("overlap failed"),
            4
        );
    }

    #[test]
    fn different_tensors_do_not_overlap_even_at_same_offset() {
        let predicted = vec![region("a.weight", 100, 8)];

        let actual = vec![region("b.weight", 100, 8)];

        assert_eq!(
            overlap_bytes(&predicted, &actual).expect("overlap failed"),
            0
        );
    }

    #[test]
    fn empty_report_sequence_is_valid() {
        let prediction = analyze_reports(&[]).expect("empty analysis failed");

        assert!(prediction.is_empty());
    }
}
