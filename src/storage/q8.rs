use std::io;

use crate::tensor::Tensor;

#[derive(
    Debug,
    Clone,
    PartialEq,
)]
pub struct Q8Tensor {
    pub scale: f32,
    pub values: Vec<i8>,
}

impl Q8Tensor {
    pub fn encoded_bytes(
        &self,
    ) -> usize {
        std::mem::size_of::<f32>()
            .checked_add(
                self.values.len(),
            )
            .expect(
                "q8 encoded byte count overflow",
            )
    }
}

pub fn quantize(
    tensor: &Tensor,
) -> io::Result<Q8Tensor> {
    if tensor.data.is_empty() {
        return Err(
            invalid_data(
                "cannot quantize empty tensor",
            ),
        );
    }

    let mut max_abs =
        0.0_f32;

    for &value in
        &tensor.data
    {
        if !value.is_finite() {
            return Err(
                invalid_data(
                    "cannot quantize non-finite tensor value",
                ),
            );
        }

        max_abs =
            max_abs.max(
                value.abs(),
            );
    }

    let scale =
        if max_abs == 0.0 {
            1.0
        } else {
            max_abs / 127.0
        };

    let values =
        tensor
            .data
            .iter()
            .map(
                |&value| {
                    let scaled =
                        (
                            value
                                / scale
                        )
                        .round();

                    scaled
                        .clamp(
                            -127.0,
                            127.0,
                        )
                        as i8
                },
            )
            .collect();

    Ok(
        Q8Tensor {
            scale,
            values,
        },
    )
}

pub fn dequantize(
    shape: &[usize],
    quantized: &Q8Tensor,
) -> Tensor {
    let data =
        quantized
            .values
            .iter()
            .map(
                |&value| {
                    f32::from(
                        value,
                    )
                        * quantized.scale
                },
            )
            .collect();

    Tensor::new(
        shape,
        data,
    )
}

fn invalid_data(
    message: impl Into<String>,
) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        message.into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_round_trip_is_close_to_original() {
        let tensor =
            Tensor::new(
                &[4],
                vec![
                    -1.0,
                    -0.5,
                    0.5,
                    1.0,
                ],
            );

        let quantized =
            quantize(
                &tensor,
            )
            .expect(
                "quantization failed",
            );

        let restored =
            dequantize(
                &tensor.shape,
                &quantized,
            );

        assert_eq!(
            restored.shape,
            tensor.shape
        );

        let tolerance =
            quantized.scale;

        for (
            actual,
            expected,
        ) in restored
            .data
            .iter()
            .zip(
                tensor.data.iter(),
            )
        {
            assert!(
                (
                    actual
                        - expected
                )
                .abs()
                    <= tolerance
            );
        }
    }

    #[test]
    fn q8_uses_one_byte_per_value_plus_scale() {
        let tensor =
            Tensor::new(
                &[4],
                vec![
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                ],
            );

        let quantized =
            quantize(
                &tensor,
            )
            .expect(
                "quantization failed",
            );

        assert_eq!(
            quantized.encoded_bytes(),
            8
        );

        assert_eq!(
            tensor.bytes(),
            16
        );
    }

    #[test]
    fn zero_tensor_quantizes_cleanly() {
        let tensor =
            Tensor::new(
                &[4],
                vec![
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            );

        let quantized =
            quantize(
                &tensor,
            )
            .expect(
                "quantization failed",
            );

        assert_eq!(
            quantized.scale,
            1.0
        );

        assert_eq!(
            quantized.values,
            vec![
                0,
                0,
                0,
                0,
            ]
        );

        let restored =
            dequantize(
                &tensor.shape,
                &quantized,
            );

        assert_eq!(
            restored.data,
            tensor.data
        );
    }

    #[test]
    fn rejects_non_finite_values() {
        let tensor =
            Tensor::new(
                &[2],
                vec![
                    1.0,
                    f32::NAN,
                ],
            );

        let error =
            quantize(
                &tensor,
            )
            .expect_err(
                "non-finite tensor should fail",
            );

        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData
        );
    }
}