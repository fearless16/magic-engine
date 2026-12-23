mod matvec;
mod relu;

pub mod add;
pub mod attention_score;
pub mod attention_weights;
pub mod f16_matvec;
pub mod mul;
pub mod multi_head_attention;
pub mod q8_0_matvec;
pub mod rmsnorm;
pub mod rope;
pub mod silu;
pub mod single_head_attention;
pub mod softmax;
pub mod weighted_sum;

pub use matvec::matvec;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_product_works() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];

        assert_eq!(dot(&a, &b), 32.0);
    }
}
