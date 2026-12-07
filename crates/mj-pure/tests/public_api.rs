use mj_pure::{softmax_rows, Dense, Matrix, MjPureError, Mlp};

#[test]
fn public_api_runs_forward_pass() {
    let hidden = Dense::new(
        Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
        vec![0.0, 0.0],
    )
    .unwrap();
    let output = Dense::new(
        Matrix::from_rows(&[&[2.0, -1.0], &[1.0, 3.0]]).unwrap(),
        vec![0.5, -0.5],
    )
    .unwrap();

    let model = Mlp::new(hidden, output).unwrap();
    let input = Matrix::from_rows(&[&[1.0, -2.0]]).unwrap();
    let logits = model.forward(&input).unwrap();
    let probabilities = softmax_rows(&logits).unwrap();

    assert_eq!(logits.data(), &[2.5, -1.5]);
    let sum: f32 = probabilities.data().iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
}

#[test]
fn public_error_type_is_usable() {
    let err = Matrix::from_rows(&[]).unwrap_err();
    assert_eq!(err, MjPureError::EmptyMatrix);
}
