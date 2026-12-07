use burn::prelude::*;
use mj_burn::{cpu_device, MjBurnError, Mlp, MlpConfig};

#[test]
fn forward_pass_produces_expected_shape() {
    let device = cpu_device();
    let model = Mlp::new(MlpConfig::new(3, 5, 2), &device).unwrap();
    let input = Tensor::<2>::from_floats([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);

    let output = model.forward(input).unwrap();

    assert_eq!(model.input_dim(), 3);
    assert_eq!(model.output_dim(), 2);
    assert_eq!(output.dims(), [2, 2]);
}

#[test]
fn invalid_configuration_is_rejected() {
    let device = cpu_device();
    let err = Mlp::new(MlpConfig::new(0, 4, 2), &device).unwrap_err();
    assert!(matches!(err, MjBurnError::InvalidConfig(_)));
}

#[test]
fn wrong_input_width_is_rejected() {
    let device = cpu_device();
    let model = Mlp::new(MlpConfig::new(3, 4, 2), &device).unwrap();
    let input = Tensor::<2>::from_floats([[1.0, 2.0]], &device);
    let err = model.forward(input).unwrap_err();
    assert!(matches!(
        err,
        MjBurnError::InputWidthMismatch {
            expected: 3,
            actual: 2
        }
    ));
}
