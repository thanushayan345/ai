use mj_pure::{clip_grad_global_norm, AdamW, Matrix, Var};

fn forward(input: &Var, w1: &Var, w2: &Var, targets: &[usize]) -> Var {
    let hidden = input.matmul(w1).unwrap().gelu();
    hidden
        .matmul(w2)
        .unwrap()
        .cross_entropy_with_logits(targets)
        .unwrap()
}

#[test]
fn small_classifier_training_reduces_loss() {
    let input = Var::constant(
        Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0], &[-1.0, 0.0], &[0.0, -1.0]]).unwrap(),
    );
    let targets = [0, 1, 0, 1];

    let w1 = Var::leaf(
        Matrix::from_rows(&[&[0.2, -0.3, 0.4, 0.1], &[-0.5, 0.2, 0.3, -0.4]]).unwrap(),
        true,
    );
    let w2 = Var::leaf(
        Matrix::from_rows(&[&[0.3, -0.2], &[-0.4, 0.5], &[0.2, 0.1], &[0.6, -0.3]]).unwrap(),
        true,
    );
    let params = vec![w1.clone(), w2.clone()];
    let mut optimizer = AdamW::new(0.05, 1e-3).unwrap();

    let initial_loss = forward(&input, &w1, &w2, &targets).item().unwrap();
    for _ in 0..300 {
        for param in &params {
            param.zero_grad();
        }
        let loss = forward(&input, &w1, &w2, &targets);
        loss.backward().unwrap();
        clip_grad_global_norm(&params, 1.0).unwrap();
        optimizer.step(&params).unwrap();
    }
    let final_loss = forward(&input, &w1, &w2, &targets).item().unwrap();

    assert!(initial_loss.is_finite());
    assert!(final_loss.is_finite());
    assert!(
        final_loss < initial_loss * 0.5,
        "loss should fall clearly: initial={initial_loss}, final={final_loss}"
    );
}
