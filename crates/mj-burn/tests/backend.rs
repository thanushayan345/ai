use mj_burn::{cpu_device, device_for_kind, training_device_for_kind, BackendKind};

#[test]
fn cpu_selection_uses_flex_and_training_adds_autodiff() {
    let cpu = device_for_kind(BackendKind::Cpu).unwrap();
    let training = training_device_for_kind(BackendKind::Cpu).unwrap();
    assert_eq!(cpu, cpu_device());
    assert_eq!(training, cpu);
    assert!(!cpu.is_autodiff());
    assert!(training.is_autodiff());
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cuda_selection_requires_the_opt_in_feature() {
    let error = device_for_kind(BackendKind::Cuda(0)).unwrap_err();
    assert!(error.to_string().contains("--features cuda"));
}
