use mj_burn::{cpu_device, LanguageModelInference, ModelEvaluator};
use std::path::Path;

#[test]
fn explicit_device_loaders_report_missing_checkpoint() {
    let missing = Path::new("part11-checkpoint-does-not-exist");
    assert!(LanguageModelInference::load_on_device(missing, &cpu_device()).is_err());
    assert!(ModelEvaluator::from_checkpoint_on_device(missing, &cpu_device()).is_err());
}
