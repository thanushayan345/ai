pub mod numeric;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub mod adam_policy;
pub mod adam_reference;
pub mod fixture;
pub mod parity;
