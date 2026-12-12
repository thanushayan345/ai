pub mod numeric;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub mod fixture;
pub mod parity;
pub mod adam_reference;
