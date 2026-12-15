//! PyTorch (`.pth`) and safetensors checkpoints → ncnn models, without
//! executing anything: [`pth`] interprets the pickle with an allow-list,
//! [`safetensors`] is plain data. Used at build time for the bundled models
//! (`cargo xtask models`) and by the app to import a user's model.

pub mod convert;
mod import;
pub mod pth;
pub mod safetensors;

pub use import::{Arch, Imported, import, load};
pub use pth::Tensor;
