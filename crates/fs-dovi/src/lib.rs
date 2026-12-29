//! Writes bitstream metadata into the encoded video: Dolby Vision and HDR10.
//!
//! Dolby Vision is kept across an HEVC re-encode: [`read_source_rpus`] collects
//! the per-frame RPU NALs from the source (as a video-only Matroska stream),
//! [`prepare_rpus`] maps them onto the output frames, and [`inject`] appends
//! them to the encoded Matroska file together with the DOVI configuration
//! record.
//!
//! [`add_hdr10`] adds the HDR10 static metadata (mastering display and light
//! levels) that hardware HEVC and AV1 encoders leave out.
#![forbid(unsafe_code)]

mod config;
mod ebml;
mod hdr10;
mod inject;
mod mkv;
mod rewrite;
mod rpu;
mod source;

pub use config::{DoviConfig, dv_level};
pub use hdr10::{Hdr10, Hdr10Stats, LightLevel, Mastering, add_hdr10};
pub use inject::{InjectStats, inject};
pub use rpu::{Conversion, Crop, Geometry, has_active_area, prepare_rpus};
pub use source::{SourceFrame, SourceRpus, read_source_rpus};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cancelled")]
    Cancelled,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("invalid Matroska stream: {0}")]
    Matroska(String),
    #[error("unsupported video stream: {0}")]
    Unsupported(String),
    #[error("the source has no Dolby Vision RPU data")]
    NoRpu,
    #[error("the source has {available} frames but the output needs {needed}")]
    ShortSource { needed: usize, available: usize },
    #[error("bad Dolby Vision RPU for output frame {frame}: {message}")]
    Rpu { frame: usize, message: String },
    #[error("output frames do not match the source: {0}")]
    FrameMismatch(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

pub type Result<T> = std::result::Result<T, Error>;
