use thiserror::Error;

/// Errors returned by PandaROCS operations.
#[derive(Debug, Error)]
pub enum PandaRocsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Parse error in {format} at line {line}: {message}")]
    Parse {
        format: &'static str,
        line: usize,
        message: String,
    },

    #[error("Empty or invalid molecule '{name}': {reason}")]
    InvalidMolecule { name: String, reason: String },

    #[error("Invalid .prodb database: {0}")]
    InvalidDatabase(String),

    #[error("Unsupported file format for path: {0}")]
    UnsupportedFormat(String),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("GPU compute error: {0}")]
    Gpu(String),
}

pub type Result<T> = std::result::Result<T, PandaRocsError>;
