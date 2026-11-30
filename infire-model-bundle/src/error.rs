use std::io;

use crate::DType;

#[derive(thiserror::Error, Debug)]
pub enum Error {
    #[error("unsuppored safetensors DType: {0}")]
    UnsupporedSafeTensorsDType(safetensors::Dtype),
    #[error("safetensors error: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),
    #[error("execting tensor of shape {0:?} but found tensor of shape {1:?}")]
    WrongTensorShape(Vec<usize>, Vec<usize>),
    #[error("execting tensor of type {0:?} but found tensor of type {1:?}")]
    WrongTensorType(DType, DType),
    #[error("tokenizer error while parsing regex")]
    PreprocessorError,
    #[error("token {0} not found in vocabulary")]
    TokenNotFoundForLiteral(String),
    #[error("tensor {0} not found in directory")]
    TensorMissing(String),
    #[error("io error {0}")]
    IoError(#[from] io::Error),
    #[error("missing configuration file {0}")]
    ConfigFileMissing(&'static str),
    #[error("tokenizer error {0}")]
    TokenizerError(#[from] tokenizers::Error),
    #[error("failed to page lock tensor: {0}")]
    TensorPageLockFailure(Box<dyn std::error::Error + Send + Sync>),
}

pub type Result<T> = std::result::Result<T, Error>;
