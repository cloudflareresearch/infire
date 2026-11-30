use cuda_jit::TensorMap;
use safetensors::Dtype as SafeTensorsDType;
use serde::Deserialize;

use crate::Error;

#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    Bfloat16,
    Float16,
    Float32,
    Float8E4M3,
    Int32,
    Uint8,
    Uint32,
    Uint64,
    Custom,
}

impl DType {
    pub fn byte_size(&self) -> usize {
        match self {
            DType::Bfloat16 | DType::Float16 => 2,
            DType::Float32 => 4,
            DType::Float8E4M3 => 1,
            DType::Int32 => 4,
            DType::Uint8 => 1,
            DType::Uint32 => 4,
            DType::Uint64 => 8,
            // `Custom` only ever originates from `TensorMap` (a device-side
            // CUtensorMap handle), never from a deserialized model bundle
            // (`TryFrom<SafeTensorsDType>` cannot produce it), so it has no
            // meaningful host byte size.
            DType::Custom => unreachable!(
                "byte_size() called on Custom (CUtensorMap) dtype, which is a device-only handle"
            ),
        }
    }
}

impl TryFrom<SafeTensorsDType> for DType {
    type Error = Error;

    fn try_from(dtype: SafeTensorsDType) -> Result<Self, Self::Error> {
        match dtype {
            SafeTensorsDType::BF16 => Ok(Self::Bfloat16),
            SafeTensorsDType::F16 => Ok(Self::Float16),
            SafeTensorsDType::F32 => Ok(Self::Float32),
            SafeTensorsDType::F8_E4M3 => Ok(Self::Float8E4M3),
            SafeTensorsDType::I32 => Ok(Self::Int32),
            SafeTensorsDType::U8 => Ok(Self::Uint8),
            SafeTensorsDType::U32 => Ok(Self::Uint32),
            SafeTensorsDType::U64 => Ok(Self::Uint64),
            _ => Err(Error::UnsupporedSafeTensorsDType(dtype)),
        }
    }
}

pub trait DTypeSupport: Default + Clone + Copy {
    const DTYPE: DType;
    const INFIRE_TYPE: &str;
}

impl DTypeSupport for half::bf16 {
    const DTYPE: DType = DType::Bfloat16;

    const INFIRE_TYPE: &str = "bf16";
}

impl DTypeSupport for half::f16 {
    const DTYPE: DType = DType::Float16;

    const INFIRE_TYPE: &str = "f16";
}

impl DTypeSupport for f32 {
    const DTYPE: DType = DType::Float32;

    const INFIRE_TYPE: &str = "f32";
}

impl DTypeSupport for usize {
    const DTYPE: DType = DType::Uint64;

    const INFIRE_TYPE: &str = "u64";
}

impl DTypeSupport for u32 {
    const DTYPE: DType = DType::Uint32;

    const INFIRE_TYPE: &str = "u32";
}

impl DTypeSupport for i32 {
    const DTYPE: DType = DType::Int32;

    const INFIRE_TYPE: &str = "i32";
}

impl DTypeSupport for u8 {
    const DTYPE: DType = DType::Uint8;

    const INFIRE_TYPE: &str = "u8";
}

impl<T: DTypeSupport> DTypeSupport for TensorMap<T> {
    const DTYPE: DType = DType::Custom;

    const INFIRE_TYPE: &str = "CUtensorMap";
}
