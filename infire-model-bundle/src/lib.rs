mod dtype;
mod error;
mod model_config;
mod safetensors;

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use tokenizers::Tokenizer;

pub use self::error::{Error, Result};
pub use self::model_config::{
    ActivationType, Kimi2SpecificConfig, Llama3SpecificConfig, Llama4SpecificConfig, ModelConfig,
    ModelType, MoeScoringFunction, RopeScalingConfig, RopeScalingLLama3, RopeScalingYarn,
};
use self::safetensors::open_safetensors_file;
pub use crate::dtype::{DType, DTypeSupport};
pub use crate::safetensors::{PageLockGuard, Tensor};

#[derive(Deserialize, Debug)]
pub struct ChatTemplate {
    chat_template: String,
}

pub struct ModelBundle {
    config: ModelConfig,
    tokenizer: Arc<Tokenizer>,
    chat_template: Option<String>,
    tensors: HashMap<String, Tensor>,
}

/// #Safety: the things that are unsendable in SafeTensors are the memory map and some Rcs, however
/// it is totally fine to send the whole struct, as none of the inner fields is exposed independently.
unsafe impl Send for ModelBundle {}

impl ModelBundle {
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut ModelConfig {
        &mut self.config
    }

    pub fn tensors(&self) -> &HashMap<String, Tensor> {
        &self.tensors
    }

    pub fn tokenizer(&self) -> Arc<Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    pub fn chat_template(&self) -> &str {
        self.chat_template.as_ref().unwrap()
    }

    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let dir = fs::read_dir(&path)?;

        let mut config: Option<ModelConfig> = None;
        let mut tokenizer: Option<Tokenizer> = None;
        let mut tensors = HashMap::new();
        let mut chat_template: Option<String> = None;

        std::thread::scope(|scope| -> Result<()> {
            let mut tensor_openers = Vec::new();

            for entry in dir {
                let entry = entry?;

                match entry.file_name().as_encoded_bytes() {
                    b"config.json" => {
                        config = Some(ModelConfig::parse(entry.path())?);
                    }
                    b"tokenizer.json" => {
                        let mut t = tokenizers::Tokenizer::from_file(entry.path())?;
                        t.set_encode_special_tokens(true);
                        tokenizer = Some(t);
                    }
                    b"tokenizer_config.json" => {
                        let data = fs::read(entry.path())?;
                        if let Ok(template) = serde_json::from_slice::<ChatTemplate>(&data) {
                            if chat_template.is_some() {
                                println!("Warning: multiple chat templates found");
                            }
                            chat_template = Some(template.chat_template);
                        }
                    }
                    b"chat_template.jinja" => {
                        if chat_template.is_some() {
                            println!("Warning: multiple chat templates found");
                        }
                        chat_template = Some(fs::read_to_string(entry.path())?)
                    }
                    filename if filename.ends_with(b".safetensors") => {
                        tensor_openers
                            .push(scope.spawn(move || open_safetensors_file(entry.path())));
                    }
                    _ => {}
                }
            }

            for t in tensor_openers {
                tensors.extend(t.join().unwrap()?);
            }

            Ok(())
        })?;

        let Some(config) = config else {
            return Err(Error::ConfigFileMissing("config.json"));
        };

        let Some(tokenizer) = tokenizer else {
            return Err(Error::ConfigFileMissing("tokenizer.json"));
        };

        if tensors.is_empty() {
            return Err(Error::ConfigFileMissing("*.safetensors"));
        }

        Ok(ModelBundle {
            config,
            tokenizer: Arc::new(tokenizer),
            chat_template,
            tensors,
        })
    }

    pub fn get_checked_tensor<S>(&self, name: S, shape: &[usize]) -> Result<Tensor>
    where
        S: AsRef<str>,
    {
        let tensor = self
            .tensors
            .get(name.as_ref())
            .ok_or_else(|| Error::TensorMissing(name.as_ref().to_string()))?;

        let view_shape = tensor.shape();

        if view_shape != shape {
            return Err(Error::WrongTensorShape(view_shape.to_vec(), shape.to_vec()));
        }

        Ok(tensor.clone())
    }

    pub fn size(&self) -> usize {
        self.tensors.values().map(|t| t.byte_size()).sum()
    }
}

impl Drop for ModelBundle {
    fn drop(&mut self) {
        let t = std::mem::take(&mut self.tensors);
        std::thread::spawn(move || t);
    }
}
