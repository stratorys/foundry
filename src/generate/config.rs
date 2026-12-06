use std::fs;
use std::io::ErrorKind;
use std::num::NonZeroUsize;
use std::path::Path;

use serde::Deserialize;
use tracing::error;

use crate::generate::error::GenerationConfigError;
use crate::generate::{
    GenerateError,
    RandomSampling,
    Sampling,
};

const GENERATION_CONFIG_FILE: &str = "generation_config.json";
const MAX_GENERATION_CONFIG_BYTES: u64 = 1024 * 1024;
// transformers GenerationConfig defaults, used when the file leaves a value
// out.
const DEFAULT_TEMPERATURE: f32 = 1.0;
const DEFAULT_TOP_K: usize = 50;
const DEFAULT_TOP_P: f32 = 1.0;
const DEFAULT_MIN_P: f32 = 0.0;
const DEFAULT_REPETITION_PENALTY: f32 = 1.0;

// A missing generation_config.json behaves like the default: greedy, without
// stop IDs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationConfig {
    eos_token_id: Option<Vec<u32>>,
    do_sample: bool,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
}

// Values given by the user, which take precedence over the file. Any given
// value turns sampling on.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

impl SamplingOverrides {
    fn is_empty(&self) -> bool { *self == Self::default() }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EosTokenId {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
struct GenerationConfigFile {
    #[serde(default)]
    eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    do_sample: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
}

impl GenerationConfig {
    // A snapshot without generation_config.json gives None.
    pub fn open(directory: &Path) -> Result<Option<Self>, GenerationConfigError> {
        let path = directory.join(GENERATION_CONFIG_FILE);
        let read_error = |error| {
            error!(
                message = "Reading the generation config failed.",
                path = %path.display(),
                %error,
            );
            GenerationConfigError::Read
        };
        let bytes = match fs::metadata(&path) {
            Ok(metadata) => metadata.len(),
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(read_error(error)),
        };
        if bytes > MAX_GENERATION_CONFIG_BYTES {
            error!(
                message = "Generation config exceeds the maximum size.",
                path = %path.display(),
                bytes,
                max_bytes = MAX_GENERATION_CONFIG_BYTES,
            );
            return Err(GenerationConfigError::TooLarge);
        }
        Self::from_json(&fs::read(&path).map_err(read_error)?).map(Some)
    }

    pub fn from_json(json: &[u8]) -> Result<Self, GenerationConfigError> {
        let file: GenerationConfigFile = serde_json::from_slice(json).map_err(|error| {
            error!(message = "Generation config is not valid JSON.", %error);
            GenerationConfigError::Parse
        })?;
        Ok(Self {
            eos_token_id: file.eos_token_id.map(|eos_token_id| match eos_token_id {
                EosTokenId::One(id) => vec![id],
                EosTokenId::Many(ids) => ids,
            }),
            do_sample: file.do_sample,
            temperature: file.temperature,
            top_k: file.top_k,
            top_p: file.top_p,
            min_p: file.min_p,
            repetition_penalty: file.repetition_penalty,
        })
    }

    pub fn eos_token_id(&self) -> Option<&[u32]> { self.eos_token_id.as_deref() }

    // Each value comes from the overrides, then the file, then the
    // transformers default. A top_k of 0 disables top-k, as in transformers.
    pub fn sampling(
        &self,
        overrides: &SamplingOverrides,
        seed: u64,
    ) -> Result<Sampling, GenerateError> {
        if !self.do_sample && overrides.is_empty() {
            return Ok(Sampling::Greedy);
        }
        RandomSampling::new(
            overrides
                .temperature
                .or(self.temperature)
                .unwrap_or(DEFAULT_TEMPERATURE),
            NonZeroUsize::new(overrides.top_k.or(self.top_k).unwrap_or(DEFAULT_TOP_K)),
            overrides.top_p.or(self.top_p).unwrap_or(DEFAULT_TOP_P),
            overrides.min_p.or(self.min_p).unwrap_or(DEFAULT_MIN_P),
            overrides
                .repetition_penalty
                .or(self.repetition_penalty)
                .unwrap_or(DEFAULT_REPETITION_PENALTY),
            seed,
        )
        .map(Sampling::Random)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use crate::generate::error::GenerationConfigError;
    use crate::generate::{
        GenerationConfig,
        RandomSampling,
        Sampling,
        SamplingOverrides,
    };

    #[test]
    fn llama_3_config_samples_with_its_values_and_transformers_defaults() {
        let config = GenerationConfig::from_json(
            br#"{
                "bos_token_id": 128000,
                "do_sample": true,
                "eos_token_id": [128001, 128008, 128009],
                "temperature": 0.6,
                "top_p": 0.9,
                "transformers_version": "4.45.0.dev0"
            }"#,
        )
        .expect("the config is valid");
        assert_eq!(
            config.eos_token_id(),
            Some(&[128_001, 128_008, 128_009][..]),
            "the three stop IDs"
        );
        assert_eq!(
            config.sampling(&SamplingOverrides::default(), 7),
            RandomSampling::new(0.6, NonZeroUsize::new(50), 0.9, 0.0, 1.0, 7).map(Sampling::Random),
            "temperature and top-p from the file, top-k 50 by default"
        );
    }

    #[test]
    fn single_eos_and_missing_do_sample_give_a_list_and_greedy() {
        let config = GenerationConfig::from_json(br#"{ "eos_token_id": 2, "temperature": 0.7 }"#)
            .expect("the config is valid");
        assert_eq!(
            config.eos_token_id(),
            Some(&[2][..]),
            "one stop ID becomes a list"
        );
        assert_eq!(
            config.sampling(&SamplingOverrides::default(), 0),
            Ok(Sampling::Greedy),
            "do_sample defaults to false"
        );
    }

    #[test]
    fn invalid_json_is_rejected() {
        assert_eq!(
            GenerationConfig::from_json(b"{").err(),
            Some(GenerationConfigError::Parse),
            "truncated JSON"
        );
    }

    #[test]
    fn overrides_take_precedence_and_turn_sampling_on() {
        let greedy_file = GenerationConfig::from_json(br#"{ "temperature": 0.7, "top_p": 0.8 }"#)
            .expect("the config is valid");
        let overrides = SamplingOverrides {
            temperature: Some(0.9),
            ..SamplingOverrides::default()
        };
        assert_eq!(
            [
                greedy_file.sampling(&overrides, 3),
                GenerationConfig::default().sampling(&SamplingOverrides::default(), 3),
            ],
            [
                RandomSampling::new(0.9, NonZeroUsize::new(50), 0.8, 0.0, 1.0, 3)
                    .map(Sampling::Random),
                Ok(Sampling::Greedy),
            ],
            "a given temperature samples with the file top-p, no file and no option is greedy"
        );
    }
}
