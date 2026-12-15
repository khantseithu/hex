//! Nara SAR (`YeeNyunn/nara-sar`, Apache-2.0; powered by Nara SAR): Burmese,
//! English, and mixed speech through its int8 ONNX acoustic model, then the
//! release's own final decoder (character LM, beam 16, Burmese syllable gate).
//! A port of the release's `transcribe.py`; greedy CTC is never substituted.

mod decoder;
mod lm;
mod syllables;

use std::path::{Path, PathBuf};

use color_eyre::eyre::{Result, bail, eyre};
use serde::Deserialize;

pub(crate) const ARCHITECTURE: &str = "nara_sar";
pub(crate) const LANGUAGE_MODEL_FILE: &str = "nara-sar-language.lm";
pub(crate) const CONFIG_FILE: &str = "nara-sar.json";

const SAMPLE_RATE: usize = 16_000;
const CHUNK: usize = 10 * SAMPLE_RATE;
const MIN_CHUNK: usize = 8 * SAMPLE_RATE;
const SEARCH: usize = 2 * SAMPLE_RATE;
const WINDOW: usize = 3_200;
const STEP: usize = 320;
const TAIL: usize = 4_000;
const MAX_CHUNK: usize = 168_000;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Config {
    checkpoint: String,
    sample_rate: usize,
    blank_id: u32,
    vocab_size: usize,
    beam: usize,
    topk: usize,
    alpha: f64,
    beta: f64,
    id2char: std::collections::HashMap<u32, String>,
}

pub(crate) const MODEL_FILE: &str = "nara-sar-acoustic.onnx";

pub(crate) fn is_model_file(path: &Path) -> bool {
    path.file_name().is_some_and(|name| name == MODEL_FILE)
}

/// The files beside the acoustic model in Hex's models folder.
pub(crate) fn companion_paths(model: &Path) -> (PathBuf, PathBuf) {
    let folder = model.parent().unwrap_or(Path::new("."));
    (folder.join(LANGUAGE_MODEL_FILE), folder.join(CONFIG_FILE))
}

pub(crate) struct NaraSar {
    session: ort::session::Session,
    decoder: decoder::Decoder,
    vocab_size: usize,
}

fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(4, usize::from)
        .clamp(1, 8)
}

/// The final decoder for the acoustic model at `model`, and its vocab size.
fn decoder_for(model: &Path) -> Result<(decoder::Decoder, usize)> {
    let (lm_path, config_path) = companion_paths(model);
    let config: Config = serde_json::from_slice(
        &std::fs::read(&config_path)
            .map_err(|error| eyre!("could not read {}: {error}", config_path.display()))?,
    )?;
    if config.checkpoint != "run3-step_6000"
        || config.sample_rate != SAMPLE_RATE
        || config.blank_id != decoder::BLANK
        || config.vocab_size != 9865
        || config.beam != decoder::BEAM
        || config.topk != decoder::TOP_K
        || config.alpha != decoder::ALPHA
        || config.beta != 0.0
    {
        bail!("Nara SAR's decoder config does not match this build");
    }
    let mut tokens = vec![None; config.vocab_size];
    for (id, token) in config.id2char {
        if let Some(slot) = tokens.get_mut(id as usize) {
            *slot = Some(token);
        }
    }
    let lm = lm::LanguageModel::open(&lm_path)?;
    Ok((decoder::Decoder::new(tokens, lm), config.vocab_size))
}

impl NaraSar {
    pub(crate) fn load(model: &Path) -> Result<Self> {
        let (decoder, vocab_size) = decoder_for(model)?;
        let session = ort::session::Session::builder()
            .and_then(|builder| {
                builder
                    .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
                    .map_err(Into::into)
            })
            .and_then(|builder| builder.with_intra_threads(threads()).map_err(Into::into))
            .and_then(|builder| builder.with_inter_threads(1).map_err(Into::into))
            .and_then(|mut builder| builder.commit_from_file(model))
            .map_err(|error| eyre!("could not load Nara SAR's acoustic model: {error}"))?;
        let mut model = Self {
            session,
            decoder,
            vocab_size,
        };
        let noise: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| ((i * 7919 % 2003) as f32 / 1001.5 - 1.0) * 0.01)
            .collect();
        model.logits(&normalize(&noise))?;
        Ok(model)
    }

    fn logits(&mut self, values: &[f32]) -> Result<(usize, Vec<f32>)> {
        let input = ort::value::TensorRef::from_array_view(([1usize, values.len()], values))
            .map_err(|error| eyre!("Nara SAR input: {error}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["audio" => input])
            .map_err(|error| eyre!("Nara SAR inference failed: {error}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| eyre!("Nara SAR output: {error}"))?;
        if shape.len() != 3
            || shape[2] as usize != self.vocab_size
            || !data.iter().all(|v| v.is_finite())
        {
            bail!("Nara SAR returned invalid acoustic output");
        }
        Ok((shape[1] as usize, data.to_vec()))
    }

    /// Text for a whole 16 kHz mono clip, chunked as the reference chunks it.
    pub(crate) fn transcribe(
        &mut self,
        samples: &[f32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<String> {
        let mut parts = Vec::new();
        for range in chunks(samples) {
            if cancelled() {
                bail!("transcription was cancelled");
            }
            let values = normalize(&samples[range]);
            if values.len() > MAX_CHUNK {
                bail!("Nara SAR chunk exceeds the model's bounds");
            }
            if !values.iter().any(|value| value.abs() > 1e-5) {
                continue;
            }
            let (frames, logits) = self.logits(&values)?;
            let vocab = self.vocab_size;
            let rows = (0..frames)
                .map(|frame| decoder::top_k(&logits[frame * vocab..(frame + 1) * vocab]));
            let text = self.decoder.decode(rows, cancelled)?;
            let text = text.trim();
            if !text.is_empty() {
                parts.push(text.to_owned());
            }
        }
        Ok(parts.join(" "))
    }
}

/// `transcribe.py`'s `chunks`: about 10 s each, cut at the quietest 200 ms of
/// the last 2 s, never under 8 s, and a remainder under 250 ms joins the last.
fn chunks(samples: &[f32]) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < samples.len() {
        let mut end = (start + CHUNK).min(samples.len());
        if end < samples.len() {
            let limit = end;
            let mut quietest = f64::INFINITY;
            let mut at = limit - SEARCH;
            while at <= limit - WINDOW {
                let energy: f64 = samples[at..(at + WINDOW).min(samples.len())]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum();
                if energy < quietest {
                    quietest = energy;
                    end = (start + MIN_CHUNK).max(at + WINDOW / 2);
                }
                at += STEP;
            }
        }
        if samples.len() - end < TAIL {
            end = samples.len();
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

fn normalize(samples: &[f32]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mean = samples.iter().map(|&v| f64::from(v)).sum::<f64>() / samples.len() as f64;
    let centered: Vec<f64> = samples.iter().map(|&v| f64::from(v) - mean).collect();
    let power = centered.iter().map(|v| v * v).sum::<f64>() / centered.len() as f64;
    let scale = (power + 1e-5).sqrt();
    centered.into_iter().map(|v| (v / scale) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_the_clip_in_bounded_pieces() {
        let samples: Vec<f32> = (0..25 * SAMPLE_RATE)
            .map(|i| ((i % 97) as f32 - 48.0) / 48.0)
            .collect();
        let ranges = chunks(&samples);
        assert_eq!(ranges.first().map(|r| r.start), Some(0));
        assert_eq!(ranges.last().map(|r| r.end), Some(samples.len()));
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
        assert!(ranges.iter().all(|r| r.len() <= MAX_CHUNK));
    }

    #[test]
    fn a_clip_within_one_chunk_is_one_chunk() {
        assert_eq!(chunks(&vec![0.1; CHUNK]), vec![0..CHUNK]);
    }

    #[test]
    fn normalize_gives_zero_mean_unit_variance() {
        let values = normalize(&[1.0, 3.0, 1.0, 3.0]);
        let mean: f32 = values.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6);
        assert!((values[1] - 1.0).abs() < 1e-4);
    }

    #[derive(Deserialize)]
    struct ReferenceChunk {
        rows: Vec<Vec<(u32, f32)>>,
        text: String,
    }

    /// Decodes top-k rows the Python reference dumped and compares its text.
    #[test]
    #[ignore = "needs HEX_NARA_DIR and HEX_NARA_ROWS from the Python reference"]
    fn decodes_reference_rows_like_the_python_decoder() {
        let folder = PathBuf::from(std::env::var("HEX_NARA_DIR").unwrap());
        let rows = std::fs::read(std::env::var("HEX_NARA_ROWS").unwrap()).unwrap();
        let chunks: Vec<ReferenceChunk> = serde_json::from_slice(&rows).unwrap();
        let (mut decoder, _) = decoder_for(&folder.join(MODEL_FILE)).unwrap();
        for chunk in chunks {
            let text = decoder.decode(chunk.rows, || false).unwrap();
            assert_eq!(text.trim(), chunk.text);
        }
    }

    #[test]
    #[ignore = "needs HEX_NARA_DIR with the Nara SAR release and HEX_NARA_WAV"]
    fn transcribes_a_real_clip() {
        let folder = PathBuf::from(std::env::var("HEX_NARA_DIR").unwrap());
        let wav = PathBuf::from(std::env::var("HEX_NARA_WAV").unwrap());
        let mut reader = hound::WavReader::open(&wav).unwrap();
        assert_eq!(reader.spec().sample_rate, 16_000);
        let samples: Vec<f32> = match reader.spec().sample_format {
            hound::SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
            hound::SampleFormat::Int => reader
                .samples::<i16>()
                .map(|sample| f32::from(sample.unwrap()) / 32_768.0)
                .collect(),
        };
        let mut model = NaraSar::load(&folder.join(MODEL_FILE)).unwrap();
        let started = std::time::Instant::now();
        let text = model.transcribe(&samples, &|| false).unwrap();
        eprintln!(
            "{:.2}s for {:.2}s: {text}",
            started.elapsed().as_secs_f64(),
            samples.len() as f64 / 16_000.0
        );
        assert!(!text.is_empty());
    }
}
