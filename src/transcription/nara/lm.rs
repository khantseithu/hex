//! Nara SAR's portable bilingual character 6-gram (`language.lm`, the
//! `NARALM01` format `sar_decoder.py` reads): sorted fixed-width n-gram
//! records searched in place, with KenLM-style backoff.

use std::collections::HashMap;
use std::path::Path;

use color_eyre::eyre::{Result, bail, eyre};
use serde::Deserialize;

const MAGIC: &[u8] = b"NARALM01";
pub(super) const HISTORY: usize = 5;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Header {
    vocab: Vec<String>,
    blocks: Vec<Block>,
    key_width: usize,
}

#[derive(Deserialize)]
struct Block {
    offset: usize,
    count: usize,
}

/// The last [`HISTORY`] word ids, oldest first.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(super) struct LmState {
    ids: [u32; HISTORY],
    len: u8,
}

impl LmState {
    fn ids(&self) -> &[u32] {
        &self.ids[..self.len as usize]
    }

    fn pushed(&self, id: u32) -> Self {
        let mut ids: Vec<u32> = self.ids().to_vec();
        ids.push(id);
        let tail = &ids[ids.len().saturating_sub(HISTORY)..];
        let mut state = Self::default();
        state.ids[..tail.len()].copy_from_slice(tail);
        state.len = tail.len() as u8;
        state
    }
}

pub(super) struct LanguageModel {
    data: Vec<u8>,
    start: usize,
    blocks: Vec<Block>,
    key_width: usize,
    vocab: HashMap<String, u32>,
    unknown: u32,
    bos: u32,
    advances: HashMap<(LmState, u32), (f64, LmState)>,
}

impl LanguageModel {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .map_err(|error| eyre!("could not read {}: {error}", path.display()))?;
        Self::from_bytes(data)
    }

    pub(super) fn from_bytes(data: Vec<u8>) -> Result<Self> {
        if data.len() < 12 || &data[..8] != MAGIC {
            bail!("invalid Nara SAR language model");
        }
        let length = u32::from_le_bytes(data[8..12].try_into().expect("four bytes")) as usize;
        let header: Header = serde_json::from_slice(
            data.get(12..12 + length)
                .ok_or_else(|| eyre!("truncated Nara SAR language model"))?,
        )?;
        let start = 12 + length;
        if !(1..=4).contains(&header.key_width) || header.blocks.len() < HISTORY + 1 {
            bail!("unsupported Nara SAR language model layout");
        }
        for (order, block) in header.blocks.iter().enumerate() {
            let record = (order + 1) * header.key_width + 8;
            if start + block.offset + block.count * record > data.len() {
                bail!("truncated Nara SAR language model");
            }
        }
        let vocab: HashMap<String, u32> = header
            .vocab
            .iter()
            .enumerate()
            .map(|(index, word)| (word.clone(), index as u32))
            .collect();
        let unknown = *vocab.get("<unk>").ok_or_else(|| eyre!("LM has no <unk>"))?;
        let bos = *vocab.get("<s>").ok_or_else(|| eyre!("LM has no <s>"))?;
        Ok(Self {
            data,
            start,
            blocks: header.blocks,
            key_width: header.key_width,
            vocab,
            unknown,
            bos,
            advances: HashMap::new(),
        })
    }

    pub(super) fn begin(&self) -> LmState {
        LmState::default().pushed(self.bos)
    }

    pub(super) fn word(&self, token: &str) -> u32 {
        let word = if token == " " { "▁" } else { token };
        self.vocab.get(word).copied().unwrap_or(self.unknown)
    }

    fn lookup(&self, ids: &[u32]) -> Option<(f32, f32)> {
        let block = self.blocks.get(ids.len().checked_sub(1)?)?;
        let width = self.key_width;
        let mut key = Vec::with_capacity(ids.len() * width);
        for id in ids {
            key.extend_from_slice(&id.to_be_bytes()[4 - width..]);
        }
        let record = key.len() + 8;
        let first = self.start + block.offset;
        let (mut low, mut high) = (0, block.count);
        while low < high {
            let middle = (low + high) / 2;
            let at = first + middle * record;
            match self.data[at..at + key.len()].cmp(&key) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => {
                    let value = |offset: usize| {
                        let bytes =
                            &self.data[at + key.len() + offset..at + key.len() + offset + 4];
                        f32::from_le_bytes(bytes.try_into().expect("four bytes"))
                    };
                    return Some((value(0), value(4)));
                }
            }
        }
        None
    }

    /// The log10 score of `word` after `state`, and the state after it.
    pub(super) fn advance(&mut self, state: LmState, word: u32) -> Result<(f64, LmState)> {
        if let Some(&cached) = self.advances.get(&(state, word)) {
            return Ok(cached);
        }
        let mut history = state.ids();
        let mut backoff = 0.0f64;
        let score = loop {
            let mut gram = history.to_vec();
            gram.push(word);
            if let Some((score, _)) = self.lookup(&gram) {
                break backoff + f64::from(score);
            }
            if history.is_empty() {
                bail!("Nara SAR language model is missing a unigram");
            }
            if let Some((_, context)) = self.lookup(history) {
                backoff += f64::from(context);
            }
            history = &history[1..];
        };
        let result = (score, state.pushed(word));
        if self.advances.len() > 1 << 20 {
            self.advances.clear();
        }
        self.advances.insert((state, word), result);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(ids: &[u8], score: f32, backoff: f32) -> Vec<u8> {
        let mut bytes = ids.to_vec();
        bytes.extend_from_slice(&score.to_le_bytes());
        bytes.extend_from_slice(&backoff.to_le_bytes());
        bytes
    }

    fn model() -> LanguageModel {
        let vocab = ["<unk>", "<s>", "</s>", "▁", "a", "b"];
        let unigrams: Vec<u8> = (0..6u8)
            .flat_map(|id| record(&[id], -1.0 - f32::from(id), -0.5))
            .collect();
        let bigrams = record(&[1, 4], -0.25, -0.125);
        let mut blocks = vec![
            serde_json::json!({"offset": 0, "count": 6}),
            serde_json::json!({"offset": unigrams.len(), "count": 1}),
        ];
        let end = unigrams.len() + bigrams.len();
        blocks.extend((0..4).map(|_| serde_json::json!({"offset": end, "count": 0})));
        let header = serde_json::to_vec(
            &serde_json::json!({"vocab": vocab, "blocks": blocks, "keyWidth": 1}),
        )
        .unwrap();
        let mut data = MAGIC.to_vec();
        data.extend_from_slice(&(header.len() as u32).to_le_bytes());
        data.extend(header);
        data.extend(unigrams);
        data.extend(bigrams);
        LanguageModel::from_bytes(data).unwrap()
    }

    #[test]
    fn scores_a_known_gram_and_backs_off_to_unigrams() {
        let mut lm = model();
        let start = lm.begin();
        let (score, after_a) = lm.advance(start, lm.word("a")).unwrap();
        assert_eq!(score, -0.25);
        let (score, _) = lm.advance(after_a, lm.word("b")).unwrap();
        assert_eq!(score, -0.125 - 0.5 - 6.0);
        assert_eq!(lm.word(" "), 3);
        assert_eq!(lm.word("z"), 0);
    }

    #[test]
    fn keeps_only_the_last_five_words() {
        let lm = model();
        let mut state = lm.begin();
        for _ in 0..8 {
            state = state.pushed(4);
        }
        assert_eq!(state.ids(), &[4, 4, 4, 4, 4]);
    }
}
