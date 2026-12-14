//! Nara SAR's final decoder (`sar_decoder.py`): CTC prefix beam search over
//! each frame's top logits, scored with the character LM and kept to legal
//! Burmese syllables. Ties and ordering follow the Python reference exactly.

use std::collections::HashMap;

use color_eyre::eyre::{Result, bail};

use super::lm::{LanguageModel, LmState};
use super::syllables::SyllableGate;

pub(super) const BEAM: usize = 16;
pub(super) const TOP_K: usize = 10;
pub(super) const ALPHA: f64 = 0.6;
pub(super) const BLANK: u32 = 0;

#[derive(Clone, Copy)]
struct Beam {
    blank: f64,
    non_blank: f64,
    lm: f64,
    state: LmState,
    gate: u32,
}

impl Beam {
    fn total(&self) -> f64 {
        logsum(self.blank, self.non_blank)
    }

    fn score(&self) -> f64 {
        self.total() + ALPHA * self.lm
    }
}

fn logsum(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let high = a.max(b);
    high + ((a - high).exp() + (b - high).exp()).ln()
}

/// Prefixes in first-touched order, as the reference's dict keeps them.
#[derive(Default)]
struct Following {
    order: Vec<(String, Beam)>,
    index: HashMap<String, usize>,
}

impl Following {
    fn entry(&mut self, prefix: &str, meta: (f64, LmState, u32)) -> &mut Beam {
        let at = match self.index.get(prefix) {
            Some(&at) => at,
            None => {
                self.order.push((
                    prefix.to_owned(),
                    Beam {
                        blank: f64::NEG_INFINITY,
                        non_blank: f64::NEG_INFINITY,
                        lm: 0.0,
                        state: LmState::default(),
                        gate: 0,
                    },
                ));
                self.index.insert(prefix.to_owned(), self.order.len() - 1);
                self.order.len() - 1
            }
        };
        let beam = &mut self.order[at].1;
        (beam.lm, beam.state, beam.gate) = meta;
        beam
    }
}

/// The highest logits of one frame, best first, lower token id first on ties.
pub(super) fn top_k(row: &[f32]) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(TOP_K + 1);
    for (index, &value) in row.iter().enumerate() {
        if best.len() == TOP_K && value <= best[TOP_K - 1].1 {
            continue;
        }
        let at = best.partition_point(|&(_, kept)| kept >= value);
        best.insert(at, (index as u32, value));
        best.truncate(TOP_K);
    }
    best
}

pub(super) struct Decoder {
    tokens: Vec<Option<String>>,
    lm: LanguageModel,
    gate: SyllableGate,
}

impl Decoder {
    pub(super) fn new(tokens: Vec<Option<String>>, lm: LanguageModel) -> Self {
        Self {
            tokens,
            lm,
            gate: SyllableGate::new(),
        }
    }

    pub(super) fn decode(
        &mut self,
        rows: impl IntoIterator<Item = Vec<(u32, f32)>>,
        cancelled: impl Fn() -> bool,
    ) -> Result<String> {
        let mut beams = vec![(
            String::new(),
            Beam {
                blank: 0.0,
                non_blank: f64::NEG_INFINITY,
                lm: 0.0,
                state: self.lm.begin(),
                gate: SyllableGate::START,
            },
        )];
        for candidates in rows {
            if cancelled() {
                bail!("transcription was cancelled");
            }
            let Some(&(_, shift)) = candidates.first() else {
                continue;
            };
            let shift = f64::from(shift);
            let mut following = Following::default();
            for (prefix, beam) in &beams {
                let total = beam.total();
                let last = prefix.chars().last();
                let meta = (beam.lm, beam.state, beam.gate);
                for &(index, value) in &candidates {
                    let lp = f64::from(value) - shift;
                    if index == BLANK {
                        let item = following.entry(prefix, meta);
                        item.blank = logsum(item.blank, total + lp);
                        continue;
                    }
                    let Some(Some(token)) = self.tokens.get(index as usize) else {
                        continue;
                    };
                    let Some(next_gate) = self.gate.step(beam.gate, index, token) else {
                        continue;
                    };
                    let word = self.lm.word(token);
                    let (next_score, next_state) = self.lm.advance(beam.state, word)?;
                    let repeats = {
                        let mut chars = token.chars();
                        matches!((chars.next(), chars.next(), last), (Some(c), None, Some(l)) if c == l)
                    };
                    let probability = if repeats {
                        let item = following.entry(prefix, meta);
                        item.non_blank = logsum(item.non_blank, beam.non_blank + lp);
                        beam.blank + lp
                    } else {
                        total + lp
                    };
                    let mut next_prefix = prefix.clone();
                    next_prefix.push_str(token);
                    let item = following
                        .entry(&next_prefix, (beam.lm + next_score, next_state, next_gate));
                    item.non_blank = logsum(item.non_blank, probability);
                }
            }
            if following.order.is_empty() {
                bail!("Nara SAR's decoder has no legal beam");
            }
            let mut next = following.order;
            next.sort_by(|a, b| {
                b.1.score()
                    .partial_cmp(&a.1.score())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            next.truncate(BEAM);
            beams = next;
        }
        let legal: Vec<&(String, Beam)> = beams
            .iter()
            .filter(|(_, beam)| self.gate.can_finish(beam.gate))
            .collect();
        let pool: Vec<&(String, Beam)> = if legal.is_empty() {
            beams.iter().collect()
        } else {
            legal
        };
        let mut best = pool[0];
        for candidate in &pool[1..] {
            if candidate.1.score() > best.1.score() {
                best = candidate;
            }
        }
        Ok(best.0.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_orders_by_value_then_lower_id() {
        let row = [0.5, 2.0, 2.0, -1.0, 3.0, 2.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.45];
        let ids: Vec<u32> = top_k(&row).into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![4, 1, 2, 5, 0, 11, 10, 9, 8, 7]);
    }

    #[test]
    fn logsum_adds_probabilities_in_log_space() {
        assert!((logsum(0.5f64.ln(), 0.25f64.ln()) - 0.75f64.ln()).abs() < 1e-12);
        assert_eq!(logsum(f64::NEG_INFINITY, -2.0), -2.0);
    }
}
