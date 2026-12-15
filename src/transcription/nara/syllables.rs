//! Nara SAR's Burmese structural syllable gate (`sar_syllables.py`, Apache-2.0,
//! Nara contributors), ported without a syllable list: the beam may only grow
//! prefixes whose Burmese runs can still form legal syllables.

use std::collections::HashMap;

const VIRAMA: char = '\u{1039}';
const ASAT: char = '\u{103A}';
const MAX_SYLLABLE: usize = 10;

fn consonant(c: char) -> bool {
    ('\u{1000}'..='\u{1021}').contains(&c)
}

fn independent(c: char) -> bool {
    ('\u{1023}'..='\u{102A}').contains(&c)
}

fn symbol(c: char) -> bool {
    ('\u{104C}'..='\u{104F}').contains(&c)
}

fn extra_consonant(c: char) -> bool {
    c == '\u{103F}' || ('\u{1050}'..='\u{1059}').contains(&c)
}

fn onset(c: char) -> bool {
    consonant(c) || independent(c) || symbol(c) || extra_consonant(c)
}

fn asat_base(c: char) -> bool {
    consonant(c) || extra_consonant(c) || independent(c)
}

fn medial(c: char) -> bool {
    ('\u{103B}'..='\u{103E}').contains(&c)
}

fn tone(c: char) -> bool {
    c == '\u{1037}' || c == '\u{1038}'
}

fn mark(c: char) -> bool {
    matches!(c, '\u{102B}'..='\u{1032}' | '\u{1036}'..='\u{1039}' | '\u{103A}'..='\u{103E}')
}

fn policed(c: char) -> bool {
    onset(c) || ('\u{102B}'..='\u{103E}').contains(&c)
}

fn word_reset(token: &str) -> bool {
    matches!(
        token,
        " " | "\t" | "\n" | "\r" | "\u{a0}" | "\u{200b}" | "\u{104B}" | "\u{104A}"
    )
}

fn pile_up(a: char, b: char) -> bool {
    let group = |c: char| match c {
        '\u{102F}' | '\u{1030}' => 1,
        '\u{102D}' | '\u{102E}' => 2,
        '\u{102B}' | '\u{102C}' => 3,
        '\u{1031}' | '\u{1032}' => 4,
        _ => 0,
    };
    group(a) != 0 && group(a) == group(b)
}

fn marks_ok(s: &[char]) -> bool {
    for pair in s.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if (a == b && mark(a)) || pile_up(a, b) || (a == ASAT && onset(b)) {
            return false;
        }
    }
    if s.iter().filter(|&&c| c == ASAT).count() > 2 {
        return false;
    }
    let medials: Vec<char> = s.iter().copied().filter(|&c| medial(c)).collect();
    medials.windows(2).all(|pair| pair[0] < pair[1])
}

/// `(?:[base][medials]*|[ာါ])` ending right before `end`.
fn asat_body_ends_at(s: &[char], end: usize) -> bool {
    if end == 0 {
        return false;
    }
    if matches!(s[end - 1], '\u{102B}' | '\u{102C}') {
        return true;
    }
    let mut at = end;
    while at > 0 && medial(s[at - 1]) {
        at -= 1;
    }
    at > 0 && asat_base(s[at - 1])
}

/// Python searches each asat's prefix for the asat pattern; any match must end
/// at an asat, so only the first asat decides.
fn asat_ok(s: &[char]) -> bool {
    let Some(first) = s.iter().position(|&c| c == ASAT) else {
        return true;
    };
    asat_body_ends_at(s, first)
        || (first > 0 && tone(s[first - 1]) && asat_body_ends_at(s, first - 1))
}

fn no_nucleus(s: &[char]) -> bool {
    if s.is_empty() || !onset(s[0]) {
        return false;
    }
    let mut at = 1;
    while at < s.len() && medial(s[at]) {
        at += 1;
    }
    if at >= s.len() || s[at] != ASAT {
        return false;
    }
    at += 1;
    if at < s.len() && tone(s[at]) {
        at += 1;
    }
    at == s.len()
}

fn feasible(s: &[char]) -> bool {
    !s.is_empty() && s.len() <= MAX_SYLLABLE && marks_ok(s) && asat_ok(s) && onset(s[0])
}

fn done(s: &[char], word_initial: bool) -> bool {
    !s.is_empty()
        && s.len() <= MAX_SYLLABLE
        && onset(s[0])
        && s.last() != Some(&VIRAMA)
        && marks_ok(s)
        && asat_ok(s)
        && !(word_initial && no_nucleus(s))
}

type Partial = (Vec<char>, bool);

/// Interned gate states, so the beam carries one `u32` per prefix.
pub(super) struct SyllableGate {
    states: Vec<Vec<Partial>>,
    ids: HashMap<Vec<Partial>, u32>,
    steps: HashMap<(u32, u32), Option<u32>>,
}

impl SyllableGate {
    pub(super) fn new() -> Self {
        let mut gate = Self {
            states: Vec::new(),
            ids: HashMap::new(),
            steps: HashMap::new(),
        };
        gate.intern(vec![(Vec::new(), true)]);
        gate
    }

    pub(super) const START: u32 = 0;

    fn intern(&mut self, mut state: Vec<Partial>) -> u32 {
        state.sort();
        state.dedup();
        if let Some(&id) = self.ids.get(&state) {
            return id;
        }
        let id = self.states.len() as u32;
        self.states.push(state.clone());
        self.ids.insert(state, id);
        id
    }

    fn closable(state: &[Partial]) -> bool {
        state
            .iter()
            .any(|(buffer, initial)| buffer.is_empty() || done(buffer, *initial))
    }

    pub(super) fn can_finish(&self, state: u32) -> bool {
        Self::closable(&self.states[state as usize])
    }

    /// The state after `token` (`token_id` keys the cache), or `None` when no
    /// legal syllable can follow.
    pub(super) fn step(&mut self, state: u32, token_id: u32, token: &str) -> Option<u32> {
        if let Some(&next) = self.steps.get(&(state, token_id)) {
            return next;
        }
        let next = self.compute(state, token);
        self.steps.insert((state, token_id), next);
        next
    }

    fn compute(&mut self, state: u32, token: &str) -> Option<u32> {
        let current = &self.states[state as usize];
        let added: Vec<char> = token.chars().collect();
        if !added.first().copied().is_some_and(policed) {
            if !Self::closable(current) {
                return None;
            }
            return Some(self.intern(vec![(Vec::new(), word_reset(token))]));
        }
        let mut next = Vec::new();
        for (buffer, initial) in current {
            let mut grown = buffer.clone();
            grown.extend_from_slice(&added);
            if feasible(&grown) {
                next.push((grown, *initial));
            }
            let fresh_initial = if buffer.is_empty() { *initial } else { false };
            if (buffer.is_empty() || done(buffer, *initial)) && feasible(&added) {
                next.push((added.clone(), fresh_initial));
            }
        }
        (!next.is_empty()).then(|| self.intern(next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(text: &str) -> bool {
        let mut gate = SyllableGate::new();
        let mut state = SyllableGate::START;
        for (index, c) in text.chars().enumerate() {
            match gate.step(state, index as u32, &c.to_string()) {
                Some(next) => state = next,
                None => return false,
            }
        }
        gate.can_finish(state)
    }

    #[test]
    fn accepts_real_burmese_and_latin_text() {
        assert!(valid("မြန်မာ"));
        assert!(valid("ပြောရေးဆိုခွင့်ရှိသူ ဂျောဒန်"));
        assert!(valid("သိပ္ပံပညာရှင်များက ထင်မြင်ကြသည်။"));
        assert!(valid("Hello, MacBook ၎င်း"));
    }

    #[test]
    fn rejects_broken_syllable_structure() {
        assert!(!valid("ာက"));
        assert!(!valid("ကုု"));
        assert!(!valid("ကွျ"));
        assert!(!valid("က်"));
        assert!(!valid("ကန််"));
        assert!(!valid("က္"));
    }
}
