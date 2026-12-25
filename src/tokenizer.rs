use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io;

use rayon::prelude::*;
use unicode_categories::UnicodeCategories;

use crate::loader::gguf::{GgufFileIndex, GgufValue};

const TOKEN_TYPE_NORMAL: i64 = 1;
#[cfg(test)]
const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_BYTE: i64 = 6;

/// Words a thread takes at a time; a text with no more stays on the calling thread.
const WORDS_PER_CHUNK: usize = 4096;
/// A symbol that was joined into its left neighbour.
const GONE: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub struct Gpt2BpeTokenizer {
    tokens: Vec<String>,
    token_ids: HashMap<String, usize>,
    /// Two symbols that join, to the rank and the joined symbol.
    /// A symbol is a number: a token ID, or from `tokens.len()` on one of `extra`.
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    /// Strings that occur in merges or for a byte but are no tokens.
    extra: Vec<String>,
    byte_symbols: [u32; 256],
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    special_tokens: Vec<(String, usize)>,
    special_ids: HashSet<usize>,
    /// The bytes a control token can start with.
    special_start: [bool; 256],
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
    add_bos_token: bool,
    split: Split,
}

/// How text is cut into pieces before merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Split {
    Qwen2,
    /// The same, but accent marks belong to words.
    Qwen35,
    /// GPT-4o rules; a piece that is a vocabulary entry is used as it is.
    Gpt4o,
}

impl Gpt2BpeTokenizer {
    pub fn from_gguf(index: &GgufFileIndex) -> io::Result<Self> {
        let model = required_string(index, "tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(invalid_data(format!(
                "unsupported GGUF tokenizer model: {model}; expected gpt2"
            )));
        }

        let tokens = required_string_array(index, "tokenizer.ggml.tokens")?;
        let merges = required_string_array(index, "tokenizer.ggml.merges")?;
        let token_types = required_integer_array(index, "tokenizer.ggml.token_type")?;

        if token_types.len() != tokens.len() {
            return Err(invalid_data(format!(
                "GGUF tokenizer token/type count mismatch: {} tokens, {} types",
                tokens.len(),
                token_types.len()
            )));
        }

        let bos_token_id = optional_token_id(index, "tokenizer.ggml.bos_token_id")?;
        let eos_token_id = optional_token_id(index, "tokenizer.ggml.eos_token_id")?;
        let add_bos_token = optional_bool(index, "tokenizer.ggml.add_bos_token")?.unwrap_or(false);

        let mut tokenizer = Self::new(
            tokens,
            merges,
            token_types,
            bos_token_id,
            eos_token_id,
            add_bos_token,
        )?;
        let pre = index
            .metadata("tokenizer.ggml.pre")
            .and_then(GgufValue::as_str);
        match pre {
            Some("inkling2") => tokenizer.split = Split::Gpt4o,
            Some("qwen35" | "qwen4") => tokenizer.split = Split::Qwen35,
            None | Some("qwen2" | "deepseek-r1-qwen") => {}
            Some(other) => eprintln!("warning: this file cuts text into words the way of \"{other}\", which is unknown here; the way of Qwen2 is used, so the model may see other tokens than it learned"),
        }
        Ok(tokenizer)
    }

    /// For tests: a token per byte, then these control tokens.
    #[cfg(test)]
    pub fn of_bytes(control: &[&str]) -> Self {
        let mut tokens: Vec<String> = gpt2_byte_encoder().iter().map(char::to_string).collect();
        let mut types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
        tokens.extend(control.iter().map(|s| s.to_string()));
        types.resize(tokens.len(), TOKEN_TYPE_CONTROL);
        Self::new(tokens, Vec::new(), types, None, None, false).expect("a byte tokenizer")
    }

    fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Vec<i64>,
        bos_token_id: Option<usize>,
        eos_token_id: Option<usize>,
        add_bos_token: bool,
    ) -> io::Result<Self> {
        if tokens.is_empty() {
            return Err(invalid_data("GGUF tokenizer vocabulary is empty"));
        }

        for (key, token_id) in [
            ("tokenizer.ggml.bos_token_id", bos_token_id),
            ("tokenizer.ggml.eos_token_id", eos_token_id),
        ] {
            if let Some(token_id) = token_id
                && token_id >= tokens.len()
            {
                return Err(invalid_data(format!(
                    "GGUF {key} {token_id} is outside vocabulary of {} tokens",
                    tokens.len()
                )));
            }
        }

        let mut token_ids = HashMap::with_capacity(tokens.len());
        for (token_id, token) in tokens.iter().enumerate() {
            if token_ids.insert(token.clone(), token_id).is_some() {
                return Err(invalid_data(format!(
                    "duplicate GGUF tokenizer token: {token:?}"
                )));
            }
        }

        // every merge adds three symbols at most, and `GONE` is none of them
        if tokens.len() as u64 + 3 * merges.len() as u64 + 256 >= u64::from(GONE) {
            return Err(invalid_data("GGUF tokenizer vocabulary is too large"));
        }
        let byte_encoder = gpt2_byte_encoder();
        let mut extra = Vec::new();
        let mut extra_ids = HashMap::new();
        let mut symbol = |text: &str| match token_ids.get(text) {
            Some(&id) => id as u32,
            None => *extra_ids.entry(text.to_string()).or_insert_with(|| {
                extra.push(text.to_string());
                (tokens.len() + extra.len() - 1) as u32
            }),
        };
        let byte_symbols = std::array::from_fn(|byte| symbol(byte_encoder[byte].encode_utf8(&mut [0; 4])));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.into_iter().enumerate() {
            let (left, right) = merge.split_once(' ').ok_or_else(|| {
                invalid_data(format!(
                    "invalid GPT-2 BPE merge without separator: {merge:?}"
                ))
            })?;
            let right = right.strip_suffix('\r').unwrap_or(right);
            if left.is_empty() || right.is_empty() || right.contains(' ') {
                return Err(invalid_data(format!("invalid GPT-2 BPE merge: {merge:?}")));
            }

            let pair = (symbol(left), symbol(right));
            let joined = symbol(&[left, right].concat());
            if merge_ranks.insert(pair, (rank, joined)).is_some() {
                return Err(invalid_data(format!(
                    "duplicate GPT-2 BPE merge: {merge:?}"
                )));
            }
        }

        let byte_decoder = byte_encoder
            .iter()
            .enumerate()
            .map(|(byte, character)| (*character, byte as u8))
            .collect();

        let mut special_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        for (token_id, (token, token_type)) in tokens.iter().zip(token_types).enumerate() {
            if token_type != TOKEN_TYPE_NORMAL && token_type != TOKEN_TYPE_BYTE {
                special_tokens.push((token.clone(), token_id));
                special_ids.insert(token_id);
            }
        }

        for token_id in [bos_token_id, eos_token_id].into_iter().flatten() {
            special_ids.insert(token_id);
            if !special_tokens.iter().any(|(_, id)| *id == token_id) {
                special_tokens.push((tokens[token_id].clone(), token_id));
            }
        }

        special_tokens.sort_by(|(left, _), (right, _)| {
            right.len().cmp(&left.len()).then_with(|| left.cmp(right))
        });
        let mut special_start = [false; 256];
        for (token, _) in &special_tokens {
            if let Some(&byte) = token.as_bytes().first() {
                special_start[usize::from(byte)] = true;
            }
        }

        Ok(Self {
            tokens,
            token_ids,
            merge_ranks,
            extra,
            byte_symbols,
            byte_encoder,
            byte_decoder,
            special_tokens,
            special_ids,
            special_start,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            split: Split::Qwen2,
        })
    }

    pub fn encode(&self, text: &str) -> io::Result<Vec<usize>> {
        let mut token_ids = Vec::new();
        if self.add_bos_token {
            let bos_token_id = self.bos_token_id.ok_or_else(|| {
                invalid_data("tokenizer.ggml.add_bos_token is true but BOS token ID is absent")
            })?;
            token_ids.push(bos_token_id);
        }
        token_ids.extend(self.encode_part(text)?);
        Ok(token_ids)
    }

    /// Like `encode`, but never adds a BOS token: for text inside a prompt.
    pub fn encode_part(&self, text: &str) -> io::Result<Vec<usize>> {
        let mut token_ids = Vec::new();
        for (piece, special) in self.pieces(text) {
            match special {
                Some(token_id) => token_ids.push(token_id),
                None => self.encode_ordinary(piece, &mut token_ids)?,
            }
        }
        Ok(token_ids)
    }

    /// Text in which nothing is a control token, whatever it looks like.
    pub fn encode_plain(&self, text: &str) -> io::Result<Vec<usize>> {
        let mut token_ids = Vec::new();
        self.encode_ordinary(text, &mut token_ids)?;
        Ok(token_ids)
    }

    /// `encode_plain` of each, on all threads: a long chat is many short texts.
    pub fn encode_each(&self, texts: &[&str]) -> io::Result<Vec<Vec<usize>>> {
        texts.par_iter().map(|text| self.encode_plain(text)).collect()
    }

    /// Cuts text at its control tokens, which come with their ID.
    pub fn pieces<'a>(&self, text: &'a str) -> Vec<(&'a str, Option<usize>)> {
        let mut pieces = Vec::new();
        let bytes = text.as_bytes();
        let mut ordinary_start = 0;
        let mut cursor = 0;
        // Byte by byte is safe: a token is UTF-8, so its first byte never continues
        // a character, and a match can only start and end between characters.
        while let Some(skip) = bytes[cursor..].iter().position(|&b| self.special_start[usize::from(b)]) {
            cursor += skip;
            let special = self
                .special_tokens
                .iter()
                .find(|(token, _)| !token.is_empty() && bytes[cursor..].starts_with(token.as_bytes()));

            if let Some((special, token_id)) = special {
                pieces.push((&text[ordinary_start..cursor], None));
                pieces.push((&text[cursor..cursor + special.len()], Some(*token_id)));
                cursor += special.len();
                ordinary_start = cursor;
            } else {
                cursor += 1;
            }
        }
        pieces.push((&text[ordinary_start..], None));
        pieces
    }

    pub fn decode(&self, token_ids: &[usize]) -> io::Result<String> {
        let mut output = String::new();
        let mut bytes = Vec::new();

        for &token_id in token_ids {
            let token = self.tokens.get(token_id).ok_or_else(|| {
                invalid_data(format!("token ID {token_id} is outside the vocabulary"))
            })?;

            if self.special_ids.contains(&token_id) {
                flush_bytes(&mut output, &mut bytes);
                output.push_str(token);
                continue;
            }

            for character in token.chars() {
                let byte = self.byte_decoder.get(&character).ok_or_else(|| {
                    invalid_data(format!(
                        "vocabulary token {token_id} contains non-GPT-2 character {character:?}"
                    ))
                })?;
                bytes.push(*byte);
            }
        }
        flush_bytes(&mut output, &mut bytes);

        Ok(output)
    }

    pub fn bos_token_id(&self) -> Option<usize> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<usize> {
        self.eos_token_id
    }

    pub fn token_id(&self, token: &str) -> Option<usize> {
        self.token_ids.get(token).copied()
    }

    pub fn stop_token_ids(&self) -> Vec<usize> {
        let mut stop_ids = Vec::new();
        if let Some(eos_token_id) = self.eos_token_id {
            stop_ids.push(eos_token_id);
        }
        for name in ["<|im_end|>", "<|eot|>", "<|endoftext|>"] {
            if let Some(id) = self.token_id(name)
                && !stop_ids.contains(&id)
            {
                stop_ids.push(id);
            }
        }
        stop_ids
    }

    /// Joins neighbours in `scratch.symbols`, best rank first and leftmost first
    /// among equals. A heap keeps this fast for words of any length.
    fn merge(&self, scratch: &mut Scratch) {
        let Scratch { symbols, next, previous, heap, .. } = scratch;
        let count = symbols.len();
        // neighbours of every symbol; a joined symbol lives on in its left half
        next.clear();
        next.extend(1..=count);
        previous.clear();
        previous.extend((0..count).map(|i| i.wrapping_sub(1)));
        heap.clear();
        let push = |heap: &mut Heap, symbols: &[u32], left: usize, right: usize| {
            if right < count
                && let pair = (symbols[left], symbols[right])
                && let Some(&(rank, joined)) = self.merge_ranks.get(&pair)
            {
                heap.push(Reverse((rank, left, right, pair, joined)));
            }
        };
        for left in 0..count {
            push(heap, symbols, left, left + 1);
        }
        while let Some(Reverse((_, left, right, pair, joined))) = heap.pop() {
            // outdated if one of the two has been joined since: it is gone or another symbol
            if next[left] != right || (symbols[left], symbols[right]) != pair {
                continue;
            }
            symbols[left] = joined;
            symbols[right] = GONE;
            next[left] = next[right];
            if next[left] < count {
                previous[next[left]] = left;
            }
            push(heap, symbols, left, next[left]);
            if previous[left] < count {
                push(heap, symbols, previous[left], left);
            }
        }
        symbols.retain(|&symbol| symbol != GONE);
    }

    /// The bytes a token stands for.
    pub fn token_bytes(&self, token_id: usize) -> Vec<u8> {
        let Some(token) = self.tokens.get(token_id) else {
            return Vec::new();
        };
        if self.special_ids.contains(&token_id) {
            return token.as_bytes().to_vec();
        }
        token
            .chars()
            .filter_map(|character| self.byte_decoder.get(&character).copied())
            .collect()
    }

    fn encode_ordinary(&self, text: &str, output: &mut Vec<usize>) -> io::Result<()> {
        let pieces = match self.split {
            Split::Qwen2 => qwen2_pretokenize(text, is_letter),
            Split::Qwen35 => qwen2_pretokenize(text, |c| is_letter(c) || is_mark(c)),
            Split::Gpt4o => gpt4o_pretokenize(text),
        };
        if pieces.len() <= WORDS_PER_CHUNK {
            return self.encode_words(&pieces, output);
        }
        let parts: Vec<io::Result<Vec<usize>>> = pieces
            .par_chunks(WORDS_PER_CHUNK)
            .map(|words| {
                let mut part = Vec::new();
                self.encode_words(words, &mut part).map(|()| part)
            })
            .collect();
        for part in parts {
            output.extend(part?);
        }

        Ok(())
    }

    fn encode_words<'a>(&self, words: &[&'a str], output: &mut Vec<usize>) -> io::Result<()> {
        // words repeat: where each one's tokens already are in `output`
        let mut seen: HashMap<&'a str, (usize, usize)> = HashMap::new();
        let mut scratch = Scratch::default();
        for &word in words {
            if let Some(&(start, end)) = seen.get(word) {
                output.extend_from_within(start..end);
                continue;
            }
            let start = output.len();
            self.encode_word(word, &mut scratch, output)?;
            seen.insert(word, (start, output.len()));
        }
        Ok(())
    }

    fn encode_word(&self, word: &str, scratch: &mut Scratch, output: &mut Vec<usize>) -> io::Result<()> {
        if self.split == Split::Gpt4o {
            scratch.name.clear();
            scratch.name.extend(word.bytes().map(|byte| self.byte_encoder[usize::from(byte)]));
            if let Some(&token_id) = self.token_ids.get(&scratch.name) {
                output.push(token_id);
                return Ok(());
            }
        }

        scratch.symbols.clear();
        scratch.symbols.extend(word.bytes().map(|byte| self.byte_symbols[usize::from(byte)]));
        self.merge(scratch);

        for &symbol in &scratch.symbols {
            let token_id = symbol as usize;
            if let Some(missing) = token_id.checked_sub(self.tokens.len()) {
                let symbol = &self.extra[missing];
                return Err(invalid_data(format!("GPT-2 BPE vocabulary is missing token {symbol:?}")));
            }
            output.push(token_id);
        }
        Ok(())
    }
}

type Heap = BinaryHeap<Reverse<(usize, usize, usize, (u32, u32), u32)>>;

/// Room for merging one word, kept from word to word.
#[derive(Default)]
struct Scratch {
    name: String,
    symbols: Vec<u32>,
    next: Vec<usize>,
    previous: Vec<usize>,
    heap: Heap,
}

pub fn render_qwen_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
}

fn qwen2_pretokenize(text: &str, in_word: impl Fn(char) -> bool) -> Vec<&str> {
    let symbol = |c: char| is_symbol(c) && !in_word(c);
    let mut pieces = Vec::new();
    let mut cursor = 0;

    while cursor < text.len() {
        let remainder = &text[cursor..];

        if let Some(length) = contraction_len(remainder) {
            pieces.push(&text[cursor..cursor + length]);
            cursor += length;
            continue;
        }

        let (character, next) = next_character(text, cursor);
        if in_word(character) {
            let end = consume_while(text, next, &in_word);
            pieces.push(&text[cursor..end]);
            cursor = end;
            continue;
        }

        if character != '\r'
            && character != '\n'
            && !character.is_numeric()
            && let Some((following, after_following)) = character_at(text, next)
            && in_word(following)
        {
            let end = consume_while(text, after_following, &in_word);
            pieces.push(&text[cursor..end]);
            cursor = end;
            continue;
        }

        if character.is_numeric() {
            pieces.push(&text[cursor..next]);
            cursor = next;
            continue;
        }

        let symbol_start = if character == ' ' {
            character_at(text, next)
                .filter(|(value, _)| symbol(*value))
                .map(|_| next)
        } else if symbol(character) {
            Some(cursor)
        } else {
            None
        };
        if let Some(symbol_start) = symbol_start {
            let mut end = consume_while(text, symbol_start, symbol);
            end = consume_while(text, end, |value| value == '\r' || value == '\n');
            pieces.push(&text[cursor..end]);
            cursor = end;
            continue;
        }

        if character.is_whitespace() {
            let whitespace_end = consume_while(text, next, char::is_whitespace);
            let last_newline = text[cursor..whitespace_end]
                .char_indices()
                .filter(|(_, value)| *value == '\r' || *value == '\n')
                .map(|(offset, value)| cursor + offset + value.len_utf8())
                .next_back();

            if let Some(end) = last_newline {
                pieces.push(&text[cursor..end]);
                cursor = end;
                continue;
            }

            let leave_last = character_at(text, whitespace_end).is_some();

            let end = if leave_last {
                text[cursor..whitespace_end]
                    .char_indices()
                    .last()
                    .map(|(offset, _)| cursor + offset)
                    .expect("whitespace run is non-empty")
            } else {
                whitespace_end
            };

            if end > cursor {
                pieces.push(&text[cursor..end]);
                cursor = end;
                continue;
            }
        }

        pieces.push(&text[cursor..next]);
        cursor = next;
    }

    pieces
}

/// \p{L}.  Every search in the tables of Unicode takes longer than all the
/// rest of cutting a text, and most characters are ASCII.
fn is_letter(c: char) -> bool {
    if c.is_ascii() { c.is_ascii_alphabetic() } else { UnicodeCategories::is_letter(c) }
}

/// \p{M}
fn is_mark(c: char) -> bool {
    !c.is_ascii() && UnicodeCategories::is_mark(c)
}

/// Uppercase side of a GPT-4o word: \p{Lu} \p{Lt} \p{Lm} \p{Lo} \p{M}.
fn word_head(c: char) -> bool {
    if c.is_ascii() { c.is_ascii_uppercase() } else { c.is_letter_uppercase() || c.is_letter_titlecase() || word_both(c) }
}

/// Lowercase side of a GPT-4o word: \p{Ll} \p{Lm} \p{Lo} \p{M}.
fn word_tail(c: char) -> bool {
    if c.is_ascii() { c.is_ascii_lowercase() } else { c.is_letter_lowercase() || word_both(c) }
}

fn word_both(c: char) -> bool {
    c.is_letter_modifier() || c.is_letter_other() || c.is_mark()
}

/// End of the GPT-4o word that starts at `start`: `head* tail+` if possible,
/// otherwise `head+ tail*`, then an optional contraction.
fn gpt4o_word(text: &str, start: usize) -> Option<usize> {
    // one character that is no letter, number or line break may lead the word
    let after_lead = character_at(text, start)
        .filter(|(c, _)| !matches!(c, '\r' | '\n') && !is_letter(*c) && !c.is_numeric())
        .map(|(_, next)| next);
    let starts = [after_lead, Some(start)];
    let lower_end = |from: usize| -> Option<usize> {
        let head = consume_while(text, from, word_head);
        let tail = consume_while(text, head, word_tail);
        if tail > head {
            return Some(tail);
        }
        // give back characters until one of them can start the tail
        text[from..head]
            .char_indices()
            .rfind(|(_, c)| word_tail(*c))
            .map(|(at, c)| from + at + c.len_utf8())
    };
    let upper_end = |from: usize| -> Option<usize> {
        let head = consume_while(text, from, word_head);
        (head > from).then(|| consume_while(text, head, word_tail))
    };
    let end = starts
        .into_iter()
        .flatten()
        .find_map(lower_end)
        .or_else(|| starts.into_iter().flatten().find_map(upper_end))?;
    Some(end + contraction_len(&text[end..]).unwrap_or(0))
}

fn gpt4o_pretokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut cursor = 0;
    while cursor < text.len() {
        let (character, next) = next_character(text, cursor);
        let end = if let Some(end) = gpt4o_word(text, cursor) {
            end
        } else if character.is_numeric() {
            let mut end = next;
            for _ in 0..2 {
                if let Some((c, after)) = character_at(text, end)
                    && c.is_numeric()
                {
                    end = after;
                }
            }
            end
        } else {
            let symbols = if character == ' ' { next } else { cursor };
            let end = consume_while(text, symbols, is_symbol);
            if end > symbols {
                consume_while(text, end, |c| matches!(c, '\r' | '\n' | '/'))
            } else {
                whitespace_end(text, cursor)
            }
        };
        pieces.push(&text[cursor..end]);
        cursor = end;
    }
    pieces
}

/// `\s*[\r\n]+`, else all white space except the last one before a word.
fn whitespace_end(text: &str, start: usize) -> usize {
    let end = consume_while(text, start, char::is_whitespace);
    let run = &text[start..end];
    if let Some(at) = run.rfind(['\r', '\n']) {
        return start + at + 1;
    }
    let (last, _) = run.char_indices().next_back().expect("white space here");
    if end < text.len() && last > 0 {
        start + last
    } else {
        end
    }
}

fn contraction_len(text: &str) -> Option<usize> {
    if !text.starts_with('\'') {
        return None;
    }
    ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"]
        .into_iter()
        .find_map(|contraction| {
            text.get(..contraction.len())
                .filter(|prefix| prefix.eq_ignore_ascii_case(contraction))
                .map(|_| contraction.len())
        })
}

fn next_character(text: &str, offset: usize) -> (char, usize) {
    let character = text[offset..]
        .chars()
        .next()
        .expect("offset must point inside text");
    (character, offset + character.len_utf8())
}

fn character_at(text: &str, offset: usize) -> Option<(char, usize)> {
    let character = text.get(offset..)?.chars().next()?;
    Some((character, offset + character.len_utf8()))
}

fn consume_while(text: &str, mut offset: usize, predicate: impl Fn(char) -> bool) -> usize {
    while let Some((character, next)) = character_at(text, offset) {
        if !predicate(character) {
            break;
        }
        offset = next;
    }
    offset
}

fn is_symbol(character: char) -> bool {
    !character.is_whitespace() && !is_letter(character) && !character.is_numeric()
}

fn gpt2_byte_encoder() -> [char; 256] {
    let mut encoded = ['\0'; 256];
    let mut directly_encoded = [false; 256];

    for byte in (b'!'..=b'~').chain(0xa1..=0xac).chain(0xae..=0xff) {
        encoded[usize::from(byte)] = char::from(byte);
        directly_encoded[usize::from(byte)] = true;
    }

    let mut extra = 0_u32;
    for byte in 0_u16..=255 {
        let index = usize::from(byte);
        if !directly_encoded[index] {
            encoded[index] =
                char::from_u32(256 + extra).expect("GPT-2 byte mapping is valid Unicode");
            extra += 1;
        }
    }

    encoded
}

fn flush_bytes(output: &mut String, bytes: &mut Vec<u8>) {
    if bytes.is_empty() {
        return;
    }
    output.push_str(&String::from_utf8_lossy(bytes));
    bytes.clear();
}

fn required_string(index: &GgufFileIndex, key: &str) -> io::Result<String> {
    index
        .metadata(key)
        .and_then(GgufValue::as_str)
        .map(str::to_owned)
        .ok_or_else(|| invalid_data(format!("missing or invalid GGUF string metadata: {key}")))
}

fn required_string_array(index: &GgufFileIndex, key: &str) -> io::Result<Vec<String>> {
    let values = index
        .metadata(key)
        .and_then(GgufValue::as_array)
        .ok_or_else(|| invalid_data(format!("missing or invalid GGUF array metadata: {key}")))?;

    values
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid_data(format!("GGUF {key} contains a non-string value")))
        })
        .collect()
}

fn required_integer_array(index: &GgufFileIndex, key: &str) -> io::Result<Vec<i64>> {
    let values = index
        .metadata(key)
        .and_then(GgufValue::as_array)
        .ok_or_else(|| invalid_data(format!("missing or invalid GGUF array metadata: {key}")))?;

    values
        .iter()
        .map(|value| match value {
            GgufValue::Uint8(value) => Ok(i64::from(*value)),
            GgufValue::Int8(value) => Ok(i64::from(*value)),
            GgufValue::Uint16(value) => Ok(i64::from(*value)),
            GgufValue::Int16(value) => Ok(i64::from(*value)),
            GgufValue::Uint32(value) => Ok(i64::from(*value)),
            GgufValue::Int32(value) => Ok(i64::from(*value)),
            GgufValue::Int64(value) => Ok(*value),
            other => Err(invalid_data(format!(
                "GGUF {key} contains a non-integer value: {other:?}"
            ))),
        })
        .collect()
}

fn optional_token_id(index: &GgufFileIndex, key: &str) -> io::Result<Option<usize>> {
    let Some(value) = index.metadata(key) else {
        return Ok(None);
    };
    let value = match value {
        GgufValue::Uint8(value) => u64::from(*value),
        GgufValue::Uint16(value) => u64::from(*value),
        GgufValue::Uint32(value) => u64::from(*value),
        GgufValue::Uint64(value) => *value,
        GgufValue::Int8(value) if *value >= 0 => *value as u64,
        GgufValue::Int16(value) if *value >= 0 => *value as u64,
        GgufValue::Int32(value) if *value >= 0 => *value as u64,
        GgufValue::Int64(value) if *value >= 0 => *value as u64,
        other => {
            return Err(invalid_data(format!(
                "GGUF {key} is not a token ID: {other:?}"
            )));
        }
    };
    usize::try_from(value)
        .map(Some)
        .map_err(|_| invalid_data(format!("GGUF {key} does not fit usize: {value}")))
}

fn optional_bool(index: &GgufFileIndex, key: &str) -> io::Result<Option<bool>> {
    match index.metadata(key) {
        None => Ok(None),
        Some(GgufValue::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(invalid_data(format!("GGUF {key} is not a bool: {other:?}"))),
    }
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::gguf::scan_gguf;
    use std::hint::black_box;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    fn byte_vocabulary() -> (Vec<String>, Vec<i64>) {
        let tokens = gpt2_byte_encoder()
            .iter()
            .map(char::to_string)
            .collect::<Vec<_>>();
        let types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
        (tokens, types)
    }

    fn byte_tokenizer() -> Gpt2BpeTokenizer {
        let (tokens, types) = byte_vocabulary();
        Gpt2BpeTokenizer::new(tokens, Vec::new(), types, None, None, false)
            .expect("failed to build byte tokenizer")
    }

    #[test]
    fn qwen_hello_uses_golden_token_id() {
        let (mut tokens, mut types) = byte_vocabulary();
        while tokens.len() < 14_990 {
            tokens.push(format!("unused-token-{}", tokens.len()));
            types.push(TOKEN_TYPE_NORMAL);
        }
        tokens.push("hello".to_string());
        types.push(TOKEN_TYPE_NORMAL);
        let merges = ["h e", "he l", "hel l", "hell o"]
            .map(str::to_string)
            .to_vec();
        let tokenizer = Gpt2BpeTokenizer::new(tokens, merges, types, None, None, false)
            .expect("failed to build tokenizer");

        assert_eq!(tokenizer.encode("hello").unwrap(), vec![14_990]);
        assert_eq!(tokenizer.decode(&[14_990]).unwrap(), "hello");
    }

    #[test]
    fn gpt4o_pieces_follow_the_published_pattern() {
        let cut = |t: &'static str| gpt4o_pretokenize(t).join("|");
        assert_eq!(cut("Hello world"), "Hello| world");
        assert_eq!(cut("HTMLParser don't I'LL"), "HTMLParser| don't| I'LL");
        assert_eq!(cut("camelCase"), "camel|Case");
        assert_eq!(cut("12345 678"), "123|45| |678");
        assert_eq!(cut("a  b\n\n  c"), "a| | b|\n\n| | c");
        assert_eq!(cut("x = {\n/y"), "x| =| {\n/|y");
        assert_eq!(cut("\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{20b9}5"), "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}| \u{20b9}|5");
        assert_eq!(cut("ok  "), "ok|  ");
    }

    #[test]
    fn ascii_needs_no_tables() {
        for c in (0..128u8).map(char::from) {
            assert_eq!(is_letter(c), UnicodeCategories::is_letter(c), "{c:?}");
            assert_eq!(is_mark(c), UnicodeCategories::is_mark(c), "{c:?}");
            assert_eq!(c.is_numeric(), c.is_number(), "{c:?}");
            assert_eq!(word_head(c), c.is_letter_uppercase() || c.is_letter_titlecase() || word_both(c), "{c:?}");
            assert_eq!(word_tail(c), c.is_letter_lowercase() || word_both(c), "{c:?}");
        }
    }

    /// Digits that Unicode got after the tables of `unicode_categories` were made.
    #[test]
    fn young_digits_are_numbers_too() {
        let text = "a\u{1fbf1}\u{1fbf2}\u{1fbf3}\u{1fbf4}";
        assert_eq!(qwen2_pretokenize(text, char::is_letter).len(), 5);
        assert_eq!(gpt4o_pretokenize(text), ["a", "\u{1fbf1}\u{1fbf2}\u{1fbf3}", "\u{1fbf4}"]);
    }

    #[test]
    fn gpt2_byte_mapping_is_reversible() {
        let encoder = gpt2_byte_encoder();
        let decoder = encoder
            .iter()
            .enumerate()
            .map(|(byte, character)| (*character, byte as u8))
            .collect::<HashMap<_, _>>();

        for (byte, character) in encoder.iter().enumerate() {
            assert_eq!(decoder[character], byte as u8);
        }

        let tokenizer = byte_tokenizer();
        let text = "Hello, 世界! नमस्ते 👋\r\n";
        let encoded = tokenizer.encode(text).unwrap();
        assert_eq!(tokenizer.decode(&encoded).unwrap(), text);
    }

    #[test]
    fn special_tokens_are_recognized_directly() {
        let (mut tokens, mut types) = byte_vocabulary();
        let im_start = tokens.len();
        tokens.push("<|im_start|>".to_string());
        types.push(TOKEN_TYPE_CONTROL);
        let im_end = tokens.len();
        tokens.push("<|im_end|>".to_string());
        types.push(TOKEN_TYPE_CONTROL);
        let tokenizer = Gpt2BpeTokenizer::new(
            tokens,
            Vec::new(),
            types,
            Some(im_start),
            Some(im_end),
            false,
        )
        .unwrap();

        let encoded = tokenizer.encode("a<|im_end|>b").unwrap();
        let byte_ids = gpt2_byte_encoder()
            .iter()
            .enumerate()
            .map(|(token_id, character)| (*character, token_id))
            .collect::<HashMap<_, _>>();
        assert_eq!(encoded, vec![byte_ids[&'a'], im_end, byte_ids[&'b']]);
        assert_eq!(tokenizer.decode(&encoded).unwrap(), "a<|im_end|>b");
        assert_eq!(tokenizer.stop_token_ids(), vec![im_end]);
    }

    #[test]
    fn qwen_chat_rendering_is_stable() {
        assert_eq!(
            render_qwen_chat_prompt("Hello"),
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    /// Text of the .rs and .md files under `dir`, in a fixed order.
    fn sources(dir: &Path, out: &mut Vec<String>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir).expect("a folder").map(|e| e.expect("an entry").path()).collect();
        entries.sort();
        for path in entries {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if !name.starts_with('.') && name != "target" {
                    sources(&path, out);
                }
            } else if name.ends_with(".rs") || name.ends_with(".md") {
                out.extend(std::fs::read_to_string(&path));
            }
        }
    }

    /// The .gguf files in ~/models.
    fn model_files() -> Vec<PathBuf> {
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).expect("a home folder");
        let mut files: Vec<_> = std::fs::read_dir(PathBuf::from(home).join("models"))
            .expect("~/models")
            .map(|e| e.expect("an entry").path())
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .collect();
        files.sort();
        files
    }

    #[test]
    #[ignore = "a stopwatch, not a check"]
    fn tokenizer_speed() {
        let file = model_files().into_iter().find(|p| p.to_string_lossy().contains("Qwen3-0.6B")).expect("Qwen3-0.6B in ~/models");
        let tokenizer = Gpt2BpeTokenizer::from_gguf(&scan_gguf(&file).expect("a GGUF file")).expect("a tokenizer");
        let mut files = Vec::new();
        sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
        let once = files.concat();
        let text = once.repeat((1 << 20) / once.len() + 1);
        let mb = text.len() as f64 / 1e6;
        let (mut encode, mut cut, mut tokens) = (f64::MAX, f64::MAX, 0);
        for _ in 0..3 {
            let start = Instant::now();
            tokens = black_box(tokenizer.encode_plain(&text).expect("tokens")).len();
            encode = encode.min(start.elapsed().as_secs_f64());
            let start = Instant::now();
            black_box(tokenizer.pieces(&text));
            cut = cut.min(start.elapsed().as_secs_f64());
        }
        let start = Instant::now();
        let count = black_box(qwen2_pretokenize(&text, is_letter)).len();
        let pre = start.elapsed().as_secs_f64();
        println!("{mb:.2} MB, {tokens} tokens, {} control tokens", tokenizer.special_tokens.len());
        println!("encode_plain {:.1} MB/s, {:.0} tokens/s", mb / encode, tokens as f64 / encode);
        println!("pieces {:.1} MB/s", mb / cut);
        println!("cutting into {count} words alone {:.1} MB/s", mb / pre);
    }

    /// The tokenizer as it was before it used symbol numbers: slow and simple, the judge.
    struct Reference(HashMap<(String, String), usize>);

    impl Reference {
        fn new(merges: &[String]) -> Self {
            Self(merges.iter().enumerate().map(|(rank, merge)| {
                let (left, right) = merge.split_once(' ').expect("a merge");
                ((left.to_string(), right.trim_end_matches('\r').to_string()), rank)
            }).collect())
        }

        fn merge(&self, symbols: &mut Vec<String>) {
            loop {
                let best = (1..symbols.len())
                    .filter_map(|i| self.0.get(&(symbols[i - 1].clone(), symbols[i].clone())).map(|&rank| (rank, i)))
                    .min();
                let Some((_, at)) = best else { return };
                let tail = symbols.remove(at);
                symbols[at - 1].push_str(&tail);
            }
        }

        fn encode(&self, tokenizer: &Gpt2BpeTokenizer, text: &str) -> Result<Vec<usize>, String> {
            let words = match tokenizer.split {
                Split::Qwen2 => qwen2_pretokenize(text, char::is_letter),
                Split::Qwen35 => qwen2_pretokenize(text, |c| c.is_letter() || c.is_mark()),
                Split::Gpt4o => gpt4o_pretokenize(text),
            };
            let mut output = Vec::new();
            for word in words {
                let mut symbols: Vec<String> = word.bytes().map(|b| tokenizer.byte_encoder[usize::from(b)].to_string()).collect();
                if tokenizer.split == Split::Gpt4o && let Some(&id) = tokenizer.token_ids.get(&symbols.concat()) {
                    output.push(id);
                    continue;
                }
                self.merge(&mut symbols);
                for symbol in symbols {
                    let id = tokenizer.token_ids.get(&symbol).ok_or_else(|| format!("GPT-2 BPE vocabulary is missing token {symbol:?}"))?;
                    output.push(*id);
                }
            }
            Ok(output)
        }

        fn pieces<'a>(tokenizer: &Gpt2BpeTokenizer, text: &'a str) -> Vec<(&'a str, Option<usize>)> {
            let mut pieces = Vec::new();
            let (mut ordinary_start, mut cursor) = (0, 0);
            while cursor < text.len() {
                let special = tokenizer.special_tokens.iter().find(|(token, _)| !token.is_empty() && text[cursor..].starts_with(token.as_str()));
                if let Some((special, token_id)) = special {
                    pieces.push((&text[ordinary_start..cursor], None));
                    pieces.push((&text[cursor..cursor + special.len()], Some(*token_id)));
                    cursor += special.len();
                    ordinary_start = cursor;
                } else {
                    cursor += text[cursor..].chars().next().expect("inside text").len_utf8();
                }
            }
            pieces.push((&text[ordinary_start..], None));
            pieces
        }

        fn judge(&self, tokenizer: &Gpt2BpeTokenizer, text: &str) {
            let start: String = text.chars().take(200).collect();
            assert_eq!(tokenizer.pieces(text), Self::pieces(tokenizer, text), "{start:?}");
            let new = tokenizer.encode_plain(text).map_err(|e| e.to_string());
            let old = self.encode(tokenizer, text);
            // not assert_eq: a failure would print millions of tokens
            let differs = match (&new, &old) {
                (Ok(a), Ok(b)) => a.iter().zip(b).position(|(a, b)| a != b).or((a.len() != b.len()).then(|| a.len().min(b.len()))),
                _ => (new != old).then_some(0),
            };
            assert!(differs.is_none(), "{:?}: token {differs:?} differs in {start:?}", tokenizer.split);
        }
    }

    #[test]
    fn random_text_gives_the_reference_tokens() {
        let (mut tokens, mut types) = byte_vocabulary();
        let space = tokens[..256].iter().find(|t| *t == "\u{120}").expect("the space byte").clone();
        // "qz" is in a merge and is no token; "qzj" is one
        let merges: Vec<String> = [
            "h e", "l l", "he ll", "hell o", "a a", "aa a", "i n", "in g", "t h", "th e", "q z", "qz j", "1 2", "< |", "<| im", "= =", "== =",
        ]
        .iter()
        .map(|m| m.to_string())
        .chain([format!("{space} t"), format!("{space} th"), format!("{space} {space}"), "\u{e0} \u{a4}".to_string()])
        .collect();
        for merge in merges.iter().filter(|m| *m != "q z") {
            let joined = merge.replacen(' ', "", 1);
            if !tokens.contains(&joined) {
                tokens.push(joined);
                types.push(TOKEN_TYPE_NORMAL);
            }
        }
        for control in ["<|im_start|>", "<|im_end|>", "<|im|>", "<|i", "\u{928}\u{92e}<", "\u{1f44b}"] {
            tokens.push(control.to_string());
            types.push(TOKEN_TYPE_CONTROL);
        }
        let reference = Reference::new(&merges);
        let mut tokenizer = Gpt2BpeTokenizer::new(tokens, merges, types, None, None, false).expect("a tokenizer");

        let units = [
            "h", "e", "l", "o", "a", "i", "n", "g", "t", "th", "the", "q", "z", "qzj", "I", "'s", "'LL", "1", "2", "7", " ", "  ", "\n", "\r\n",
            "\t", "=", ".", "/", "<", "|", ">", "<|im_", "<|im_end|>", "<|im_start|>", "end|>", "\u{928}\u{92e}", "\u{94d}", "\u{947}", "\u{4e16}\u{754c}",
            "\u{1f44b}", "\u{301}", "\u{a0}", "\u{3000}",
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = move |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        let texts: Vec<String> = (0..2000).map(|_| (0..random(40)).map(|_| units[random(units.len())]).collect()).collect();
        // long enough to be shared among threads
        let long = texts.concat();
        assert!(qwen2_pretokenize(&long, char::is_letter).len() > 2 * WORDS_PER_CHUNK);
        for split in [Split::Qwen2, Split::Qwen35, Split::Gpt4o] {
            tokenizer.split = split;
            let mut good = 0;
            for text in &texts {
                reference.judge(&tokenizer, text);
                good += usize::from(tokenizer.encode_plain(text).is_ok());
            }
            // most must give tokens; the rest the same error, from the unfinished "qz"
            assert!(good > 1500 && good < 2000, "{good}");
            reference.judge(&tokenizer, &long);
            reference.judge(&tokenizer, &long.replace('q', "k"));
        }
    }

    #[test]
    fn a_byte_without_a_token_is_an_error() {
        let (mut tokens, mut types) = byte_vocabulary();
        tokens.remove(usize::from(b'a'));
        types.pop();
        let tokenizer = Gpt2BpeTokenizer::new(tokens, Vec::new(), types, None, None, false).expect("a tokenizer");
        let error = tokenizer.encode_plain("cab").expect_err("no token for a").to_string();
        assert_eq!(error, "GPT-2 BPE vocabulary is missing token \"a\"");
    }

    #[test]
    #[ignore = "needs the models in ~/models"]
    fn real_vocabularies_give_the_reference_tokens() {
        let mut files = Vec::new();
        sources(Path::new(env!("CARGO_MANIFEST_DIR")), &mut files);
        let all = files.concat();
        let mut judged = 0;
        for file in model_files() {
            let index = scan_gguf(&file).expect("a GGUF file");
            let tokenizer = match Gpt2BpeTokenizer::from_gguf(&index) {
                Ok(tokenizer) => tokenizer,
                Err(error) => {
                    println!("skipped {}: {error}", file.display());
                    continue;
                }
            };
            let reference = Reference::new(&required_string_array(&index, "tokenizer.ggml.merges").expect("merges"));
            for text in files.iter().chain([&all]) {
                reference.judge(&tokenizer, text);
            }
            println!("same: {} ({:?}), {} files, {} bytes", file.display(), tokenizer.split, files.len(), all.len());
            judged += 1;
        }
        assert!(judged > 0);
    }
}
