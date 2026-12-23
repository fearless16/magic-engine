use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io;

use unicode_categories::UnicodeCategories;

use crate::loader::gguf::{GgufFileIndex, GgufValue};

const TOKEN_TYPE_NORMAL: i64 = 1;
#[cfg(test)]
const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_BYTE: i64 = 6;

#[derive(Debug, Clone)]
pub struct Gpt2BpeTokenizer {
    tokens: Vec<String>,
    token_ids: HashMap<String, usize>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    special_tokens: Vec<(String, usize)>,
    special_ids: HashSet<usize>,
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
            _ => {}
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

            let pair = (left.to_string(), right.to_string());
            if merge_ranks.insert(pair, rank).is_some() {
                return Err(invalid_data(format!(
                    "duplicate GPT-2 BPE merge: {merge:?}"
                )));
            }
        }

        let byte_encoder = gpt2_byte_encoder();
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

        Ok(Self {
            tokens,
            token_ids,
            merge_ranks,
            byte_encoder,
            byte_decoder,
            special_tokens,
            special_ids,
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

    /// Cuts text at its control tokens, which come with their ID.
    pub fn pieces<'a>(&self, text: &'a str) -> Vec<(&'a str, Option<usize>)> {
        let mut pieces = Vec::new();
        let mut special_start = [false; 256];
        for (token, _) in &self.special_tokens {
            if let Some(&byte) = token.as_bytes().first() {
                special_start[usize::from(byte)] = true;
            }
        }
        let mut ordinary_start = 0;
        let mut cursor = 0;
        while cursor < text.len() {
            let special = self
                .special_tokens
                .iter()
                .filter(|_| special_start[usize::from(text.as_bytes()[cursor])])
                .find(|(token, _)| !token.is_empty() && text[cursor..].starts_with(token.as_str()));

            if let Some((special, token_id)) = special {
                pieces.push((&text[ordinary_start..cursor], None));
                pieces.push((&text[cursor..cursor + special.len()], Some(*token_id)));
                cursor += special.len();
                ordinary_start = cursor;
            } else {
                cursor += text[cursor..]
                    .chars()
                    .next()
                    .expect("cursor is inside text")
                    .len_utf8();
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

    /// Joins neighbours, best rank first and leftmost first among equals.
    /// A heap keeps this fast for words of any length.
    fn merge(&self, symbols: &mut Vec<String>) {
        let count = symbols.len();
        // neighbours of every symbol; a joined symbol lives on in its left half
        let mut next: Vec<usize> = (1..=count).collect();
        let mut previous: Vec<usize> = (0..count).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, symbols: &[String], left: usize, right: usize| {
            if right < count
                && let Some(&rank) = self
                    .merge_ranks
                    .get(&(symbols[left].clone(), symbols[right].clone()))
            {
                let length = symbols[left].len() + symbols[right].len();
                heap.push(Reverse((rank, left, right, length)));
            }
        };
        for left in 0..count {
            push(&mut heap, symbols, left, left + 1);
        }
        while let Some(Reverse((_, left, right, length))) = heap.pop() {
            // outdated if one of the two has been joined since
            if next[left] != right
                || symbols[left].is_empty()
                || symbols[right].is_empty()
                || symbols[left].len() + symbols[right].len() != length
            {
                continue;
            }
            let tail = std::mem::take(&mut symbols[right]);
            symbols[left].push_str(&tail);
            next[left] = next[right];
            if next[left] < count {
                previous[next[left]] = left;
            }
            push(&mut heap, symbols, left, next[left]);
            if previous[left] < count {
                push(&mut heap, symbols, previous[left], left);
            }
        }
        symbols.retain(|symbol| !symbol.is_empty());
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
            Split::Qwen2 => qwen2_pretokenize(text, char::is_letter),
            Split::Qwen35 => qwen2_pretokenize(text, |c| c.is_letter() || c.is_mark()),
            Split::Gpt4o => gpt4o_pretokenize(text),
        };
        for piece in pieces {
            let mut symbols = piece
                .as_bytes()
                .iter()
                .map(|byte| self.byte_encoder[usize::from(*byte)].to_string())
                .collect::<Vec<_>>();
            if self.split == Split::Gpt4o
                && let Some(token_id) = self.token_ids.get(&symbols.concat())
            {
                output.push(*token_id);
                continue;
            }

            self.merge(&mut symbols);

            for symbol in symbols {
                let token_id = self.token_ids.get(&symbol).ok_or_else(|| {
                    invalid_data(format!("GPT-2 BPE vocabulary is missing token {symbol:?}"))
                })?;
                output.push(*token_id);
            }
        }

        Ok(())
    }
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
            && !character.is_number()
            && let Some((following, after_following)) = character_at(text, next)
            && in_word(following)
        {
            let end = consume_while(text, after_following, &in_word);
            pieces.push(&text[cursor..end]);
            cursor = end;
            continue;
        }

        if character.is_number() {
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

/// Uppercase side of a GPT-4o word: \p{Lu} \p{Lt} \p{Lm} \p{Lo} \p{M}.
fn word_head(c: char) -> bool {
    c.is_letter_uppercase() || c.is_letter_titlecase() || word_both(c)
}

/// Lowercase side of a GPT-4o word: \p{Ll} \p{Lm} \p{Lo} \p{M}.
fn word_tail(c: char) -> bool {
    c.is_letter_lowercase() || word_both(c)
}

fn word_both(c: char) -> bool {
    c.is_letter_modifier() || c.is_letter_other() || c.is_mark()
}

/// End of the GPT-4o word that starts at `start`: `head* tail+` if possible,
/// otherwise `head+ tail*`, then an optional contraction.
fn gpt4o_word(text: &str, start: usize) -> Option<usize> {
    // one character that is no letter, number or line break may lead the word
    let after_lead = character_at(text, start)
        .filter(|(c, _)| !matches!(c, '\r' | '\n') && !c.is_letter() && !c.is_number())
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
        } else if character.is_number() {
            let mut end = next;
            for _ in 0..2 {
                if let Some((c, after)) = character_at(text, end)
                    && c.is_number()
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
    !character.is_whitespace() && !character.is_letter() && !character.is_number()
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
}
