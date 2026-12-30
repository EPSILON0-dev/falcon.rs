use regex::Regex;
use std::collections::{HashMap, HashSet};

// The model has one embedding and one logit per token.
const VOCABULARY: usize = 32768;
// Token ids that messages() and the stop checks rely on.
const SPECIAL: [(usize, &str); 4] = [
    (11, "<|end_of_text|>"),
    (16, "<|eot_id|>"),
    (227, "<|im_start|>"),
    (228, "<|im_end|>"),
];

// The character that stands for each byte in tokens and merges (as in GPT-2).
fn alphabet() -> Vec<char> {
    let mut extra = 256;
    (0..256)
        .map(|b| match b {
            33..=126 | 161..=172 | 174..=255 => char::from_u32(b).unwrap(),
            _ => {
                extra += 1;
                char::from_u32(extra - 1).unwrap()
            }
        })
        .collect()
}

// What encode() and decode() assume without checking.
pub fn check(tokens: &[String], merges: &[String]) -> Result<(), String> {
    if tokens.len() != VOCABULARY {
        return Err(format!(
            "tokenizer.ggml.tokens: expected {VOCABULARY} tokens, found {}",
            tokens.len()
        ));
    }
    if merges.is_empty() {
        return Err("tokenizer.ggml.merges: expected merge rules, found none".into());
    }
    let alphabet = alphabet();
    let known: HashSet<char> = alphabet.iter().copied().collect();
    let mut ids = HashMap::new();
    for (i, token) in tokens.iter().enumerate() {
        if let Some(c) = token.chars().find(|c| !known.contains(c)) {
            return Err(format!(
                "Token {i} {token:?}: expected characters of the byte alphabet, found {c:?}"
            ));
        }
        if let Some(first) = ids.insert(token.as_str(), i) {
            return Err(format!(
                "Token {i} {token:?}: expected a new token, found the same as token {first}"
            ));
        }
    }
    // encode() takes a str, and UTF-8 never contains C0, C1 or F5 to FF: the
    // model's vocabulary has no tokens for them.
    for (byte, c) in alphabet.iter().enumerate() {
        if !matches!(byte, 0xc0 | 0xc1 | 0xf5..) && !ids.contains_key(c.to_string().as_str()) {
            return Err(format!(
                "tokenizer.ggml.tokens: expected a token {c:?} for byte {byte:#04x}, found none"
            ));
        }
    }
    for (i, merge) in merges.iter().enumerate() {
        let valid = merge.split_once(' ').is_some_and(|(a, b)| {
            [a, b, &[a, b].concat()]
                .iter()
                .all(|&part| !part.is_empty() && ids.contains_key(part))
        });
        if !valid {
            return Err(format!(
                "Merge {i} {merge:?}: expected two tokens separated by one space whose joined form is a token"
            ));
        }
    }
    for (id, expected) in SPECIAL {
        if tokens[id] != expected {
            return Err(format!(
                "Token {id}: expected {expected}, found {:?}",
                tokens[id]
            ));
        }
    }
    Ok(())
}

pub struct Tokenizer<'a> {
    ids: HashMap<&'a str, usize>,
    ranks: HashMap<&'a str, usize>,
    alphabet: Vec<char>,
    pattern: Regex,
}
impl<'a> Tokenizer<'a> {
    pub fn new(tokens: &'a [String], merges: &'a [String]) -> Self {
        let alphabet = alphabet();
        Self{ids:tokens.iter().enumerate().map(|(i,s)|(s.as_str(),i)).collect(),
            ranks:merges.iter().enumerate().map(|(i,s)|(s.as_str(),i)).collect(), alphabet,
            pattern:Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+").unwrap()}
    }
    pub fn encode(&self, text: &str, ids: &mut Vec<usize>) {
        for piece in self.pattern.find_iter(text) {
            let mut parts: Vec<String> = piece
                .as_str()
                .bytes()
                .map(|b| self.alphabet[b as usize].to_string())
                .collect();
            while let Some((_, i)) = parts
                .windows(2)
                .enumerate()
                .filter_map(|(i, p)| self.ranks.get(p.join(" ").as_str()).map(|&r| (r, i)))
                .min()
            {
                let next = parts.remove(i + 1);
                parts[i].push_str(&next);
            }
            ids.extend(parts.iter().map(|p| self.ids[p.as_str()]));
        }
    }
    pub fn chat(&self, prompt: &str) -> Vec<usize> {
        self.messages(&[("user", prompt)])
    }
    pub fn messages(&self, messages: &[(&str, &str)]) -> Vec<usize> {
        let mut ids = vec![];
        for (role, text) in messages {
            ids.push(227);
            self.encode(&format!("{role}\n{text}"), &mut ids);
            ids.push(228);
            self.encode("\n", &mut ids);
        }
        ids.push(227);
        self.encode("assistant\n", &mut ids);
        ids
    }
    pub fn decode(&self, token: &str) -> Vec<u8> {
        token
            .chars()
            .map(|c| self.alphabet.iter().position(|&a| a == c).unwrap() as u8)
            .collect()
    }
}

#[test]
fn vocabulary_validation() {
    let mut tokens: Vec<String> = (0..VOCABULARY).map(|i| format!("t{i}")).collect();
    for (id, token) in SPECIAL {
        tokens[id] = token.into();
    }
    for (i, c) in alphabet().into_iter().enumerate() {
        // Bytes that UTF-8 never contains need no token.
        if !matches!(i, 0xc0 | 0xc1 | 0xf5..) {
            tokens[1000 + i] = c.into();
        }
    }
    tokens[2000] = "ab".into();
    let merges = vec!["a b".to_string()];
    assert_eq!(check(&tokens, &merges), Ok(()));

    assert_eq!(
        check(&tokens[1..], &merges).unwrap_err(),
        "tokenizer.ggml.tokens: expected 32768 tokens, found 32767"
    );
    let mut more = tokens.clone();
    more.push("extra".into());
    assert_eq!(
        check(&more, &merges).unwrap_err(),
        "tokenizer.ggml.tokens: expected 32768 tokens, found 32769"
    );
    assert!(check(&tokens, &[]).is_err());
    // Replaces one token and returns the error.
    let broken = |id: usize, token: &str| {
        let mut tokens = tokens.clone();
        tokens[id] = token.into();
        check(&tokens, &merges).unwrap_err()
    };
    assert_eq!(
        broken(1000 + usize::from(b'z'), "other"),
        "tokenizer.ggml.tokens: expected a token 'z' for byte 0x7a, found none"
    );
    assert!(broken(5, "t6").starts_with("Token 6"));
    assert!(broken(5, "a b").starts_with("Token 5"));
    assert!(broken(2000, "other").starts_with("Merge 0"));
    assert!(broken(227, "other").starts_with("Token 227: expected <|im_start|>"));
    for merge in ["ab", "a b c", "a  b", " ab", "a c"] {
        let message = check(&tokens, &[merge.into()]).unwrap_err();
        assert!(message.starts_with("Merge 0"), "{message}");
    }
}
