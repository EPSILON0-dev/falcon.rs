use regex::Regex;
use std::collections::HashMap;

pub struct Tokenizer<'a> {
    ids: HashMap<&'a str, usize>,
    ranks: HashMap<&'a str, usize>,
    alphabet: Vec<char>,
    pattern: Regex,
}
impl<'a> Tokenizer<'a> {
    pub fn new(tokens: &'a [String], merges: &'a [String]) -> Self {
        let mut extra = 256;
        let alphabet = (0..256)
            .map(|b| match b {
                33..=126 | 161..=172 | 174..=255 => char::from_u32(b).unwrap(),
                _ => {
                    extra += 1;
                    char::from_u32(extra - 1).unwrap()
                }
            })
            .collect();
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
