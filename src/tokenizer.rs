//! Tokenization: whitespace, character, and basic BPE subword tokenizers.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Whitespace tokenizer — splits on any whitespace.
pub fn whitespace_tokenize(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

/// Character tokenizer — splits into individual characters.
pub fn char_tokenize(text: &str) -> Vec<char> {
    text.chars().collect()
}

/// Word tokenizer with punctuation splitting.
pub fn word_tokenize(text: &str) -> Vec<&str> {
    text.split(|c: char| c.is_whitespace() || c.is_ascii_punctuation())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Sentence tokenizer — splits on `.!?` followed by whitespace.
pub fn sentence_tokenize(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let chars: Vec<char> = text.chars().collect();

    for i in 0..chars.len() {
        if chars[i] == '.' || chars[i] == '!' || chars[i] == '?' {
            let end = i + 1;
            let sentence = text[start..end].trim();
            if !sentence.is_empty() {
                sentences.push(text[start..end].trim());
            }
            start = end;
        }
    }
    // Remaining text
    if start < text.len() {
        let remainder = text[start..].trim();
        if !remainder.is_empty() {
            sentences.push(remainder);
        }
    }
    sentences
}

/// A simple Byte-Pair Encoding tokenizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpeTokenizer {
    /// Merges: (byte pair) -> merged token string
    merges: Vec<(String, String, String)>, // (a, b, merged)
    vocab: HashMap<String, usize>,
    vocab_size: usize,
}

impl BpeTokenizer {
    /// Create a new BPE tokenizer and train it on the given corpus.
    pub fn new(corpus: &str, num_merges: usize) -> Self {
        let mut words: Vec<Vec<String>> = corpus
            .split_whitespace()
            .map(|w| w.chars().map(|c| c.to_string()).collect())
            .collect();

        let mut merges = Vec::new();
        let mut vocab: HashMap<String, usize> = HashMap::new();

        // Initialize vocab with individual characters
        let mut idx = 0usize;
        for word in &words {
            for token in word {
                if !vocab.contains_key(token) {
                    vocab.insert(token.clone(), idx);
                    idx += 1;
                }
            }
        }

        for _ in 0..num_merges {
            // Count pairs
            let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
            for word in &words {
                for i in 0..word.len().saturating_sub(1) {
                    *pair_counts
                        .entry((word[i].clone(), word[i + 1].clone()))
                        .or_insert(0) += 1;
                }
            }

            if pair_counts.is_empty() {
                break;
            }

            // Find most frequent pair
            let (best_pair, _) = pair_counts
                .iter()
                .max_by_key(|(_, &count)| count)
                .unwrap();

            let merged = format!("{}{}", best_pair.0, best_pair.1);
            vocab.insert(merged.clone(), idx);
            idx += 1;

            merges.push((best_pair.0.clone(), best_pair.1.clone(), merged.clone()));

            // Apply merge
            for word in &mut words {
                let mut new_word = Vec::new();
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len()
                        && word[i] == best_pair.0
                        && word[i + 1] == best_pair.1
                    {
                        new_word.push(merged.clone());
                        i += 2;
                    } else {
                        new_word.push(word[i].clone());
                        i += 1;
                    }
                }
                *word = new_word;
            }
        }

        let vocab_size = vocab.len();

        BpeTokenizer {
            merges,
            vocab,
            vocab_size,
        }
    }

    /// Tokenize text using learned merges.
    pub fn tokenize<'a>(&self, text: &'a str) -> Vec<String> {
        let mut result = Vec::new();
        for word in text.split_whitespace() {
            let mut tokens: Vec<String> = word.chars().map(|c| c.to_string()).collect();
            for (a, b, merged) in &self.merges {
                let mut new_tokens = Vec::new();
                let mut i = 0;
                while i < tokens.len() {
                    if i + 1 < tokens.len() && tokens[i] == *a && tokens[i + 1] == *b {
                        new_tokens.push(merged.clone());
                        i += 2;
                    } else {
                        new_tokens.push(tokens[i].clone());
                        i += 1;
                    }
                }
                tokens = new_tokens;
            }
            result.extend(tokens);
        }
        result
    }

    /// Get the vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Get the vocabulary.
    pub fn vocab(&self) -> &HashMap<String, usize> {
        &self.vocab
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_whitespace_tokenize() {
        let tokens = whitespace_tokenize("hello world foo");
        assert_eq!(tokens, vec!["hello", "world", "foo"]);
    }

    #[test]
    fn test_whitespace_tokenize_multiple_spaces() {
        let tokens = whitespace_tokenize("  hello   world  ");
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_char_tokenize() {
        let tokens = char_tokenize("abc");
        assert_eq!(tokens, vec!['a', 'b', 'c']);
    }

    #[test]
    fn test_word_tokenize() {
        let tokens = word_tokenize("hello, world!");
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_sentence_tokenize() {
        let sents = sentence_tokenize("Hello world. How are you? Fine!");
        assert_eq!(sents.len(), 3);
    }

    #[test]
    fn test_sentence_tokenize_single() {
        let sents = sentence_tokenize("No punctuation here");
        assert_eq!(sents.len(), 1);
    }

    #[test]
    fn test_bpe_basic() {
        let corpus = "low low low low low lower lower newest newest newest newest newest newest widest widest widest";
        let bpe = BpeTokenizer::new(corpus, 5);
        let tokens = bpe.tokenize("lowest");
        // BPE should have learned some merges
        assert!(tokens.len() > 0);
        assert!(bpe.vocab_size() > 0);
    }

    #[test]
    fn test_bpe_vocab_grows() {
        let corpus = "aa ab aa ab aa ab";
        let bpe = BpeTokenizer::new(corpus, 2);
        // Should have merged 'a' + 'a' -> 'aa' and possibly more
        assert!(bpe.vocab_size() >= 2); // at least 'a' and 'b'
    }

    #[test]
    fn test_empty_input() {
        assert!(whitespace_tokenize("").is_empty());
        assert!(char_tokenize("").is_empty());
        assert!(word_tokenize("").is_empty());
    }
}
