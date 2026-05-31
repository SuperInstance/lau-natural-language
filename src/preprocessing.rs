//! Text preprocessing: lowercase, stemming (Porter-like), stop word removal.

use serde::{Deserialize, Serialize};

/// Common English stop words.
pub const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "am", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "need",
       "dare", "it", "its", "this", "that", "these", "those", "i", "me",
    "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
    "they", "them", "their", "what", "which", "who", "whom", "not", "no",
    "nor", "as", "if", "then", "than", "too", "very", "just", "about",
    "above", "after", "again", "all", "also", "any", "because", "before",
    "between", "both", "each", "few", "here", "how", "into", "more",
    "most", "other", "out", "over", "own", "same", "so", "some", "such",
    "there", "through", "under", "until", "up", "when", "where", "why",
];

/// Lowercase text.
pub fn lowercase(text: &str) -> String {
    text.to_lowercase()
}

/// Remove punctuation from text.
pub fn remove_punctuation(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_ascii_punctuation())
        .collect()
}

/// Remove stop words from a list of tokens.
pub fn remove_stop_words<'a>(tokens: &'a [&'a str]) -> Vec<&'a str> {
    tokens
        .iter()
        .filter(|t| !STOP_WORDS.contains(&t.to_lowercase().as_str()))
        .copied()
        .collect()
}

/// Check if a word is a stop word.
pub fn is_stop_word(word: &str) -> bool {
    STOP_WORDS.contains(&word.to_lowercase().as_str())
}

/// A simple Porter-like stemmer for English.
/// Handles common suffixes: -ing, -ed, -ly, -tion, -ness, -ment, -able, -ible, -ous, -ive, -er, -est, -s
pub fn stem(word: &str) -> String {
    let w = word.to_lowercase();
    if w.len() <= 3 {
        return w;
    }

    // Order matters: try longer suffixes first
    let suffixes: &[(&str, &str)] = &[
        ("ication", "y"),    // simplification -> simplify (rough)
        ("ation", "e"),      // creation -> create (rough)
        ("tion", "t"),       // action -> act (rough)
        ("sion", "s"),       // extension -> extens (rough)
        ("ment", ""),
        ("ness", ""),
        ("able", ""),
        ("ible", ""),
        ("ing", ""),
        ("ied", "y"),
        ("ies", "y"),
        ("ful", ""),
        ("ous", ""),
        ("ive", ""),
        ("ily", "y"),
        ("lly", "l"),
        ("ly", ""),
        ("ed", ""),
        ("er", ""),
        ("est", ""),
        ("es", ""),
        ("s", ""),
    ];

    for (suffix, replacement) in suffixes {
        if w.ends_with(suffix) {
            let stem_len = w.len() - suffix.len();
            if stem_len + replacement.len() >= 2 {
                let mut result = String::from(&w[..stem_len]);
                result.push_str(replacement);
                return result;
            }
        }
    }

    w
}

/// Preprocessing pipeline configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessConfig {
    pub lowercase: bool,
    pub remove_punctuation: bool,
    pub remove_stop_words: bool,
    pub stem: bool,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            lowercase: true,
            remove_punctuation: true,
            remove_stop_words: true,
            stem: true,
        }
    }
}

/// Apply full preprocessing pipeline to text, returning processed tokens.
pub fn preprocess(text: &str, config: &PreprocessConfig) -> Vec<String> {
    let mut text = text.to_string();
    if config.lowercase {
        text = lowercase(&text);
    }
    if config.remove_punctuation {
        text = remove_punctuation(&text);
    }

    let mut tokens: Vec<String> = text.split_whitespace().map(String::from).collect();

    if config.remove_stop_words {
        let refs: Vec<&str> = tokens.iter().map(|s| s.as_str()).collect();
        tokens = remove_stop_words(&refs).iter().map(|s| s.to_string()).collect();
    }

    if config.stem {
        tokens = tokens.iter().map(|t| stem(t)).collect();
    }

    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lowercase() {
        assert_eq!(lowercase("Hello WORLD"), "hello world");
    }

    #[test]
    fn test_remove_punctuation() {
        assert_eq!(remove_punctuation("hello, world!"), "hello world");
    }

    #[test]
    fn test_remove_stop_words() {
        let tokens = vec!["the", "cat", "is", "on", "the", "mat"];
        let filtered = remove_stop_words(&tokens);
        assert_eq!(filtered, vec!["cat", "mat"]);
    }

    #[test]
    fn test_is_stop_word() {
        assert!(is_stop_word("the"));
        assert!(is_stop_word("The"));
        assert!(!is_stop_word("cat"));
    }

    #[test]
    fn test_stem_running() {
        assert_eq!(stem("running"), "runn");
    }

    #[test]
    fn test_stem_cats() {
        assert_eq!(stem("cats"), "cat");
    }

    #[test]
    fn test_stem_quickly() {
        assert_eq!(stem("quickly"), "quick");
    }

    #[test]
    fn test_stem_short_word() {
        assert_eq!(stem("a"), "a");
        assert_eq!(stem("hi"), "hi");
    }

    #[test]
    fn test_stem_happiness() {
        // "happiness" -> remove "ness" -> "happi"
        assert_eq!(stem("happiness"), "happi");
    }

    #[test]
    fn test_preprocess_full() {
        let config = PreprocessConfig::default();
        let tokens = preprocess("The cats are running quickly!", &config);
        // lowercase, remove punct, remove stops, stem
        assert!(tokens.contains(&"cat".to_string()));
        // "running" -> "runn", "quickly" -> "quick" after stop word removal
    }

    #[test]
    fn test_preprocess_no_stem() {
        let config = PreprocessConfig {
            stem: false,
            ..Default::default()
        };
        let tokens = preprocess("The cats are running!", &config);
        assert!(tokens.contains(&"cats".to_string()));
        assert!(tokens.contains(&"running".to_string()));
    }
}
