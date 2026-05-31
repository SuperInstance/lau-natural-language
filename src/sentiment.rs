//! Sentiment analysis: lexicon-based approach.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A simple sentiment lexicon.
pub fn default_lexicon() -> HashMap<&'static str, f64> {
    let mut lexicon = HashMap::new();
    // Positive words
    for word in &[
        "good", "great", "excellent", "wonderful", "amazing", "love",
        "loved", "like", "liked", "happy", "joy", "fantastic", "beautiful",
        "awesome", "brilliant", "perfect", "nice", "best", "better", "enjoy",
        "enjoyed", "pleasant", "delightful", "superb", "outstanding",
        "positive", "fortunate", "correct", "superior",
    ] {
        lexicon.insert(*word, 1.0);
    }
    // Negative words
    for word in &[
        "bad", "terrible", "awful", "horrible", "hate", "hated", "dislike",
        "disliked", "sad", "angry", "worst", "worse", "poor", "ugly",
        "disgusting", "annoying", "boring", "dull", "fail", "failed",
        "wrong", "negative", "unfortunate", "inferior", "mediocre",
        "disappointing", "unpleasant", "miserable", "dreadful", "pathetic",
    ] {
        lexicon.insert(*word, -1.0);
    }
    // Intensifiers
    lexicon.insert("very", 1.5);
    lexicon.insert("extremely", 2.0);
    lexicon.insert("absolutely", 2.0);
    lexicon.insert("really", 1.3);
    // Negators (flip sign of next sentiment word)
    lexicon.insert("not", 0.0); // handled specially
    lexicon.insert("never", 0.0);
    lexicon.insert("no", 0.0);
    lexicon
}

/// Sentiment score result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentimentResult {
    /// Overall score: positive > 0, negative < 0
    pub score: f64,
    /// Normalized score in [-1, 1]
    pub normalized: f64,
    /// Number of positive words
    pub positive_count: usize,
    /// Number of negative words
    pub negative_count: usize,
    /// Label
    pub label: SentimentLabel,
}

/// Sentiment label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SentimentLabel {
    Positive,
    Negative,
    Neutral,
}

/// Lexicon-based sentiment analyzer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentimentAnalyzer {
    lexicon: HashMap<String, f64>,
    negators: Vec<String>,
    intensifiers: HashMap<String, f64>,
}

impl SentimentAnalyzer {
    /// Create with default lexicon.
    pub fn new() -> Self {
        let default = default_lexicon();
        let mut lexicon = HashMap::new();
        let mut negators = Vec::new();
        let mut intensifiers = HashMap::new();

        for (word, score) in default {
            if score == 0.0 {
                negators.push(word.to_string());
            } else if score > 1.0 {
                intensifiers.insert(word.to_string(), score);
            } else {
                lexicon.insert(word.to_string(), score);
            }
        }

        SentimentAnalyzer {
            lexicon,
            negators,
            intensifiers,
        }
    }

    /// Add a word to the lexicon.
    pub fn add_word(&mut self, word: &str, score: f64) {
        self.lexicon.insert(word.to_lowercase(), score);
    }

    /// Analyze sentiment of tokens.
    pub fn analyze(&self, tokens: &[&str]) -> SentimentResult {
        let mut score = 0.0;
        let mut positive_count = 0;
        let mut negative_count = 0;
        let mut negate = false;
        let mut intensify = 1.0;

        for token in tokens {
            let word = token.to_lowercase();

            // Check if it's a negator
            if self.negators.iter().any(|n| n == &word) {
                negate = true;
                continue;
            }

            // Check if it's an intensifier
            if let Some(&factor) = self.intensifiers.get(&word) {
                intensify = factor;
                continue;
            }

            // Check lexicon
            if let Some(&word_score) = self.lexicon.get(&word) {
                let mut s = word_score * intensify;
                if negate {
                    s = -s;
                }

                score += s;
                if s > 0.0 {
                    positive_count += 1;
                } else if s < 0.0 {
                    negative_count += 1;
                }

                negate = false;
                intensify = 1.0;
            }
        }

        let total = (positive_count + negative_count) as f64;
        let normalized = if total > 0.0 {
            score / total.abs().max(1.0)
        } else {
            0.0
        };

        let clamped = normalized.max(-1.0).min(1.0);

        let label = if clamped > 0.1 {
            SentimentLabel::Positive
        } else if clamped < -0.1 {
            SentimentLabel::Negative
        } else {
            SentimentLabel::Neutral
        };

        SentimentResult {
            score,
            normalized: clamped,
            positive_count,
            negative_count,
            label,
        }
    }

    /// Quick sentiment score.
    pub fn score(&self, tokens: &[&str]) -> f64 {
        self.analyze(tokens).score
    }
}

impl Default for SentimentAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_positive_sentiment() {
        let analyzer = SentimentAnalyzer::new();
        let result = analyzer.analyze(&["this", "is", "a", "great", "movie"]);
        assert!(result.score > 0.0);
        assert_eq!(result.label, SentimentLabel::Positive);
    }

    #[test]
    fn test_negative_sentiment() {
        let analyzer = SentimentAnalyzer::new();
        let result = analyzer.analyze(&["this", "is", "terrible", "and", "awful"]);
        assert!(result.score < 0.0);
        assert_eq!(result.label, SentimentLabel::Negative);
    }

    #[test]
    fn test_neutral_sentiment() {
        let analyzer = SentimentAnalyzer::new();
        let result = analyzer.analyze(&["the", "cat", "sat", "on", "the", "mat"]);
        assert_eq!(result.score, 0.0);
        assert_eq!(result.label, SentimentLabel::Neutral);
    }

    #[test]
    fn test_negation() {
        let analyzer = SentimentAnalyzer::new();
        let pos = analyzer.analyze(&["good"]);
        let neg = analyzer.analyze(&["not", "good"]);
        assert!(pos.score > 0.0);
        assert!(neg.score < 0.0);
    }

    #[test]
    fn test_intensifier() {
        let analyzer = SentimentAnalyzer::new();
        let plain = analyzer.analyze(&["good"]);
        let intense = analyzer.analyze(&["very", "good"]);
        assert!(intense.score > plain.score);
    }

    #[test]
    fn test_mixed_sentiment() {
        let analyzer = SentimentAnalyzer::new();
        let result = analyzer.analyze(&["good", "but", "terrible"]);
        // Both positive and negative words present
        assert!(result.positive_count > 0);
        assert!(result.negative_count > 0);
    }

    #[test]
    fn test_add_custom_word() {
        let mut analyzer = SentimentAnalyzer::new();
        analyzer.add_word("fantabulous", 2.0);
        let result = analyzer.analyze(&["fantabulous"]);
        assert!(result.score > 0.0);
    }
}
