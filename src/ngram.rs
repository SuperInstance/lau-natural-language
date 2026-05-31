//! N-gram models: counting, probability estimation, perplexity.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// An N-gram model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NgramModel {
    pub n: usize,
    ngram_counts: HashMap<Vec<String>, usize>,
    context_counts: HashMap<Vec<String>, usize>,
    total_ngrams: usize,
    /// Laplace smoothing parameter
    pub smoothing: f64,
    vocab: HashMap<String, usize>,
}

impl NgramModel {
    /// Create a new n-gram model with the given n.
    pub fn new(n: usize) -> Self {
        NgramModel {
            n,
            ngram_counts: HashMap::new(),
            context_counts: HashMap::new(),
            total_ngrams: 0,
            smoothing: 1.0,
            vocab: HashMap::new(),
        }
    }

    /// Create with custom smoothing.
    pub fn with_smoothing(n: usize, smoothing: f64) -> Self {
        let mut model = Self::new(n);
        model.smoothing = smoothing;
        model
    }

    /// Train on a sequence of tokens.
    pub fn train(&mut self, tokens: &[&str]) {
        // Add to vocabulary
        for &token in tokens {
            if !self.vocab.contains_key(token) {
                let idx = self.vocab.len();
                self.vocab.insert(token.to_string(), idx);
            }
        }

        if tokens.len() < self.n {
            return;
        }

        for i in 0..=tokens.len() - self.n {
            let ngram: Vec<String> = tokens[i..i + self.n].iter().map(|s| s.to_string()).collect();
            *self.ngram_counts.entry(ngram.clone()).or_insert(0) += 1;
            self.total_ngrams += 1;

            // Context is everything except the last token
            let context: Vec<String> = ngram[..self.n - 1].to_vec();
            *self.context_counts.entry(context).or_insert(0) += 1;
        }
    }

    /// Get the count of an n-gram.
    pub fn count(&self, ngram: &[&str]) -> usize {
        let key: Vec<String> = ngram.iter().map(|s| s.to_string()).collect();
        *self.ngram_counts.get(&key).unwrap_or(&0)
    }

    /// Get the probability of an n-gram with Laplace smoothing.
    /// P(w_n | w_1..w_{n-1}) = (C(w_1..w_n) + alpha) / (C(w_1..w_{n-1}) + alpha * V)
    pub fn probability(&self, ngram: &[&str]) -> f64 {
        let key: Vec<String> = ngram.iter().map(|s| s.to_string()).collect();
        let context: Vec<String> = key[..self.n - 1].to_vec();
        let count = *self.ngram_counts.get(&key).unwrap_or(&0) as f64;
        let context_count = *self.context_counts.get(&context).unwrap_or(&0) as f64;
        let v = self.vocab.len() as f64;
        (count + self.smoothing) / (context_count + self.smoothing * v)
    }

    /// Get the log probability of a sequence.
    pub fn sequence_log_probability(&self, tokens: &[&str]) -> f64 {
        if tokens.len() < self.n {
            return f64::NEG_INFINITY;
        }
        let mut log_prob = 0.0;
        for i in 0..=tokens.len() - self.n {
            let ngram = &tokens[i..i + self.n];
            let p = self.probability(ngram);
            if p > 0.0 {
                log_prob += p.ln();
            } else {
                log_prob += f64::NEG_INFINITY;
            }
        }
        log_prob
    }

    /// Compute perplexity of a test sequence.
    /// Perplexity = exp(-1/N * sum(log P(w_i | context)))
    pub fn perplexity(&self, tokens: &[&str]) -> f64 {
        if tokens.len() < self.n {
            return f64::INFINITY;
        }
        let n_ngrams = tokens.len() - self.n + 1;
        let log_prob = self.sequence_log_probability(tokens);
        (-log_prob / n_ngrams as f64).exp()
    }

    /// Generate the next token given a context.
    pub fn generate_next(&self, context: &[&str]) -> Option<String> {
        let context_key: Vec<String> = context.iter().map(|s| s.to_string()).collect();
        let mut best_token = None;
        let mut best_prob = 0.0f64;

        for token in self.vocab.keys() {
            let mut ngram = context_key.clone();
            ngram.push(token.clone());
            let prob = self.probability(&ngram.iter().map(|s| s.as_str()).collect::<Vec<_>>());
            if prob > best_prob {
                best_prob = prob;
                best_token = Some(token.clone());
            }
        }

        best_token
    }

    /// Get total number of n-grams.
    pub fn total_ngrams(&self) -> usize {
        self.total_ngrams
    }

    /// Get vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Get all n-grams with their counts.
    pub fn ngrams(&self) -> &HashMap<Vec<String>, usize> {
        &self.ngram_counts
    }
}

/// Count n-grams in a token sequence (utility function).
pub fn count_ngrams(tokens: &[&str], n: usize) -> HashMap<Vec<String>, usize> {
    let mut counts = HashMap::new();
    if tokens.len() < n {
        return counts;
    }
    for i in 0..=tokens.len() - n {
        let ngram: Vec<String> = tokens[i..i + n].iter().map(|s| s.to_string()).collect();
        *counts.entry(ngram).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unigram_counts() {
        let mut model = NgramModel::new(1);
        model.train(&["hello", "world", "hello"]);
        assert_eq!(model.count(&["hello"]), 2);
        assert_eq!(model.count(&["world"]), 1);
        assert_eq!(model.total_ngrams(), 3);
    }

    #[test]
    fn test_bigram_counts() {
        let mut model = NgramModel::new(2);
        model.train(&["the", "cat", "sat", "on", "the", "mat"]);
        assert_eq!(model.count(&["the", "cat"]), 1);
        assert_eq!(model.count(&["the", "mat"]), 1);
        assert_eq!(model.count(&["cat", "sat"]), 1);
    }

    #[test]
    fn test_trigram_counts() {
        let mut model = NgramModel::new(3);
        model.train(&["the", "cat", "sat", "on", "the", "mat"]);
        assert_eq!(model.count(&["the", "cat", "sat"]), 1);
    }

    #[test]
    fn test_probability_smoothed() {
        let mut model = NgramModel::new(2);
        model.train(&["the", "cat", "the", "dog"]);
        // P(cat | the) should be higher than P(dog | the) since both appear once
        let p_cat = model.probability(&["the", "cat"]);
        let p_dog = model.probability(&["the", "dog"]);
        // Both have same count, so probs should be equal
        assert!((p_cat - p_dog).abs() < 1e-9);
        // But both should be positive
        assert!(p_cat > 0.0);
    }

    #[test]
    fn test_perplexity() {
        let mut model = NgramModel::new(2);
        model.train(&["the", "cat", "sat", "on", "the", "mat"]);
        // Test on training data — perplexity should be finite
        let pp = model.perplexity(&["the", "cat", "sat"]);
        assert!(pp.is_finite());
        assert!(pp > 0.0);
    }

    #[test]
    fn test_generate_next() {
        let mut model = NgramModel::new(2);
        model.train(&["the", "cat", "the", "cat", "the", "dog"]);
        // "the" -> "cat" (2 times) vs "the" -> "dog" (1 time)
        let next = model.generate_next(&["the"]);
        assert_eq!(next.as_deref(), Some("cat"));
    }

    #[test]
    fn test_count_ngrams_utility() {
        let counts = count_ngrams(&["a", "b", "a", "b"], 2);
        assert_eq!(counts[&vec!["a".to_string(), "b".to_string()]], 2);
    }

    #[test]
    fn test_unigram_probability() {
        let mut model = NgramModel::new(1);
        model.train(&["a", "a", "b"]);
        let p_a = model.probability(&["a"]);
        let p_b = model.probability(&["b"]);
        assert!(p_a > p_b);
    }

    #[test]
    fn test_empty_training() {
        let mut model = NgramModel::new(2);
        model.train(&["hello"]); // Too short for bigrams
        assert_eq!(model.total_ngrams(), 0);
    }
}
