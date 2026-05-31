//! Text classification: Naive Bayes and cosine similarity based.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A Naive Bayes text classifier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NaiveBayesClassifier {
    /// Per-class word counts: class -> word -> count
    class_word_counts: HashMap<String, HashMap<String, usize>>,
    /// Per-class total word counts
    class_totals: HashMap<String, usize>,
    /// Class prior counts
    class_priors: HashMap<String, usize>,
    /// Total documents
    total_docs: usize,
    /// Vocabulary size
    vocab_size: usize,
    /// Smoothing parameter (Laplace)
    smoothing: f64,
}

impl NaiveBayesClassifier {
    /// Create a new Naive Bayes classifier.
    pub fn new() -> Self {
        NaiveBayesClassifier {
            class_word_counts: HashMap::new(),
            class_totals: HashMap::new(),
            class_priors: HashMap::new(),
            total_docs: 0,
            vocab_size: 0,
            smoothing: 1.0,
        }
    }

    /// Create with custom smoothing.
    pub fn with_smoothing(smoothing: f64) -> Self {
        let mut nb = Self::new();
        nb.smoothing = smoothing;
        nb
    }

    /// Train on a document.
    pub fn train(&mut self, tokens: &[&str], class: &str) {
        self.total_docs += 1;
        *self.class_priors.entry(class.to_string()).or_insert(0) += 1;

        let word_counts = self
            .class_word_counts
            .entry(class.to_string())
            .or_insert_with(HashMap::new);

        let mut seen_vocab: HashMap<String, bool> = HashMap::new();
        for &token in tokens {
            *word_counts.entry(token.to_string()).or_insert(0) += 1;
            *self
                .class_totals
                .entry(class.to_string())
                .or_insert(0) += 1;
            seen_vocab.insert(token.to_string(), true);
        }

        self.vocab_size = std::cmp::max(self.vocab_size, seen_vocab.len());
    }

    /// Classify a document, returning the best class.
    pub fn classify(&self, tokens: &[&str]) -> String {
        let (best_class, _) = self.classify_with_scores(tokens);
        best_class
    }

    /// Classify a document, returning the best class and log-posterior scores.
    pub fn classify_with_scores(&self, tokens: &[&str]) -> (String, HashMap<String, f64>) {
        let mut scores: HashMap<String, f64> = HashMap::new();

        for class in self.class_priors.keys() {
            // Log prior
            let prior = self.class_priors[class] as f64 / self.total_docs as f64;
            let mut log_prob = prior.ln();

            let empty_map = HashMap::new();
            let word_counts = self
                .class_word_counts
                .get(class)
                .unwrap_or(&empty_map);
            let total = *self.class_totals.get(class).unwrap_or(&0) as f64;
            let v = self.vocab_size as f64;

            for &token in tokens {
                let count = *word_counts.get(token).unwrap_or(&0) as f64;
                // Log likelihood with Laplace smoothing
                log_prob += ((count + self.smoothing) / (total + self.smoothing * v)).ln();
            }

            scores.insert(class.clone(), log_prob);
        }

        let best_class = scores
            .iter()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(c, _)| c.clone())
            .unwrap_or_default();

        (best_class, scores)
    }

    /// Get the classes.
    pub fn classes(&self) -> Vec<&str> {
        self.class_priors.keys().map(|s| s.as_str()).collect()
    }
}

impl Default for NaiveBayesClassifier {
    fn default() -> Self {
        Self::new()
    }
}

/// Cosine similarity based classifier (k-NN style).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CosineClassifier {
    /// Training vectors: (label, vector)
    training_data: Vec<(String, Vec<f64>)>,
    /// Vocabulary for vectorization
    vocabulary: HashMap<String, usize>,
}

impl CosineClassifier {
    /// Create a new cosine similarity classifier.
    pub fn new() -> Self {
        CosineClassifier {
            training_data: Vec::new(),
            vocabulary: HashMap::new(),
        }
    }

    /// Build vocabulary from training documents.
    pub fn build_vocabulary(&mut self, documents: &[(&[&str], &str)]) {
        let mut vocab = HashMap::new();
        let mut idx = 0;
        for (tokens, _) in documents {
            for &token in *tokens {
                if !vocab.contains_key(token) {
                    vocab.insert(token.to_string(), idx);
                    idx += 1;
                }
            }
        }
        self.vocabulary = vocab;
    }

    /// Train on a document.
    pub fn train(&mut self, tokens: &[&str], label: &str) {
        let vector = self.vectorize(tokens);
        self.training_data.push((label.to_string(), vector));
    }

    /// Classify a document by finding the most similar training example.
    pub fn classify(&self, tokens: &[&str]) -> String {
        let query = self.vectorize(tokens);
        let mut best_label = String::new();
        let mut best_sim = f64::NEG_INFINITY;

        for (label, vec) in &self.training_data {
            let sim = cosine_sim(&query, vec);
            if sim > best_sim {
                best_sim = sim;
                best_label = label.clone();
            }
        }

        best_label
    }

    /// Classify with k-nearest neighbors.
    pub fn classify_knn(&self, tokens: &[&str], k: usize) -> String {
        let query = self.vectorize(tokens);
        let mut similarities: Vec<(f64, &str)> = self
            .training_data
            .iter()
            .map(|(label, vec)| (cosine_sim(&query, vec), label.as_str()))
            .collect();

        similarities.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        let mut class_counts: HashMap<&str, usize> = HashMap::new();
        for (_, label) in similarities.iter().take(k) {
            *class_counts.entry(label).or_insert(0) += 1;
        }

        class_counts
            .into_iter()
            .max_by_key(|(_, c)| *c)
            .map(|(l, _)| l.to_string())
            .unwrap_or_default()
    }

    fn vectorize(&self, tokens: &[&str]) -> Vec<f64> {
        let mut vec = vec![0.0; self.vocabulary.len()];
        for &token in tokens {
            if let Some(&idx) = self.vocabulary.get(token) {
                vec[idx] += 1.0;
            }
        }
        vec
    }
}

impl Default for CosineClassifier {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute cosine similarity between two vectors.
fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_naive_bayes_basic() {
        let mut nb = NaiveBayesClassifier::new();
        nb.train(&["great", "movie", "loved", "great"], "positive");
        nb.train(&["terrible", "movie", "hated", "awful"], "negative");
        nb.train(&["wonderful", "film", "great"], "positive");
        nb.train(&["bad", "film", "terrible"], "negative");

        let result = nb.classify(&["great", "movie"]);
        assert_eq!(result, "positive");
    }

    #[test]
    fn test_naive_bayes_negative() {
        let mut nb = NaiveBayesClassifier::new();
        nb.train(&["great", "movie"], "positive");
        nb.train(&["terrible", "movie", "hated"], "negative");
        nb.train(&["wonderful", "great"], "positive");
        nb.train(&["bad", "terrible", "awful"], "negative");

        let result = nb.classify(&["terrible", "awful"]);
        assert_eq!(result, "negative");
    }

    #[test]
    fn test_naive_bayes_scores() {
        let mut nb = NaiveBayesClassifier::new();
        nb.train(&["good", "great"], "pos");
        nb.train(&["bad", "terrible"], "neg");

        let (class, scores) = nb.classify_with_scores(&["good"]);
        assert_eq!(class, "pos");
        assert!(scores["pos"] > scores["neg"]);
    }

    #[test]
    fn test_cosine_classifier() {
        let mut cc = CosineClassifier::new();
        let docs = vec![
            (&["cat", "pet", "animal"][..], "animal"),
            (&["dog", "pet", "animal"][..], "animal"),
            (&["car", "engine", "speed"][..], "vehicle"),
        ];
        cc.build_vocabulary(&docs);
        for (tokens, label) in &docs {
            cc.train(tokens, label);
        }

        let result = cc.classify(&["cat", "pet"]);
        assert_eq!(result, "animal");
    }

    #[test]
    fn test_cosine_knn() {
        let mut cc = CosineClassifier::new();
        let docs = vec![
            (&["cat", "pet"][..], "animal"),
            (&["dog", "pet"][..], "animal"),
            (&["car", "engine"][..], "vehicle"),
        ];
        cc.build_vocabulary(&docs);
        for (tokens, label) in &docs {
            cc.train(tokens, label);
        }

        let result = cc.classify_knn(&["pet", "cat"], 3);
        assert_eq!(result, "animal");
    }
}
