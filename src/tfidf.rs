//! TF-IDF computation and document similarity.

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Compute term frequency for a document (raw count).
pub fn term_frequency<'a>(tokens: &'a [&'a str]) -> HashMap<&'a str, f64> {
    let mut counts: HashMap<&str, f64> = HashMap::new();
    for &token in tokens {
        *counts.entry(token).or_insert(0.0) += 1.0;
    }
    counts
}

/// Compute normalized term frequency (count / total tokens).
pub fn normalized_term_frequency<'a>(tokens: &'a [&'a str]) -> HashMap<&'a str, f64> {
    let total = tokens.len() as f64;
    let counts = term_frequency(tokens);
    let mut result = HashMap::new();
    for (k, v) in counts {
        result.insert(k, v / total);
    }
    result
}

/// Compute inverse document frequency for a corpus.
/// Returns IDF for each unique term across all documents.
pub fn inverse_document_frequency(documents: &[Vec<&str>]) -> HashMap<String, f64> {
    let n = documents.len() as f64;
    let mut doc_freq: HashMap<String, usize> = HashMap::new();

    for doc in documents {
        let mut seen: HashMap<&str, bool> = HashMap::new();
        for &token in doc {
            seen.insert(token, true);
        }
        for &token in seen.keys() {
            *doc_freq.entry(token.to_string()).or_insert(0) += 1;
        }
    }

    let mut idf: HashMap<String, f64> = HashMap::new();
    for (term, df) in doc_freq {
        // IDF with smoothing: log((1 + N) / (1 + df)) + 1
        idf.insert(term, ((1.0 + n) / (1.0 + df as f64)).ln() + 1.0);
    }
    idf
}

/// TF-IDF vectorizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TfidfVectorizer {
    /// Vocabulary: term -> index
    vocabulary: HashMap<String, usize>,
    /// IDF values: index -> idf
    idf: Vec<f64>,
    /// Whether fitted
    fitted: bool,
}

impl TfidfVectorizer {
    /// Create a new unfitted vectorizer.
    pub fn new() -> Self {
        TfidfVectorizer {
            vocabulary: HashMap::new(),
            idf: Vec::new(),
            fitted: false,
        }
    }

    /// Fit the vectorizer on documents.
    pub fn fit(&mut self, documents: &[Vec<&str>]) {
        // Build vocabulary
        let mut vocab_set: HashMap<String, usize> = HashMap::new();
        let mut idx = 0;
        for doc in documents {
            for &token in doc {
                if !vocab_set.contains_key(token) {
                    vocab_set.insert(token.to_string(), idx);
                    idx += 1;
                }
            }
        }
        self.vocabulary = vocab_set;

        // Compute IDF
        let idf_map = inverse_document_frequency(documents);
        self.idf = vec![0.0; self.vocabulary.len()];
        for (term, &index) in &self.vocabulary {
            self.idf[index] = *idf_map.get(term).unwrap_or(&1.0);
        }

        self.fitted = true;
    }

    /// Transform documents to TF-IDF matrix.
    /// Returns a DMatrix where rows are documents and columns are features.
    pub fn transform(&self, documents: &[Vec<&str>]) -> DMatrix<f64> {
        let n_docs = documents.len();
        let n_features = self.vocabulary.len();
        let mut matrix = DMatrix::zeros(n_docs, n_features);

        for (doc_idx, doc) in documents.iter().enumerate() {
            let tf = term_frequency(doc);
            for (&term, &tf_val) in &tf {
                if let Some(&feat_idx) = self.vocabulary.get(term) {
                    matrix[(doc_idx, feat_idx)] = tf_val * self.idf[feat_idx];
                }
            }
        }

        // L2 normalize each row
        for i in 0..n_docs {
            let row = matrix.row(i);
            let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 0.0 {
                for j in 0..n_features {
                    matrix[(i, j)] /= norm;
                }
            }
        }

        matrix
    }

    /// Fit and transform in one step.
    pub fn fit_transform(&mut self, documents: &[Vec<&str>]) -> DMatrix<f64> {
        self.fit(documents);
        self.transform(documents)
    }

    /// Get the vocabulary.
    pub fn vocabulary(&self) -> &HashMap<String, usize> {
        &self.vocabulary
    }

    /// Get IDF values.
    pub fn idf(&self) -> &[f64] {
        &self.idf
    }
}

impl Default for TfidfVectorizer {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute cosine similarity between two vectors.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "Vectors must have same length");
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Compute pairwise cosine similarity between all rows of a matrix.
pub fn cosine_similarity_matrix(matrix: &DMatrix<f64>) -> DMatrix<f64> {
    let n = matrix.nrows();
    let mut sim = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let a: Vec<f64> = matrix.row(i).iter().copied().collect();
            let b: Vec<f64> = matrix.row(j).iter().copied().collect();
            sim[(i, j)] = cosine_similarity(&a, &b);
        }
    }
    sim
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_term_frequency() {
        let tokens = vec!["hello", "world", "hello"];
        let tf = term_frequency(&tokens);
        assert_eq!(tf["hello"], 2.0);
        assert_eq!(tf["world"], 1.0);
    }

    #[test]
    fn test_normalized_tf() {
        let tokens = vec!["hello", "world", "hello"];
        let tf = normalized_term_frequency(&tokens);
        assert!((tf["hello"] - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn test_idf() {
        let docs = vec![
            vec!["hello", "world"],
            vec!["hello", "foo"],
        ];
        let idf = inverse_document_frequency(&docs);
        // "hello" appears in both docs, so IDF should be lower
        assert!(idf["hello"] < idf["foo"]);
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_cosine_similarity_zero_vector() {
        let a = vec![0.0, 0.0];
        let b = vec![1.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn test_tfidf_vectorizer() {
        let docs = vec![
            vec!["the", "cat", "sat"],
            vec!["the", "dog", "sat"],
            vec!["cat", "dog"],
        ];
        let mut v = TfidfVectorizer::new();
        let matrix = v.fit_transform(&docs);
        assert_eq!(matrix.nrows(), 3);
        assert_eq!(matrix.ncols(), v.vocabulary().len());
    }

    #[test]
    fn test_cosine_similarity_matrix() {
        let docs = vec![
            vec!["hello", "world"],
            vec!["hello", "world"],
            vec!["foo", "bar"],
        ];
        let mut v = TfidfVectorizer::new();
        let matrix = v.fit_transform(&docs);
        let sim = cosine_similarity_matrix(&matrix);
        // Identical docs should have similarity 1.0
        assert!((sim[(0, 1)] - 1.0).abs() < 1e-6);
        // Different docs should have lower similarity
        assert!(sim[(0, 2)] < sim[(0, 1)]);
    }
}
