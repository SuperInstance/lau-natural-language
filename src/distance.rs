//! String distance metrics: Levenshtein, Jaro-Winkler.

use serde::{Deserialize, Serialize};

/// Compute Levenshtein (edit) distance between two strings.
/// Returns the minimum number of single-character edits (insertions, deletions,
/// substitutions) to transform a into b.
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_len = a.chars().count();
    let b_len = b.chars().count();

    if a_len == 0 {
        return b_len;
    }
    if b_len == 0 {
        return a_len;
    }

    let mut matrix = vec![vec![0; b_len + 1]; a_len + 1];

    for (i, row) in matrix.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=b_len {
        matrix[0][j] = j;
    }

    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();

    for i in 1..=a_len {
        for j in 1..=b_len {
            let cost = if a_chars[i - 1] == b_chars[j - 1] { 0 } else { 1 };
            matrix[i][j] = std::cmp::min(
                std::cmp::min(
                    matrix[i - 1][j] + 1,     // deletion
                    matrix[i][j - 1] + 1,     // insertion
                ),
                matrix[i - 1][j - 1] + cost,  // substitution
            );
        }
    }

    matrix[a_len][b_len]
}

/// Compute normalized Levenshtein distance (0.0 = identical, 1.0 = completely different).
pub fn normalized_levenshtein(a: &str, b: &str) -> f64 {
    let max_len = std::cmp::max(a.chars().count(), b.chars().count());
    if max_len == 0 {
        return 0.0;
    }
    levenshtein_distance(a, b) as f64 / max_len as f64
}

/// Compute Levenshtein similarity (1.0 = identical, 0.0 = completely different).
pub fn levenshtein_similarity(a: &str, b: &str) -> f64 {
    1.0 - normalized_levenshtein(a, b)
}

/// Compute Jaro similarity between two strings.
pub fn jaro_similarity(a: &str, b: &str) -> f64 {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let a_len = a_chars.len();
    let b_len = b_chars.len();

    if a_len == 0 && b_len == 0 {
        return 1.0;
    }
    if a_len == 0 || b_len == 0 {
        return 0.0;
    }

    let match_distance = std::cmp::max(a_len, b_len) / 2 - 1;
    let mut a_matched = vec![false; a_len];
    let mut b_matched = vec![false; b_len];

    let mut matches = 0usize;
    let mut transpositions = 0usize;

    for i in 0..a_len {
        let start = if i > match_distance { i - match_distance } else { 0 };
        let end = std::cmp::min(i + match_distance + 1, b_len);

        for j in start..end {
            if b_matched[j] || a_chars[i] != b_chars[j] {
                continue;
            }
            a_matched[i] = true;
            b_matched[j] = true;
            matches += 1;
            break;
        }
    }

    if matches == 0 {
        return 0.0;
    }

    let mut k = 0;
    for i in 0..a_len {
        if !a_matched[i] {
            continue;
        }
        while !b_matched[k] {
            k += 1;
        }
        if a_chars[i] != b_chars[k] {
            transpositions += 1;
        }
        k += 1;
    }

    let matches = matches as f64;
    (matches / a_len as f64
        + matches / b_len as f64
        + (matches - transpositions as f64) / matches)
        / 3.0
}

/// Compute Jaro-Winkler similarity between two strings.
/// Gives extra weight to strings that share a common prefix (up to 4 chars).
/// `scaling` is typically 0.1.
pub fn jaro_winkler_similarity(a: &str, b: &str) -> f64 {
    jaro_winkler_similarity_with_scaling(a, b, 0.1)
}

/// Compute Jaro-Winkler similarity with custom scaling factor.
pub fn jaro_winkler_similarity_with_scaling(a: &str, b: &str, scaling: f64) -> f64 {
    let jaro = jaro_similarity(a, b);

    // Common prefix length (max 4)
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let prefix_len = a_chars
        .iter()
        .zip(b_chars.iter())
        .take(4)
        .take_while(|(a, b)| a == b)
        .count();

    jaro + prefix_len as f64 * scaling * (1.0 - jaro)
}

/// A string similarity searcher using distance metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FuzzyMatcher {
    pub threshold: f64,
}

impl FuzzyMatcher {
    /// Create a new fuzzy matcher with the given similarity threshold (0.0-1.0).
    pub fn new(threshold: f64) -> Self {
        FuzzyMatcher { threshold }
    }

    /// Find all strings in `candidates` that are similar to `query`.
    pub fn find_similar(&self, query: &str, candidates: &[&str]) -> Vec<(usize, f64)> {
        let mut results = Vec::new();
        for (i, candidate) in candidates.iter().enumerate() {
            let sim = jaro_winkler_similarity(query, candidate);
            if sim >= self.threshold {
                results.push((i, sim));
            }
        }
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        results
    }

    /// Find the best match.
    pub fn best_match(&self, query: &str, candidates: &[&str]) -> Option<(usize, f64)> {
        self.find_similar(query, candidates).into_iter().next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_levenshtein_identical() {
        assert_eq!(levenshtein_distance("hello", "hello"), 0);
    }

    #[test]
    fn test_levenshtein_insertion() {
        assert_eq!(levenshtein_distance("hello", "helllo"), 1);
    }

    #[test]
    fn test_levenshtein_deletion() {
        assert_eq!(levenshtein_distance("hello", "helo"), 1);
    }

    #[test]
    fn test_levenshtein_substitution() {
        assert_eq!(levenshtein_distance("hello", "hallo"), 1);
    }

    #[test]
    fn test_levenshtein_empty() {
        assert_eq!(levenshtein_distance("", "hello"), 5);
        assert_eq!(levenshtein_distance("hello", ""), 5);
        assert_eq!(levenshtein_distance("", ""), 0);
    }

    #[test]
    fn test_levenshtein_kitten_sitting() {
        assert_eq!(levenshtein_distance("kitten", "sitting"), 3);
    }

    #[test]
    fn test_normalized_levenshtein() {
        assert!((normalized_levenshtein("hello", "hello") - 0.0).abs() < 1e-9);
        assert!((normalized_levenshtein("hello", "world") - 0.8).abs() < 1e-9);
    }

    #[test]
    fn test_levenshtein_similarity() {
        assert!((levenshtein_similarity("hello", "hello") - 1.0).abs() < 1e-9);
        assert!((levenshtein_similarity("hello", "helo") - 0.8).abs() < 1e-9);
    }

    #[test]
    fn test_jaro_identical() {
        assert!((jaro_similarity("hello", "hello") - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_jaro_empty() {
        assert!((jaro_similarity("", "") - 1.0).abs() < 1e-9);
        assert!((jaro_similarity("hello", "") - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_jaro_martha() {
        // Classic example: MARTHA vs MARHTA
        let sim = jaro_similarity("MARTHA", "MARHTA");
        // Jaro should be high for these similar strings
        assert!(sim > 0.8);
    }

    #[test]
    fn test_jaro_winkler_prefix_bonus() {
        let jaro = jaro_similarity("dixon", "dickson");
        let jw = jaro_winkler_similarity("dixon", "dickson");
        // Jaro-Winkler should give higher score due to "di" prefix
        assert!(jw >= jaro);
    }

    #[test]
    fn test_jaro_winkler_identical() {
        assert!((jaro_winkler_similarity("hello", "hello") - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_fuzzy_matcher() {
        let matcher = FuzzyMatcher::new(0.8);
        let candidates = vec!["hello", "world", "hell", "help"];
        let results = matcher.find_similar("hello", &candidates);
        assert!(results.iter().any(|(i, _)| *i == 0)); // "hello" itself
        assert!(results.iter().any(|(i, _)| *i == 2)); // "hell" is similar
    }

    #[test]
    fn test_fuzzy_matcher_best() {
        let matcher = FuzzyMatcher::new(0.5);
        let candidates = vec!["hello", "world", "foo"];
        let best = matcher.best_match("hello", &candidates);
        assert_eq!(best.map(|(i, _)| i), Some(0));
    }
}
