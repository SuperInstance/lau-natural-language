//! Example: processing natural language commands for agent language understanding.

use lau_natural_language::prelude::*;

fn main() {
    println!("=== LAU Natural Language Processing ===\n");

    // Example command
    let command = "Send an email to John at john@example.com about the meeting in New York on Friday";

    println!("Input command: {}", command);
    println!();

    // Tokenization
    let tokens = whitespace_tokenize(command);
    println!("Tokens: {:?}", tokens);
    println!();

    // Named Entity Recognition
    let mut ner = NerEngine::with_defaults();
    ner.add_person("John");
    let entities = ner.extract(command);
    println!("Entities:");
    for entity in &entities {
        println!("  [{}] {} (confidence: {:.2})", entity.entity_type, entity.text, entity.confidence);
    }
    println!();

    // Sentiment
    let sentiment_analyzer = SentimentAnalyzer::new();
    let sentiment = sentiment_analyzer.analyze(&tokens.iter().map(|s| *s).collect::<Vec<_>>());
    println!("Sentiment: {:?} (score: {:.2})", sentiment.label, sentiment.score);
    println!();

    // String matching for command intent
    let commands = vec!["send email", "set reminder", "check calendar", "search web"];
    let matcher = FuzzyMatcher::new(0.6);
    let query = "send message";
    if let Some((idx, score)) = matcher.best_match(query, &commands) {
        println!("Intent match: '{}' -> '{}' (score: {:.2})", query, commands[idx], score);
    }
    println!();

    // Preprocessing
    let config = PreprocessConfig::default();
    let processed = preprocess(command, &config);
    println!("Preprocessed: {:?}", processed);
    println!();

    // N-gram model example
    let mut bigram = NgramModel::new(2);
    bigram.train(&["send", "email", "to", "john"]);
    bigram.train(&["send", "message", "to", "jane"]);
    bigram.train(&["send", "email", "to", "bob"]);
    println!("Bigram P(email|send) = {:.4}", bigram.probability(&["send", "email"]));
    println!("Next after 'send': {:?}", bigram.generate_next(&["send"]));

    // Distance metrics
    println!();
    println!("Levenshtein('hello','hallo') = {}", levenshtein_distance("hello", "hallo"));
    println!("Jaro-Winkler('hello','hallo') = {:.4}", jaro_winkler_similarity("hello", "hallo"));
}
