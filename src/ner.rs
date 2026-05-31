//! Named Entity Recognition: pattern-matching based approach.

use serde::{Deserialize, Serialize};

/// Entity types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityType {
    Person,
    Organization,
    Location,
    Date,
    Time,
    Money,
    Percentage,
    Email,
    Phone,
    Url,
    Hashtag,
    Mention,
}

impl std::fmt::Display for EntityType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EntityType::Person => write!(f, "PERSON"),
            EntityType::Organization => write!(f, "ORG"),
            EntityType::Location => write!(f, "LOC"),
            EntityType::Date => write!(f, "DATE"),
            EntityType::Time => write!(f, "TIME"),
            EntityType::Money => write!(f, "MONEY"),
            EntityType::Percentage => write!(f, "PERCENT"),
            EntityType::Email => write!(f, "EMAIL"),
            EntityType::Phone => write!(f, "PHONE"),
            EntityType::Url => write!(f, "URL"),
            EntityType::Hashtag => write!(f, "HASHTAG"),
            EntityType::Mention => write!(f, "MENTION"),
        }
    }
}

/// A recognized entity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub text: String,
    pub entity_type: EntityType,
    pub start: usize,
    pub end: usize,
    pub confidence: f64,
}

/// Pattern-based NER engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NerEngine {
    /// Known persons (lowercase)
    persons: Vec<String>,
    /// Known organizations (lowercase)
    organizations: Vec<String>,
    /// Known locations (lowercase)
    locations: Vec<String>,
}

impl NerEngine {
    /// Create a new NER engine.
    pub fn new() -> Self {
        NerEngine {
            persons: Vec::new(),
            organizations: Vec::new(),
            locations: Vec::new(),
        }
    }

    /// Create with common English entities.
    pub fn with_defaults() -> Self {
        let mut engine = Self::new();

        // Common locations
        for loc in &[
            "new york", "london", "paris", "tokyo", "berlin", "moscow",
            "beijing", "sydney", "toronto", "chicago", "los angeles",
            "san francisco", "washington", "boston", "seattle", "austin",
            "california", "texas", "florida", "england", "france", "germany",
            "japan", "china", "canada", "australia", "europe", "asia",
            "america", "usa", "uk", "india", "brazil", "mexico",
        ] {
            engine.add_location(loc);
        }

        // Common organizations
        for org in &[
            "google", "apple", "microsoft", "amazon", "facebook", "meta",
            "twitter", "netflix", "tesla", "ibm", "intel", "nvidia",
            "openai", "the white house", "congress", "senate", "united nations",
        ] {
            engine.add_organization(org);
        }

        engine
    }

    /// Add a known person.
    pub fn add_person(&mut self, name: &str) {
        self.persons.push(name.to_lowercase());
    }

    /// Add a known organization.
    pub fn add_organization(&mut self, name: &str) {
        self.organizations.push(name.to_lowercase());
    }

    /// Add a known location.
    pub fn add_location(&mut self, name: &str) {
        self.locations.push(name.to_lowercase());
    }

    /// Extract entities from text.
    pub fn extract(&self, text: &str) -> Vec<Entity> {
        let mut entities = Vec::new();
        let lower = text.to_lowercase();

        // Extract gazetteer-based entities
        self.extract_gazetteer(&lower, text, &mut entities);

        // Extract pattern-based entities
        self.extract_patterns(text, &mut entities);

        // Sort by start position
        entities.sort_by_key(|e| e.start);

        entities
    }

    fn extract_gazetteer(&self, lower: &str, original: &str, entities: &mut Vec<Entity>) {
        // Locations
        for loc in &self.locations {
            if let Some(start) = lower.find(loc.as_str()) {
                let end = start + loc.len();
                // Check word boundaries
                if self.is_word_boundary(lower, start, end) {
                    entities.push(Entity {
                        text: original[start..end].to_string(),
                        entity_type: EntityType::Location,
                        start,
                        end,
                        confidence: 0.9,
                    });
                }
            }
        }

        // Organizations
        for org in &self.organizations {
            if let Some(start) = lower.find(org.as_str()) {
                let end = start + org.len();
                if self.is_word_boundary(lower, start, end) {
                    entities.push(Entity {
                        text: original[start..end].to_string(),
                        entity_type: EntityType::Organization,
                        start,
                        end,
                        confidence: 0.85,
                    });
                }
            }
        }

        // Persons
        for person in &self.persons {
            if let Some(start) = lower.find(person.as_str()) {
                let end = start + person.len();
                if self.is_word_boundary(lower, start, end) {
                    entities.push(Entity {
                        text: original[start..end].to_string(),
                        entity_type: EntityType::Person,
                        start,
                        end,
                        confidence: 0.85,
                    });
                }
            }
        }
    }

    fn extract_patterns(&self, text: &str, entities: &mut Vec<Entity>) {
        // Emails
        self.extract_regex_like(text, |c| c == '@', EntityType::Email, entities);

        // Hashtags
        for (i, c) in text.char_indices() {
            if c == '#' {
                let after = &text[i + '#'.len_utf8()..];
                let end = after
                    .find(|c: char| c.is_whitespace() || c.is_ascii_punctuation())
                    .map(|pos| i + '#'.len_utf8() + pos)
                    .unwrap_or(text.len());
                if end > i + 1 {
                    entities.push(Entity {
                        text: text[i..end].to_string(),
                        entity_type: EntityType::Hashtag,
                        start: i,
                        end,
                        confidence: 0.95,
                    });
                }
            }
        }

        // Mentions
        for (i, c) in text.char_indices() {
            if c == '@' {
                let after = &text[i + '@'.len_utf8()..];
                let end = after
                    .find(|c: char| c.is_whitespace() || c.is_ascii_punctuation())
                    .map(|pos| i + '@'.len_utf8() + pos)
                    .unwrap_or(text.len());
                if end > i + 1 {
                    entities.push(Entity {
                        text: text[i..end].to_string(),
                        entity_type: EntityType::Mention,
                        start: i,
                        end,
                        confidence: 0.95,
                    });
                }
            }
        }

        // Money patterns: $ followed by digits
        for (i, c) in text.char_indices() {
            if c == '$' {
                let rest = &text[i + 1..];
                let end_offset = rest
                    .find(|c: char| !c.is_ascii_digit() && c != '.' && c != ',')
                    .unwrap_or(rest.len());
                if end_offset > 0 {
                    entities.push(Entity {
                        text: text[i..i + 1 + end_offset].to_string(),
                        entity_type: EntityType::Money,
                        start: i,
                        end: i + 1 + end_offset,
                        confidence: 0.9,
                    });
                }
            }
        }

        // Percentage patterns
        for (i, c) in text.char_indices() {
            if c == '%' && i > 0 {
                let before = &text[..i];
                let start = before
                    .rfind(|c: char| !c.is_ascii_digit() && c != '.' && c != ',')
                    .map(|pos| pos + 1)
                    .unwrap_or(0);
                if start < i {
                    entities.push(Entity {
                        text: text[start..i + 1].to_string(),
                        entity_type: EntityType::Percentage,
                        start,
                        end: i + 1,
                        confidence: 0.9,
                    });
                }
            }
        }

        // URLs
        let lower = text.to_lowercase();
        for prefix in &["http://", "https://", "www."] {
            if let Some(start) = lower.find(prefix) {
                let end = text[start..]
                    .find(|c: char| c.is_whitespace())
                    .map(|pos| start + pos)
                    .unwrap_or(text.len());
                entities.push(Entity {
                    text: text[start..end].to_string(),
                    entity_type: EntityType::Url,
                    start,
                    end,
                    confidence: 0.95,
                });
            }
        }
    }

    fn extract_regex_like(
        &self,
        text: &str,
        has_at: impl Fn(char) -> bool,
        entity_type: EntityType,
        entities: &mut Vec<Entity>,
    ) {
        for (i, c) in text.char_indices() {
            if has_at(c) && i > 0 {
                // Find start of token
                let before = &text[..i];
                let start = before
                    .rfind(|c: char| c.is_whitespace())
                    .map(|pos| pos + 1)
                    .unwrap_or(0);
                // Find end of token
                let after = &text[i + 1..];
                let end_offset = after
                    .find(|c: char| c.is_whitespace())
                    .unwrap_or(after.len());
                let end = i + 1 + end_offset;
                if start < i && end > i + 1 {
                    entities.push(Entity {
                        text: text[start..end].to_string(),
                        entity_type,
                        start,
                        end,
                        confidence: 0.85,
                    });
                }
            }
        }
    }

    fn is_word_boundary(&self, text: &str, start: usize, end: usize) -> bool {
        let before_ok = start == 0
            || text
                .as_bytes()
                .get(start - 1)
                .map(|&c| c == b' ' || c == b'\t' || c == b'\n')
                .unwrap_or(true);
        let after_ok = end >= text.len()
            || text
                .as_bytes()
                .get(end)
                .map(|&c| c == b' ' || c == b'\t' || c == b'\n' || c == b'.' || c == b',')
                .unwrap_or(true);
        before_ok && after_ok
    }
}

impl Default for NerEngine {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_location() {
        let engine = NerEngine::with_defaults();
        let entities = engine.extract("I live in New York");
        let locs: Vec<_> = entities.iter().filter(|e| e.entity_type == EntityType::Location).collect();
        assert!(!locs.is_empty());
        assert_eq!(locs[0].text, "New York");
    }

    #[test]
    fn test_extract_organization() {
        let engine = NerEngine::with_defaults();
        let entities = engine.extract("I work at Google");
        let orgs: Vec<_> = entities.iter().filter(|e| e.entity_type == EntityType::Organization).collect();
        assert!(!orgs.is_empty());
    }

    #[test]
    fn test_extract_email() {
        let engine = NerEngine::new();
        let entities = engine.extract("Contact user@example.com for info");
        let emails: Vec<_> = entities.iter().filter(|e| e.entity_type == EntityType::Email).collect();
        assert!(!emails.is_empty());
        assert!(emails[0].text.contains("@"));
    }

    #[test]
    fn test_extract_hashtag() {
        let engine = NerEngine::new();
        let entities = engine.extract("This is #awesome");
        let tags: Vec<_> = entities.iter().filter(|e| e.entity_type == EntityType::Hashtag).collect();
        assert!(!tags.is_empty());
        assert_eq!(tags[0].text, "#awesome");
    }

    #[test]
    fn test_extract_money() {
        let engine = NerEngine::new();
        let entities = engine.extract("It costs $42.50");
        let money: Vec<_> = entities.iter().filter(|e| e.entity_type == EntityType::Money).collect();
        assert!(!money.is_empty());
        assert_eq!(money[0].text, "$42.50");
    }

    #[test]
    fn test_extract_url() {
        let engine = NerEngine::new();
        let entities = engine.extract("Visit https://example.com for info");
        let urls: Vec<_> = entities.iter().filter(|e| e.entity_type == EntityType::Url).collect();
        assert!(!urls.is_empty());
    }

    #[test]
    fn test_extract_percentage() {
        let engine = NerEngine::new();
        let entities = engine.extract("Revenue grew 42%");
        let pcts: Vec<_> = entities.iter().filter(|e| e.entity_type == EntityType::Percentage).collect();
        assert!(!pcts.is_empty());
    }

    #[test]
    fn test_custom_entity() {
        let mut engine = NerEngine::new();
        engine.add_person("John Smith");
        engine.add_location("Springfield");
        let entities = engine.extract("John Smith went to Springfield");
        assert!(entities.len() >= 2);
    }

    #[test]
    fn test_no_entities() {
        let engine = NerEngine::new();
        let entities = engine.extract("the cat sat on the mat");
        // Should have no entities (no gazetteer matches, no patterns)
        let non_trivial: Vec<_> = entities
            .iter()
            .filter(|e| e.entity_type != EntityType::Hashtag && e.entity_type != EntityType::Mention)
            .collect();
        assert!(non_trivial.is_empty());
    }
}
