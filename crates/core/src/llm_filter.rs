use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::time::Duration;

use crate::metadata::today_iso_date;

const OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtractedFilters {
    pub date_from: Option<String>,
    pub date_to: Option<String>,
    pub location: Option<String>,
    pub camera: Option<String>,
    pub semantic_query: String,
    #[serde(default)]
    pub llm_model: Option<String>,
}

impl ExtractedFilters {
    pub fn has_metadata_filters(&self) -> bool {
        self.date_from.is_some()
            || self.date_to.is_some()
            || self.location.is_some()
            || self.camera.is_some()
    }
}

#[derive(Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaModelInfo>,
}

#[derive(Deserialize)]
struct OllamaModelInfo {
    name: String,
    #[serde(default)]
    size: u64,
}

#[derive(Deserialize)]
struct OllamaChatResponse {
    message: OllamaMessage,
}

#[derive(Deserialize)]
struct OllamaMessage {
    content: String,
}

#[derive(Deserialize)]
struct RawFilters {
    date_from: Option<String>,
    date_to: Option<String>,
    location: Option<String>,
    camera: Option<String>,
    #[serde(default)]
    semantic_query: String,
}

fn http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .http_status_as_error(true)
        .build()
        .new_agent()
}

/// Detect the smallest installed Google Gemma model in local Ollama.
/// Returns `Ok(Some(model_name))` if Ollama is running and has a Gemma model,
/// `Ok(None)` if reachable with no Gemma model installed, or `Err` if Ollama is not reachable.
pub fn detect_gemma_model() -> Result<Option<String>> {
    let agent = http_agent(2);
    let url = format!("{OLLAMA_BASE_URL}/api/tags");
    let resp = agent
        .get(&url)
        .call()
        .map_err(|e| anyhow!("Ollama is not reachable at {OLLAMA_BASE_URL}: {e}"))?;
    let body = resp
        .into_body()
        .read_to_string()
        .context("Failed to read Ollama /api/tags response")?;
    let parsed: OllamaTagsResponse =
        serde_json::from_str(&body).context("Invalid Ollama /api/tags JSON")?;

    let mut gemma_models: Vec<&OllamaModelInfo> = parsed
        .models
        .iter()
        .filter(|m| m.name.to_ascii_lowercase().starts_with("gemma"))
        .collect();

    if gemma_models.is_empty() {
        return Ok(None);
    }

    // Prefer the smallest Gemma model for fast low-latency filter extraction on GPU.
    gemma_models.sort_by_key(|m| m.size);
    Ok(Some(gemma_models[0].name.clone()))
}

/// Pre-load the Gemma model into GPU VRAM so the first query is fast.
pub fn warmup_gemma_model(model: &str) -> Result<()> {
    let payload = serde_json::json!({
        "model": model,
        "stream": false,
        "keep_alive": "30m",
        "options": {
            "num_gpu": 99,
            "num_predict": 1
        },
        "messages": [
            { "role": "user", "content": "ok" }
        ]
    });
    let agent = http_agent(30);
    let url = format!("{OLLAMA_BASE_URL}/api/chat");
    let _ = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(payload.to_string())
        .map_err(|e| anyhow!("Ollama warmup failed ({model}): {e}"))?;
    Ok(())
}

const GENERIC_SCENE_WORDS: &[&str] = &[
    "beach", "park", "home", "house", "room", "street", "road", "outdoor", "outdoors",
    "indoor", "indoors", "mountain", "mountains", "lake", "river", "forest", "garden",
    "office", "school", "college", "restaurant", "cafe", "temple", "church", "mosque",
    "market", "mall", "airport", "station", "party", "wedding", "city", "town", "village",
    "nature", "sky", "pool", "hotel", "bridge", "fort", "palace", "desert", "snow", "rain",
    "night", "morning", "evening", "sunset", "sunrise", "field", "farm", "highway",
    "playground", "stage", "hall", "kitchen", "bedroom", "bathroom", "balcony", "terrace",
    "roof", "rooftop", "car", "bus", "train", "bike", "flight", "boat", "place", "there",
    "here", "somewhere", "anywhere",
];

const FILLER_WORDS: &[&str] = &[
    "photo", "photos", "pic", "pics", "picture", "pictures", "image", "images", "shot",
    "shots", "clicked", "taken", "captured", "showing", "with", "from", "in", "at", "on",
    "of", "by", "during", "around", "near", "the", "a", "an", "my", "our", "all", "me",
    "show", "find", "search", "get", "give", "and", "to", "for", "that", "were", "was",
    "are", "is", "year", "month", "date", "day", "place", "location", "camera", "phone",
    "device",
];

/// Use an on-device Google Gemma model (via local Ollama) to extract deterministic
/// metadata filters (date range, location, camera) and the remaining semantic query.
pub fn extract_filters_with_gemma(query: &str, model: &str) -> Result<ExtractedFilters> {
    let today = today_iso_date();
    let system_prompt = format!(
        "Extract ONLY explicitly mentioned metadata filters from the user's photo search query. \
Return JSON with keys: date_from, date_to, location, camera, semantic_query. \
NEVER invent or guess values. If not explicitly mentioned in the query, set the field to null. \
NEVER use today's date unless the user says \"today\". \
Only put real city, state, or country names in location (never words like beach, park, outdoor, indoor, home, street, temple, hotel). \
Today's date (use ONLY for relative words like \"last year\" or \"yesterday\"): {today}.

Examples:
User: \"photos in Ankleshwar\"
JSON: {{\"date_from\": null, \"date_to\": null, \"location\": \"Ankleshwar\", \"camera\": null, \"semantic_query\": \"\"}}
User: \"photos from 2019\"
JSON: {{\"date_from\": \"2019-01-01\", \"date_to\": \"2019-12-31\", \"location\": null, \"camera\": null, \"semantic_query\": \"\"}}
User: \"pink dress in Ankleshwar 2019\"
JSON: {{\"date_from\": \"2019-01-01\", \"date_to\": \"2019-12-31\", \"location\": \"Ankleshwar\", \"camera\": null, \"semantic_query\": \"pink dress\"}}
User: \"sunset at beach\"
JSON: {{\"date_from\": null, \"date_to\": null, \"location\": null, \"camera\": null, \"semantic_query\": \"sunset at beach\"}}
User: \"photos taken with Redmi\"
JSON: {{\"date_from\": null, \"date_to\": null, \"location\": null, \"camera\": \"Redmi\", \"semantic_query\": \"\"}}
User: \"red car\"
JSON: {{\"date_from\": null, \"date_to\": null, \"location\": null, \"camera\": null, \"semantic_query\": \"red car\"}}"
    );

    let payload = serde_json::json!({
        "model": model,
        "stream": false,
        "think": false,
        "keep_alive": "30m",
        "options": {
            "num_gpu": 99,
            "temperature": 0,
            "num_predict": 96
        },
        "format": {
            "type": "object",
            "properties": {
                "date_from": { "type": ["string", "null"] },
                "date_to": { "type": ["string", "null"] },
                "location": { "type": ["string", "null"] },
                "camera": { "type": ["string", "null"] },
                "semantic_query": { "type": "string" }
            },
            "required": ["date_from", "date_to", "location", "camera", "semantic_query"]
        },
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": query }
        ]
    });

    let agent = http_agent(10);
    let url = format!("{OLLAMA_BASE_URL}/api/chat");
    let resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(payload.to_string())
        .map_err(|e| anyhow!("Ollama filter extraction failed ({model}): {e}"))?;

    let body = resp
        .into_body()
        .read_to_string()
        .context("Failed to read Ollama response body")?;
    let chat: OllamaChatResponse =
        serde_json::from_str(&body).context("Invalid Ollama /api/chat JSON")?;

    let raw_content = chat.message.content.trim();
    let parsed: RawFilters = serde_json::from_str(raw_content)
        .with_context(|| format!("Gemma returned invalid JSON: {raw_content}"))?;

    let clean_opt = |o: Option<String>| -> Option<String> {
        o.map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"))
    };

    let mut filters = ExtractedFilters {
        date_from: clean_opt(parsed.date_from),
        date_to: clean_opt(parsed.date_to),
        location: clean_opt(parsed.location),
        camera: clean_opt(parsed.camera),
        semantic_query: parsed.semantic_query.trim().to_string(),
        llm_model: Some(model.to_string()),
    };

    sanitize_filters(&mut filters, query);
    Ok(filters)
}

/// Apply deterministic guardrails on top of LLM output so tiny models can never
/// hallucinate dates/locations/cameras or leave filter words inside `semantic_query`.
pub fn ground_filters_with_catalog(
    filters: &mut ExtractedFilters,
    query: &str,
    known_location_tokens: &[String],
) {
    let q_lower = query.to_ascii_lowercase();

    // 1. If Gemma missed a city/state/country that actually exists in the user's catalog,
    // match it deterministically by whole word.
    if filters.location.is_none() {
        let mut best: Option<&str> = None;
        for token in known_location_tokens {
            if token.len() < 3 {
                continue;
            }
            let t_lower = token.to_ascii_lowercase();
            if GENERIC_SCENE_WORDS.contains(&t_lower.as_str()) {
                continue;
            }
            if contains_whole_phrase(&q_lower, &t_lower) {
                match best {
                    None => best = Some(token.as_str()),
                    Some(prev) if token.len() > prev.len() => best = Some(token.as_str()),
                    _ => {}
                }
            }
        }
        if let Some(found) = best {
            filters.location = Some(found.to_string());
        }
    }

    // 2. If Gemma missed an explicit 4-digit year (1990..=2030), fill date_from/date_to.
    if filters.date_from.is_none() && filters.date_to.is_none()
        && let Some(year) = find_year_in_query(query)
    {
        filters.date_from = Some(format!("{year}-01-01"));
        filters.date_to = Some(format!("{year}-12-31"));
    }

    // 3. Re-clean semantic_query once grounded location/date are finalized.
    if filters.has_metadata_filters() {
        filters.semantic_query = strip_filter_words_from_semantic(query, filters);
    }
}

fn sanitize_filters(filters: &mut ExtractedFilters, query: &str) {
    let q_lower = query.to_ascii_lowercase();

    // Drop hallucinated dates when the query has no digits and no time-related words.
    let has_date_hint = query.chars().any(|c| c.is_ascii_digit())
        || [
            "today", "yesterday", "tomorrow", "week", "month", "year", "recent", "last",
            "this", "before", "after", "since", "between", "summer", "winter", "spring",
            "autumn", "fall", "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
            "oct", "nov", "dec",
        ]
        .iter()
        .any(|w| contains_whole_phrase(&q_lower, w));

    if !has_date_hint {
        filters.date_from = None;
        filters.date_to = None;
    } else {
        // Complete single-year ranges when the small model sets only one bound.
        if let (Some(df), None) = (&filters.date_from, &filters.date_to)
            && df.len() == 4
            && df.chars().all(|c| c.is_ascii_digit())
        {
            filters.date_to = Some(format!("{df}-12-31"));
            filters.date_from = Some(format!("{df}-01-01"));
        } else if let (None, Some(dt)) = (&filters.date_from, &filters.date_to)
            && dt.len() >= 4
            && let Some(year) = find_year_in_query(query)
            && dt.starts_with(&year.to_string())
        {
            filters.date_from = Some(format!("{year}-01-01"));
            if dt.len() == 4 {
                filters.date_to = Some(format!("{year}-12-31"));
            }
        } else if let (Some(df), None) = (&filters.date_from, &filters.date_to)
            && df.starts_with(&find_year_in_query(query).map(|y| y.to_string()).unwrap_or_default())
            && df.ends_with("-01-01")
            && let Some(year) = find_year_in_query(query)
        {
            filters.date_to = Some(format!("{year}-12-31"));
        }
    }

    // Drop hallucinated location (must appear in query and not be a generic scene word).
    if let Some(loc) = filters.location.clone() {
        let loc_low = loc.to_ascii_lowercase();
        if !q_lower.contains(&loc_low) || GENERIC_SCENE_WORDS.contains(&loc_low.as_str()) {
            filters.location = None;
        }
    }

    // Drop hallucinated camera (must appear in query).
    if let Some(cam) = filters.camera.clone() {
        let cam_low = cam.to_ascii_lowercase();
        if !q_lower.contains(&cam_low) {
            filters.camera = None;
        }
    }

    // Clean semantic_query if metadata filters were extracted.
    if filters.has_metadata_filters() {
        filters.semantic_query = strip_filter_words_from_semantic(query, filters);
    } else if filters.semantic_query.trim().is_empty() {
        filters.semantic_query = query.trim().to_string();
    }
}

fn strip_filter_words_from_semantic(query: &str, filters: &ExtractedFilters) -> String {
    let mut skip_phrases: Vec<String> = Vec::new();
    if let Some(loc) = &filters.location {
        for part in loc.split(|c: char| !c.is_alphanumeric()) {
            if !part.is_empty() {
                skip_phrases.push(part.to_ascii_lowercase());
            }
        }
    }
    if let Some(cam) = &filters.camera {
        for part in cam.split(|c: char| !c.is_alphanumeric()) {
            if !part.is_empty() {
                skip_phrases.push(part.to_ascii_lowercase());
            }
        }
    }

    let kept: Vec<&str> = query
        .split_whitespace()
        .filter(|tok| {
            let clean = tok.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase();
            if clean.is_empty() {
                return false;
            }
            if FILLER_WORDS.contains(&clean.as_str()) {
                return false;
            }
            if skip_phrases.contains(&clean) {
                return false;
            }
            if clean.len() == 4
                && let Ok(y) = clean.parse::<u32>()
                && (1990..=2035).contains(&y)
            {
                return false;
            }
            true
        })
        .collect();
    kept.join(" ")
}

fn find_year_in_query(query: &str) -> Option<u32> {
    for tok in query.split(|c: char| !c.is_ascii_digit()) {
        if tok.len() == 4
            && let Ok(y) = tok.parse::<u32>()
            && (1990..=2035).contains(&y)
        {
            return Some(y);
        }
    }
    None
}

fn contains_whole_phrase(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        let after_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        if before_ok && after_ok {
            return true;
        }
        start = abs + needle.len();
    }
    false
}
