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

/// Use an on-device Google Gemma model (via local Ollama) to extract deterministic
/// metadata filters (date range, location, camera) and the remaining semantic query.
pub fn extract_filters_with_gemma(query: &str, model: &str) -> Result<ExtractedFilters> {
    let today = today_iso_date();
    let system_prompt = format!(
        "Extract photo search filters as JSON. Today: {today}. \
Keys: date_from (YYYY-MM-DD|null), date_to (YYYY-MM-DD|null), location (string|null), camera (string|null), semantic_query (string). \
Put visual subjects only in semantic_query (empty if filter-only query)."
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

    Ok(ExtractedFilters {
        date_from: clean_opt(parsed.date_from),
        date_to: clean_opt(parsed.date_to),
        location: clean_opt(parsed.location),
        camera: clean_opt(parsed.camera),
        semantic_query: parsed.semantic_query.trim().to_string(),
        llm_model: Some(model.to_string()),
    })
}
