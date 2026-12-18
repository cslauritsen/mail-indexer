//! Embedding providers: Voyage AI (hosted API) and Ollama (local server).

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::time::Duration;

/// Voyage tunes vectors differently for stored documents and for search queries.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Document,
    Query,
}

#[derive(Clone)]
pub struct EmbedConfig {
    /// "voyage" or "ollama"
    pub provider: String,
    pub url: String,
    pub model: String,
    pub dim: usize,
    /// Only used by the voyage provider. Read from the environment, never from flags.
    pub api_key: String,
    /// Maximum number of texts per request.
    pub batch: usize,
}

impl EmbedConfig {
    /// Identifies the vector space. Vectors with different fingerprints must never be mixed.
    pub fn fingerprint(&self) -> String {
        format!("{}:{}:{}", self.provider, self.model, self.dim)
    }
}

/// Embeds the given texts. The result has one vector per input, in the same order.
#[tracing::instrument(skip_all, fields(provider = %cfg.provider, model = %cfg.model, inputs = inputs.len()))]
pub fn embed(cfg: &EmbedConfig, inputs: &[String], kind: Kind) -> Result<Vec<Vec<f32>>> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let vectors = match cfg.provider.as_str() {
        "voyage" => {
            if cfg.api_key.is_empty() {
                bail!("VOYAGE_API_KEY is not set");
            }
            let input_type = match kind {
                Kind::Document => "document",
                Kind::Query => "query",
            };
            let body = serde_json::json!({
                "input": inputs,
                "model": cfg.model,
                "input_type": input_type,
                "output_dimension": cfg.dim,
            });
            let resp = post_json(&cfg.url, Some(cfg.api_key.as_str()), &body)?;
            parse_voyage(&resp, inputs.len())?
        }
        "ollama" => {
            let body = serde_json::json!({ "model": cfg.model, "input": inputs });
            let resp = post_json(&cfg.url, None, &body)?;
            parse_ollama(&resp, inputs.len())?
        }
        other => bail!("unknown embedding provider '{other}' (use voyage or ollama)"),
    };
    for v in &vectors {
        if v.len() != cfg.dim {
            bail!(
                "embedding has {} dimensions, expected {} (check EMBED_DIM and the model)",
                v.len(),
                cfg.dim
            );
        }
    }
    Ok(vectors)
}

pub fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// An HTTP error status from an API, kept so that callers can report the code alone.
#[derive(Debug)]
pub struct HttpStatus(pub u16);

impl std::fmt::Display for HttpStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HTTP status {}", self.0)
    }
}

impl std::error::Error for HttpStatus {}

/// How patient a request is.
pub struct Retry {
    /// Per attempt.
    pub timeout: Duration,
    /// Attempts in all, on rate limits (429) and server errors.
    pub status_attempts: u32,
    /// Attempts in all, on network failures.
    pub network_attempts: u32,
    /// Longest wait between attempts.
    pub max_wait: Duration,
    /// Names the API in messages, e.g. "embedding".
    pub label: &'static str,
}

/// For indexing: long timeouts, many retries, honours Retry-After in full.
const EMBED_RETRY: Retry = Retry {
    timeout: Duration::from_secs(120),
    status_attempts: 8,
    network_attempts: 4,
    max_wait: Duration::MAX,
    label: "embedding",
};

/// POSTs JSON and retries on rate limits (429), server errors and network failures.
fn post_json(url: &str, bearer: Option<&str>, body: &Value) -> Result<Value> {
    post_json_with(url, bearer, body, &EMBED_RETRY)
}

/// POSTs JSON with the given retry policy. A failed status is an `HttpStatus` error
/// (with a short excerpt of the response as context).
pub fn post_json_with(
    url: &str,
    bearer: Option<&str>,
    body: &Value,
    retry: &Retry,
) -> Result<Value> {
    let label = retry.label;
    let mut attempt: u32 = 0;
    loop {
        attempt += 1;
        let mut req = ureq::post(url).timeout(retry.timeout);
        if let Some(key) = bearer {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        match req.send_json(body.clone()) {
            Ok(resp) => {
                return resp
                    .into_json::<Value>()
                    .with_context(|| format!("invalid JSON in the {label} response"));
            }
            Err(ureq::Error::Status(code, resp)) => {
                let retry_after = resp
                    .header("retry-after")
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .map(Duration::from_secs);
                let text = resp.into_string().unwrap_or_default();
                if (code == 429 || code >= 500) && attempt < retry.status_attempts {
                    let backoff = Duration::from_secs((2u64 << attempt.min(5)).min(60));
                    let wait = retry_after.unwrap_or(backoff).min(retry.max_wait);
                    tracing::warn!(
                        code,
                        attempt,
                        wait_ms = wait.as_millis() as u64,
                        "{label} API error, retrying"
                    );
                    std::thread::sleep(wait);
                    continue;
                }
                let short: String = text.chars().take(300).collect();
                return Err(anyhow::Error::new(HttpStatus(code))
                    .context(format!("{label} API error {code}: {short}")));
            }
            Err(e) => {
                if attempt < retry.network_attempts {
                    let wait = Duration::from_secs(2u64 << attempt).min(retry.max_wait);
                    std::thread::sleep(wait);
                    continue;
                }
                return Err(anyhow::Error::new(e).context(format!("{label} request failed")));
            }
        }
    }
}

fn to_f32(v: &Value) -> Result<Vec<f32>> {
    let arr = v
        .as_array()
        .ok_or_else(|| anyhow!("bad embedding format"))?;
    Ok(arr
        .iter()
        .map(|x| x.as_f64().unwrap_or(0.0) as f32)
        .collect())
}

/// Voyage: {"data": [{"index": 0, "embedding": [...]}, ...]}
fn parse_voyage(resp: &Value, n: usize) -> Result<Vec<Vec<f32>>> {
    let data = resp["data"]
        .as_array()
        .ok_or_else(|| anyhow!("no 'data' field in the Voyage response"))?;
    let mut out: Vec<Option<Vec<f32>>> = vec![None; n];
    for item in data {
        let idx = item["index"]
            .as_u64()
            .ok_or_else(|| anyhow!("missing 'index' in the Voyage response"))?
            as usize;
        if idx >= n {
            bail!("unexpected embedding index {idx}");
        }
        out[idx] = Some(to_f32(&item["embedding"])?);
    }
    out.into_iter()
        .collect::<Option<Vec<Vec<f32>>>>()
        .ok_or_else(|| anyhow!("the Voyage response is missing some embeddings"))
}

/// Ollama: {"embeddings": [[...], ...]}
fn parse_ollama(resp: &Value, n: usize) -> Result<Vec<Vec<f32>>> {
    let arr = resp["embeddings"]
        .as_array()
        .ok_or_else(|| anyhow!("no 'embeddings' field in the response"))?;
    if arr.len() != n {
        bail!("got {} embeddings for {} inputs", arr.len(), n);
    }
    arr.iter().map(to_f32).collect()
}
