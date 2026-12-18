//! Voyage reranker: reads the query with each candidate text and scores the pair.
//!
//! Request: POST {"query", "documents", "model", "top_k"} with a bearer key.
//! Response: {"data": [{"index", "relevance_score"}, ...]}, most relevant first.

use crate::embed::{self, Retry};
use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::time::Duration;

pub const DEFAULT_URL: &str = "https://api.voyageai.com/v1/rerank";
/// Candidates sent per search, unless RERANK_TOP says otherwise.
pub const DEFAULT_TOP: usize = 30;

/// A search is interactive: a short timeout and at most one retry, then the search goes on
/// without the reranker.
const RERANK_RETRY: Retry = Retry {
    timeout: Duration::from_secs(8),
    status_attempts: 2,
    network_attempts: 2,
    max_wait: Duration::from_millis(500),
    label: "rerank",
};

#[derive(Clone, Debug)]
pub struct RerankConfig {
    pub url: String,
    pub model: String,
    pub api_key: String,
    /// Candidates sent per search.
    pub top: usize,
}

impl RerankConfig {
    /// The reranker is on only with a model and a Voyage key; otherwise None.
    pub fn new(model: &str, url: &str, top: usize, api_key: &str) -> Option<Self> {
        if model.trim().is_empty() || api_key.is_empty() || top == 0 {
            return None;
        }
        Some(RerankConfig {
            url: if url.trim().is_empty() {
                DEFAULT_URL.to_string()
            } else {
                url.trim().to_string()
            },
            model: model.trim().to_string(),
            api_key: api_key.to_string(),
            top,
        })
    }

    /// From RERANK_MODEL, RERANK_URL, RERANK_TOP and VOYAGE_API_KEY.
    pub fn from_env() -> Result<Option<Self>> {
        let var = |k: &str| std::env::var(k).unwrap_or_default();
        let top = match var("RERANK_TOP").trim() {
            "" => DEFAULT_TOP,
            v => v
                .parse()
                .map_err(|_| anyhow!("RERANK_TOP must be a number"))?,
        };
        Ok(Self::new(
            &var("RERANK_MODEL"),
            &var("RERANK_URL"),
            top,
            &var("VOYAGE_API_KEY"),
        ))
    }
}

/// Scores each document against the query. Returns (document index, relevance score),
/// most relevant first.
#[tracing::instrument(name = "rerank", skip_all, fields(model = %cfg.model, candidates = documents.len()))]
pub fn rerank(cfg: &RerankConfig, query: &str, documents: &[String]) -> Result<Vec<(usize, f64)>> {
    if documents.is_empty() {
        return Ok(Vec::new());
    }
    let body = serde_json::json!({
        "query": query,
        "documents": documents,
        "model": cfg.model,
        "top_k": documents.len(),
    });
    let resp = embed::post_json_with(&cfg.url, Some(cfg.api_key.as_str()), &body, &RERANK_RETRY)?;
    parse_response(&resp, documents.len())
}

fn parse_response(resp: &Value, n: usize) -> Result<Vec<(usize, f64)>> {
    let data = resp["data"]
        .as_array()
        .ok_or_else(|| anyhow!("no 'data' field in the rerank response"))?;
    let mut out = Vec::with_capacity(data.len());
    let mut seen = vec![false; n];
    for item in data {
        let idx = item["index"]
            .as_u64()
            .ok_or_else(|| anyhow!("missing 'index' in the rerank response"))?
            as usize;
        let score = item["relevance_score"]
            .as_f64()
            .ok_or_else(|| anyhow!("missing 'relevance_score' in the rerank response"))?;
        if idx >= n || seen[idx] {
            bail!("unexpected document index {idx} in the rerank response");
        }
        seen[idx] = true;
        out.push((idx, score));
    }
    // Do not rely on the response order.
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_a_model_or_a_key() {
        assert!(RerankConfig::new("", "", 30, "key").is_none());
        assert!(RerankConfig::new("  ", "", 30, "key").is_none());
        assert!(RerankConfig::new("rerank-2.5", "", 30, "").is_none());
        let c = RerankConfig::new("rerank-2.5", "", 30, "key").unwrap();
        assert_eq!(c.url, DEFAULT_URL);
        assert_eq!(c.top, 30);
    }

    #[test]
    fn parses_and_sorts_scores() {
        let resp = serde_json::json!({"data": [
            {"index": 1, "relevance_score": 0.2},
            {"index": 0, "relevance_score": 0.9},
        ]});
        assert_eq!(parse_response(&resp, 2).unwrap(), vec![(0, 0.9), (1, 0.2)]);
        let bad = serde_json::json!({"data": [{"index": 5, "relevance_score": 0.2}]});
        assert!(parse_response(&bad, 2).is_err());
        assert!(parse_response(&serde_json::json!({}), 2).is_err());
    }
}
