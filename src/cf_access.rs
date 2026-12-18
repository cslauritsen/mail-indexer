//! Cloudflare Access: checks the signed token Access adds to every request it lets through.
//!
//! Access puts a JWT in the `Cf-Access-Jwt-Assertion` header. Its RS256 signature is checked
//! against the team's public keys (`<team>/cdn-cgi/access/certs`), then the issuer, audience
//! (the Access application's AUD tag), expiry and not-before claims, and the email must be on
//! the allow list. A request that did not come through Access, such as one from another
//! process on the server, has no valid token and is refused.

use anyhow::{anyhow, bail, Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use ring::signature::{RsaPublicKeyComponents, RSA_PKCS1_2048_8192_SHA256};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const TOKEN_HEADER: &str = "Cf-Access-Jwt-Assertion";
/// Path, on the application's own hostname, that ends the Cloudflare Access session.
pub const LOGOUT_PATH: &str = "/cdn-cgi/access/logout";
const CERTS_PATH: &str = "/cdn-cgi/access/certs";
/// Keys are fetched again after this long, so a rotation is picked up even without an
/// unknown key id.
const KEYS_TTL_SECS: u64 = 3600;
/// A token signed with an unknown key id triggers a fetch at most this often.
const MIN_REFETCH_SECS: u64 = 30;
/// Allowed clock difference with Cloudflare for `exp` and `nbf`.
const LEEWAY_SECS: u64 = 60;

pub struct CfAccessConfig {
    /// `https://<team>.cloudflareaccess.com`: the expected `iss` claim.
    pub issuer: String,
    pub certs_url: String,
    /// The Access application's Application Audience (AUD) tag.
    pub aud: String,
    /// Lower-case email addresses that may use the application.
    pub allowed: Vec<String>,
}

impl CfAccessConfig {
    /// Builds the settings from the team domain, given as `team.cloudflareaccess.com` or
    /// `https://team.cloudflareaccess.com`.
    pub fn new(team_domain: &str, aud: &str, allowed: Vec<String>) -> Result<CfAccessConfig> {
        let d = team_domain.trim().trim_end_matches('/');
        let host = d.strip_prefix("https://").unwrap_or(d);
        if host.is_empty() || host.contains("://") || host.contains('/') {
            bail!("CF_ACCESS_TEAM_DOMAIN must look like team.cloudflareaccess.com");
        }
        let aud = aud.trim();
        if aud.is_empty() {
            bail!("CF_ACCESS_AUD must be set");
        }
        let issuer = format!("https://{host}");
        Ok(CfAccessConfig {
            certs_url: format!("{issuer}{CERTS_PATH}"),
            issuer,
            aud: aud.to_string(),
            allowed,
        })
    }
}

/// RSA public key as (modulus, exponent), big-endian.
type RsaKey = (Vec<u8>, Vec<u8>);

#[derive(Default)]
struct KeyCache {
    by_kid: HashMap<String, RsaKey>,
    fetched: u64,
    last_attempt: u64,
}

pub struct CfAccess {
    cfg: CfAccessConfig,
    keys: Mutex<KeyCache>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl CfAccess {
    pub fn new(cfg: CfAccessConfig) -> CfAccess {
        CfAccess {
            cfg,
            keys: Mutex::new(KeyCache::default()),
        }
    }

    pub fn issuer(&self) -> &str {
        &self.cfg.issuer
    }

    /// Fetches the signing keys now. Called at startup so a wrong team domain shows in the log
    /// right away; a failure is not fatal, the keys are fetched again on the first request.
    pub fn prefetch(&self) -> Result<usize> {
        lock(&self.keys).last_attempt = now();
        let keys = fetch_keys(&self.cfg.certs_url)?;
        let n = keys.len();
        self.store(keys);
        Ok(n)
    }

    fn store(&self, keys: HashMap<String, RsaKey>) {
        let mut cache = lock(&self.keys);
        cache.by_kid = keys;
        cache.fetched = now();
    }

    /// The key for `kid`, fetching the key set when it is stale or does not have that key.
    fn key(&self, kid: &str) -> Result<RsaKey> {
        let t = now();
        {
            let mut cache = lock(&self.keys);
            let fresh = t.saturating_sub(cache.fetched) < KEYS_TTL_SECS;
            if let Some(k) = cache.by_kid.get(kid) {
                if fresh || t.saturating_sub(cache.last_attempt) < MIN_REFETCH_SECS {
                    return Ok(k.clone());
                }
            } else if t.saturating_sub(cache.last_attempt) < MIN_REFETCH_SECS {
                bail!("unknown signing key '{kid}'");
            }
            cache.last_attempt = t;
        }
        // Fetched without holding the lock, so other requests are not held up by the network.
        match fetch_keys(&self.cfg.certs_url) {
            Ok(keys) => {
                let found = keys.get(kid).cloned();
                self.store(keys);
                found.ok_or_else(|| anyhow!("unknown signing key '{kid}'"))
            }
            Err(e) => {
                // Keep using a key we already had: Cloudflare keeps old keys valid for a while.
                if let Some(k) = lock(&self.keys).by_kid.get(kid) {
                    tracing::warn!("cannot refresh the Cloudflare Access keys: {e:#}");
                    return Ok(k.clone());
                }
                Err(e)
            }
        }
    }

    /// Checks a token and returns the lower-case email when the user may come in.
    pub fn verify(&self, token: &str) -> Result<String> {
        let (kid, signed, sig, claims) = split_token(token)?;
        let key = self.key(&kid)?;
        check_signature(&key, signed.as_bytes(), &sig)?;
        check_claims(&claims, &self.cfg, now())
    }
}

/// Downloads the key set and keeps the RSA keys, by key id.
fn fetch_keys(url: &str) -> Result<HashMap<String, RsaKey>> {
    let body: Value = ureq::get(url)
        .timeout(Duration::from_secs(10))
        .call()
        .with_context(|| format!("cannot fetch {url}"))?
        .into_json()
        .with_context(|| format!("invalid JSON from {url}"))?;
    parse_keys(&body)
}

fn parse_keys(body: &Value) -> Result<HashMap<String, RsaKey>> {
    let mut out = HashMap::new();
    for k in body["keys"].as_array().into_iter().flatten() {
        if k["kty"].as_str() != Some("RSA") {
            continue;
        }
        if let Some(alg) = k["alg"].as_str() {
            if alg != "RS256" {
                continue;
            }
        }
        let (Some(kid), Some(n), Some(e)) = (k["kid"].as_str(), k["n"].as_str(), k["e"].as_str())
        else {
            continue;
        };
        let n = URL_SAFE_NO_PAD.decode(n).context("bad modulus in a key")?;
        let e = URL_SAFE_NO_PAD.decode(e).context("bad exponent in a key")?;
        out.insert(kid.to_string(), (n, e));
    }
    if out.is_empty() {
        bail!("no RSA signing keys in the key set");
    }
    Ok(out)
}

/// Splits a JWT into (key id, signed part, signature, claims). Only RS256 is accepted.
fn split_token(token: &str) -> Result<(String, String, Vec<u8>, Value)> {
    let parts: Vec<&str> = token.trim().split('.').collect();
    let [header, payload, sig] = parts[..] else {
        bail!("malformed token");
    };
    let header: Value = serde_json::from_slice(
        &URL_SAFE_NO_PAD
            .decode(header)
            .context("bad base64 in the token header")?,
    )
    .context("bad JSON in the token header")?;
    if header["alg"].as_str() != Some("RS256") {
        bail!("unexpected token algorithm {}", header["alg"]);
    }
    let kid = header["kid"]
        .as_str()
        .ok_or_else(|| anyhow!("no key id in the token"))?
        .to_string();
    let claims: Value = serde_json::from_slice(
        &URL_SAFE_NO_PAD
            .decode(payload)
            .context("bad base64 in the token payload")?,
    )
    .context("bad JSON in the token payload")?;
    let sig = URL_SAFE_NO_PAD
        .decode(sig)
        .context("bad base64 in the token signature")?;
    Ok((kid, format!("{}.{}", parts[0], parts[1]), sig, claims))
}

fn check_signature(key: &RsaKey, signed: &[u8], sig: &[u8]) -> Result<()> {
    RsaPublicKeyComponents {
        n: &key.0,
        e: &key.1,
    }
    .verify(&RSA_PKCS1_2048_8192_SHA256, signed, sig)
    .map_err(|_| anyhow!("bad token signature"))
}

fn check_claims(claims: &Value, cfg: &CfAccessConfig, now_secs: u64) -> Result<String> {
    let iss = claims["iss"].as_str().unwrap_or("");
    if iss != cfg.issuer {
        bail!("unexpected issuer '{iss}'");
    }
    let aud_ok = match &claims["aud"] {
        Value::String(s) => *s == cfg.aud,
        Value::Array(a) => a.iter().any(|x| x.as_str() == Some(cfg.aud.as_str())),
        _ => false,
    };
    if !aud_ok {
        bail!("the token was issued for another application");
    }
    match claims["exp"].as_u64() {
        Some(exp) if exp + LEEWAY_SECS > now_secs => {}
        _ => bail!("the token has expired"),
    }
    if let Some(nbf) = claims["nbf"].as_u64() {
        if nbf > now_secs + LEEWAY_SECS {
            bail!("the token is not valid yet");
        }
    }
    let email = claims["email"]
        .as_str()
        .filter(|e| !e.is_empty())
        .ok_or_else(|| anyhow!("no email in the token (service token?)"))?
        .to_lowercase();
    if !cfg.allowed.contains(&email) {
        bail!("{email} is not on the allow list");
    }
    Ok(email)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::fake_server;
    use ring::rand::SystemRandom;
    use ring::signature::{RsaKeyPair, RSA_PKCS1_SHA256};

    // A throwaway 2048-bit RSA key (PKCS#1 DER), used only by these tests.
    const TEST_KEY: &[u8] = include_bytes!("testdata/cf_access_test_key.der");

    fn key_pair() -> RsaKeyPair {
        RsaKeyPair::from_der(TEST_KEY).unwrap()
    }

    fn jwk(kid: &str) -> Value {
        let pk = RsaPublicKeyComponents::<Vec<u8>>::from(key_pair().public());
        serde_json::json!({
            "kid": kid,
            "kty": "RSA",
            "alg": "RS256",
            "use": "sig",
            "n": URL_SAFE_NO_PAD.encode(&pk.n),
            "e": URL_SAFE_NO_PAD.encode(&pk.e),
        })
    }

    fn sign(header: &Value, claims: &Value) -> String {
        let signed = format!(
            "{}.{}",
            URL_SAFE_NO_PAD.encode(header.to_string()),
            URL_SAFE_NO_PAD.encode(claims.to_string())
        );
        let kp = key_pair();
        let mut sig = vec![0u8; kp.public().modulus_len()];
        kp.sign(
            &RSA_PKCS1_SHA256,
            &SystemRandom::new(),
            signed.as_bytes(),
            &mut sig,
        )
        .unwrap();
        format!("{signed}.{}", URL_SAFE_NO_PAD.encode(sig))
    }

    fn header() -> Value {
        serde_json::json!({ "alg": "RS256", "kid": "k1", "typ": "JWT" })
    }

    fn claims() -> Value {
        serde_json::json!({
            "iss": "https://team.cloudflareaccess.com",
            "aud": ["aud-1"],
            "exp": now() + 600,
            "iat": now(),
            "nbf": now(),
            "email": "Chad@Example.com",
            "type": "app",
        })
    }

    fn cfg(certs_url: &str) -> CfAccessConfig {
        let mut c = CfAccessConfig::new(
            "team.cloudflareaccess.com",
            "aud-1",
            vec!["chad@example.com".to_string()],
        )
        .unwrap();
        c.certs_url = certs_url.to_string();
        c
    }

    fn certs_server() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let body = serde_json::json!({ "keys": [jwk("k1")] }).to_string();
        let (base, seen) = fake_server(move |_| (200, body.clone()));
        (format!("{base}{CERTS_PATH}"), seen)
    }

    #[test]
    fn config_accepts_domain_or_url() {
        let a = CfAccessConfig::new("team.cloudflareaccess.com", "x", vec![]).unwrap();
        let b = CfAccessConfig::new("https://team.cloudflareaccess.com/", "x", vec![]).unwrap();
        assert_eq!(a.issuer, "https://team.cloudflareaccess.com");
        assert_eq!(b.issuer, a.issuer);
        assert_eq!(
            a.certs_url,
            "https://team.cloudflareaccess.com/cdn-cgi/access/certs"
        );
        assert!(CfAccessConfig::new("http://team.cloudflareaccess.com", "x", vec![]).is_err());
        assert!(CfAccessConfig::new("team.cloudflareaccess.com/x", "x", vec![]).is_err());
        assert!(CfAccessConfig::new("", "x", vec![]).is_err());
        assert!(CfAccessConfig::new("team.cloudflareaccess.com", " ", vec![]).is_err());
    }

    #[test]
    fn accepts_a_valid_token_and_fetches_keys_once() {
        let (url, seen) = certs_server();
        let cf = CfAccess::new(cfg(&url));
        let token = sign(&header(), &claims());
        assert_eq!(cf.verify(&token).unwrap(), "chad@example.com");
        assert_eq!(cf.verify(&token).unwrap(), "chad@example.com");
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn rejects_tampered_or_unsigned_tokens() {
        let (url, _) = certs_server();
        let cf = CfAccess::new(cfg(&url));
        let token = sign(&header(), &claims());

        // Claims swapped for another address, original signature kept.
        let mut other = claims();
        other["email"] = serde_json::json!("intruder@example.com");
        let parts: Vec<&str> = token.split('.').collect();
        let forged = format!(
            "{}.{}.{}",
            parts[0],
            URL_SAFE_NO_PAD.encode(other.to_string()),
            parts[2]
        );
        assert!(cf.verify(&forged).is_err());

        let none = format!(
            "{}.{}.",
            URL_SAFE_NO_PAD.encode(r#"{"alg":"none","kid":"k1"}"#),
            parts[1]
        );
        assert!(cf.verify(&none).is_err());
        let hs = serde_json::json!({ "alg": "HS256", "kid": "k1" });
        assert!(cf.verify(&sign(&hs, &claims())).is_err());
        assert!(cf.verify("not-a-token").is_err());
        assert!(cf.verify("").is_err());
    }

    #[test]
    fn unknown_key_id_is_refused_without_a_fetch_storm() {
        let (url, seen) = certs_server();
        let cf = CfAccess::new(cfg(&url));
        let mut h = header();
        h["kid"] = serde_json::json!("other");
        let token = sign(&h, &claims());
        assert!(cf.verify(&token).is_err());
        assert!(cf.verify(&token).is_err());
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn checks_issuer_audience_times_and_allow_list() {
        let c = cfg("unused");
        let t = now();
        assert!(check_claims(&claims(), &c, t).is_ok());

        let mut x = claims();
        x["iss"] = serde_json::json!("https://other.cloudflareaccess.com");
        assert!(check_claims(&x, &c, t).is_err());

        let mut x = claims();
        x["aud"] = serde_json::json!(["aud-2"]);
        assert!(check_claims(&x, &c, t).is_err());
        x["aud"] = serde_json::json!("aud-1");
        assert!(check_claims(&x, &c, t).is_ok());

        let mut x = claims();
        x["exp"] = serde_json::json!(t - LEEWAY_SECS - 1);
        assert!(check_claims(&x, &c, t).is_err());
        x.as_object_mut().unwrap().remove("exp");
        assert!(check_claims(&x, &c, t).is_err());

        let mut x = claims();
        x["nbf"] = serde_json::json!(t + LEEWAY_SECS + 10);
        assert!(check_claims(&x, &c, t).is_err());

        let mut x = claims();
        x["email"] = serde_json::json!("someone@example.com");
        assert!(check_claims(&x, &c, t).is_err());
        x.as_object_mut().unwrap().remove("email");
        assert!(check_claims(&x, &c, t).is_err());
    }

    #[test]
    fn parse_keys_skips_non_rsa_keys() {
        let body = serde_json::json!({ "keys": [
            { "kid": "ec", "kty": "EC", "crv": "P-256", "x": "AA", "y": "AA" },
            jwk("k1"),
        ]});
        let keys = parse_keys(&body).unwrap();
        assert_eq!(keys.len(), 1);
        assert!(keys.contains_key("k1"));
        assert!(parse_keys(&serde_json::json!({ "keys": [] })).is_err());
    }
}
