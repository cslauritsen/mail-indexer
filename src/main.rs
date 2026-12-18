//! mail-indexer: index a Dovecot Maildir into SQLite (FTS5 + sqlite-vec), search it, and serve
//! a small web application on top of it.
//!
//! Commands:
//!   mail-indexer index [--force]            scan the Maildir, add/move/remove messages
//!   mail-indexer search "<text>" [filters]  hybrid (semantic + full-text) search
//!   mail-indexer status [--json]            can the index be searched with these settings?
//!   mail-indexer show <id-prefix>           print one message
//!   mail-indexer serve                      web application with Google sign-in
//!   mail-indexer reset --yes                forget everything (needed when changing embeddings)
//!
//! Settings (flag or environment variable):
//!   --maildir / MAILDIR        root of the Maildir (required for index, show and serve)
//!   --db      / DB             SQLite file (default: mail-index.db)
//!   --skip    / SKIP_FOLDERS   comma-separated folders to ignore, e.g. .Junk,.Trash
//!   EMBED_PROVIDER             voyage (default when VOYAGE_API_KEY is set) or ollama
//!   VOYAGE_API_KEY             API key for Voyage AI (environment only)
//!   EMBED_URL, EMBED_MODEL     defaults: Voyage API and voyage-4, or local Ollama and bge-m3
//!   EMBED_DIM                  vector size (default 1024); must match the model
//!   EMBED_BATCH                texts per embedding request (default 64)
//! Search filters: --from YYYY-MM-DD  --to YYYY-MM-DD  --sender TEXT  --folder .Name  --limit N
//! --min-score F (0 to 1) drops weaker hits; MAX_DIST sets the vector distance cutoff.
//! RERANK_MODEL (with VOYAGE_API_KEY) turns on the Voyage reranker; RERANK_URL, RERANK_TOP.
//! (dates may also be "YYYY-MM-DD HH:MM:SS", UTC). --json prints machine-readable results.
//! Web settings are documented in the README (BASE_URL, GOOGLE_CLIENT_ID, ...).

mod auth;
mod cf_access;
mod embed;
mod nl;
mod rerank;
mod search;
mod telemetry;
#[cfg(test)]
mod testutil;
mod text;
mod web;

use anyhow::{anyhow, bail, Context, Result};
use embed::{EmbedConfig, Kind};
use mail_parser::MessageParser;
use rusqlite::{ffi::sqlite3_auto_extension, params, Connection, OpenFlags, OptionalExtension};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::{env, fs, time::Duration};

const SCHEMA: &str = include_str!("../schema.sql");
const MAX_CHUNKS: usize = 8; // per message, to bound embedding cost
const CHUNK_CHARS: usize = 1200;
/// `index` refuses to forget more than this share of the index in one run (unless --force):
/// a renamed Maildir or lost permissions look exactly like mass deletion.
const MAX_REMOVE_PERCENT: usize = 20;
/// Below this many removals the guard stays quiet, so small indexes are not blocked.
const MIN_REMOVE_GUARD: usize = 10;

struct Config {
    maildir: PathBuf,
    db: PathBuf,
    embed: EmbedConfig,
    skip: Vec<String>,
}

struct Found {
    folder: String,
    name: String,
    path: PathBuf,
}

struct Parsed {
    id: String,
    message_id: Option<String>,
    in_reply_to: Option<String>,
    refs: Option<String>,
    date: i64,
    from_addr: String,
    from_name: String,
    to: String,
    subject: String,
    snippet: String,
    has_attach: bool,
    body: String,
}

// ---------------------------------------------------------------- database

static VEC_INIT: Once = Once::new();

/// Registers sqlite-vec for every connection opened after this point.
fn register_vec() {
    VEC_INIT.call_once(|| unsafe {
        sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

/// Opens the database with sqlite-vec loaded. Does not touch the schema.
fn open_conn(db: &Path) -> Result<Connection> {
    register_vec();
    let conn = Connection::open(db).context("cannot open database")?;
    conn.busy_timeout(Duration::from_secs(10))?;
    conn.execute_batch("PRAGMA foreign_keys = ON;")?;
    Ok(conn)
}

/// Opens an existing database read-only, for commands that only search or report.
/// Never creates the file or the schema.
fn open_conn_ro(db: &Path) -> Result<Connection> {
    register_vec();
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("cannot open database {} read-only", db.display()))?;
    conn.busy_timeout(Duration::from_secs(10))?;
    Ok(conn)
}

/// Opens the database and makes sure the schema exists.
fn open_db(cfg: &Config) -> Result<Connection> {
    let conn = open_conn(&cfg.db)?;
    conn.execute_batch(&SCHEMA.replace("{DIM}", &cfg.embed.dim.to_string()))?;
    Ok(conn)
}

fn stored_fingerprint(conn: &Connection) -> Result<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'embed_fingerprint'",
            [],
            |r| r.get(0),
        )
        .optional()?)
}

fn message_count(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0))?)
}

/// Decides, without writing anything, whether the index may be used with these settings.
/// Returns Ok(true) when no fingerprint is stored yet and the current one should be recorded.
fn verify_fingerprint(stored: Option<&str>, messages: i64, cfg: &EmbedConfig) -> Result<bool> {
    let fp = cfg.fingerprint();
    match stored {
        Some(s) if s == fp => Ok(false),
        Some(s) => bail!(
            "the index was built with embeddings '{s}' but the current settings are '{fp}'; \
             run 'mail-indexer reset --yes' and then 'index' to rebuild it"
        ),
        None => {
            // Indexes created before this check always used the local bge-m3 model.
            if messages > 0 && !(cfg.provider == "ollama" && cfg.model == "bge-m3") {
                bail!(
                    "the existing index predates the embedding check and was built with ollama/bge-m3; \
                     run 'mail-indexer reset --yes' and then 'index' to rebuild it with '{fp}'"
                );
            }
            Ok(true)
        }
    }
}

/// Refuses to mix vectors from different embedding models or sizes, and records the
/// fingerprint the first time.
fn check_fingerprint(conn: &Connection, cfg: &EmbedConfig) -> Result<()> {
    let stored = stored_fingerprint(conn)?;
    let n = message_count(conn)?;
    if verify_fingerprint(stored.as_deref(), n, cfg)? {
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('embed_fingerprint', ?1)",
            params![cfg.fingerprint()],
        )?;
    }
    Ok(())
}

/// Read-only variant of `check_fingerprint`, for search and status.
fn check_fingerprint_ro(conn: &Connection, cfg: &EmbedConfig) -> Result<()> {
    let stored = stored_fingerprint(conn)?;
    verify_fingerprint(stored.as_deref(), message_count(conn)?, cfg)?;
    Ok(())
}

// ---------------------------------------------------------------- Maildir scan

/// Lists every message file. The root itself is "INBOX"; Maildir++ subfolders
/// are directories starting with '.' that contain cur/.
fn scan(root: &Path, skip: &[String]) -> Result<Vec<Found>> {
    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    if root.join("cur").is_dir() {
        dirs.push(("INBOX".to_string(), root.to_path_buf()));
    }
    for entry in fs::read_dir(root).context("cannot read maildir root")? {
        let entry = entry?;
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.starts_with('.') && entry.path().join("cur").is_dir() && !skip.contains(&fname) {
            dirs.push((fname, entry.path()));
        }
    }
    let mut out = Vec::new();
    for (folder, dir) in dirs {
        for sub in ["cur", "new"] {
            let rd = match fs::read_dir(dir.join(sub)) {
                Ok(rd) => rd,
                Err(e) => {
                    tracing::warn!(folder = %folder, sub, "cannot read directory: {e}");
                    continue;
                }
            };
            for f in rd.flatten() {
                let fname = f.file_name().to_string_lossy().to_string();
                if fname.starts_with('.') {
                    continue;
                }
                let name = fname.split(':').next().unwrap_or(&fname).to_string();
                out.push(Found {
                    folder: folder.clone(),
                    name,
                    path: f.path(),
                });
            }
        }
    }
    Ok(out)
}

/// Finds the current file for a stored (folder, unique name) pair.
fn locate(root: &Path, folder: &str, name: &str) -> Option<PathBuf> {
    let dir = if folder == "INBOX" {
        root.to_path_buf()
    } else {
        root.join(folder)
    };
    for sub in ["cur", "new"] {
        if let Ok(rd) = fs::read_dir(dir.join(sub)) {
            for f in rd.flatten() {
                let fname = f.file_name().to_string_lossy().to_string();
                if fname.split(':').next() == Some(name) {
                    return Some(f.path());
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------- parsing

fn sha_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn clean_ids(s: &str) -> String {
    s.replace(['<', '>'], "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_file(path: &Path) -> Result<Parsed> {
    let bytes = fs::read(path)?;
    let msg = MessageParser::default()
        .parse(&bytes)
        .ok_or_else(|| anyhow!("unparseable message"))?;

    let message_id = msg
        .message_id()
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty());
    let in_reply_to = msg
        .header_raw("In-Reply-To")
        .map(clean_ids)
        .filter(|s| !s.is_empty());
    let refs = msg
        .header_raw("References")
        .map(clean_ids)
        .filter(|s| !s.is_empty());
    let to = msg
        .header_raw("To")
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default();

    let (from_name, from_addr) = msg
        .from()
        .and_then(|a| a.first())
        .map(|a| {
            (
                a.name.as_deref().unwrap_or("").to_string(),
                a.address.as_deref().unwrap_or("").to_string(),
            )
        })
        .unwrap_or_default();

    let mtime = fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let date = msg.date().map(|d| d.to_timestamp()).unwrap_or(mtime);

    let subject = msg.subject().unwrap_or("").to_string();
    let body = match msg.body_text(0) {
        Some(t) => t.to_string(),
        None => msg
            .body_html(0)
            .map(|h| text::strip_html(&h))
            .unwrap_or_default(),
    };
    // Invisible padding (preheaders) and odd spaces go before the snippet and the chunks.
    let body = text::clean_text(&body);
    let snippet: String = clean_body(&body)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(200)
        .collect();

    let id = match &message_id {
        Some(m) => sha_hex(m.as_bytes()),
        None => sha_hex(&bytes),
    };

    Ok(Parsed {
        id,
        message_id,
        in_reply_to,
        refs,
        date,
        from_addr,
        from_name,
        to,
        subject,
        snippet,
        has_attach: msg.attachment_count() > 0,
        body,
    })
}

// ---------------------------------------------------------------- chunking

/// Drops quoted replies and the signature to keep the index relevant.
fn clean_body(body: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    for l in body.lines() {
        let t = l.trim_end();
        if t == "--" {
            break; // signature delimiter ("-- ")
        }
        if t.trim_start().starts_with('>') {
            continue; // quoted text
        }
        lines.push(t);
    }
    lines.join("\n")
}

fn split_long(s: &str, max: usize) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    chars
        .chunks(max)
        .map(|c| c.iter().collect::<String>())
        .collect()
}

/// Groups paragraphs into chunks of about CHUNK_CHARS characters.
fn make_chunks(text: &str) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let paragraphs = text
        .split("\n\n")
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|p| !p.is_empty());
    for para in paragraphs {
        for piece in split_long(&para, CHUNK_CHARS) {
            if !cur.is_empty() && cur.chars().count() + piece.chars().count() + 1 > CHUNK_CHARS {
                chunks.push(std::mem::take(&mut cur));
                if chunks.len() >= MAX_CHUNKS {
                    return chunks;
                }
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(&piece);
        }
    }
    if !cur.is_empty() && chunks.len() < MAX_CHUNKS {
        chunks.push(cur);
    }
    chunks
}

// ---------------------------------------------------------------- index

/// A new message that has been parsed and chunked but not yet embedded or stored.
struct Prepared {
    parsed: Parsed,
    folder: String,
    name: String,
    chunks: Vec<String>,
    /// Texts to embed, one per chunk (headers + chunk).
    inputs: Vec<String>,
}

enum Prep {
    /// Already indexed; only its location was updated.
    Moved,
    /// Same message already waiting in the current batch.
    Duplicate,
    New(Box<Prepared>),
}

fn prepare(conn: &Connection, f: &Found, pending_ids: &HashSet<String>) -> Result<Prep> {
    let p = parse_file(&f.path)?;

    // Same message already indexed (moved to another folder, or a copy): update location.
    let exists = conn
        .query_row(
            "SELECT 1 FROM messages WHERE id = ?1",
            params![p.id],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if exists {
        conn.execute(
            "UPDATE messages SET folder = ?1, maildir_name = ?2 WHERE id = ?3",
            params![f.folder, f.name, p.id],
        )?;
        return Ok(Prep::Moved);
    }
    if pending_ids.contains(&p.id) {
        return Ok(Prep::Duplicate);
    }

    let mut chunks = make_chunks(&clean_body(&p.body));
    if chunks.is_empty() {
        let fallback = if p.subject.is_empty() {
            "(empty message)".to_string()
        } else {
            p.subject.clone()
        };
        chunks.push(fallback);
    }
    // The embedded text carries the headers, so "from the treasurer" can match.
    let inputs: Vec<String> = chunks
        .iter()
        .map(|c| {
            format!(
                "Subject: {}\nFrom: {} <{}>\n\n{}",
                p.subject, p.from_name, p.from_addr, c
            )
        })
        .collect();
    Ok(Prep::New(Box::new(Prepared {
        parsed: p,
        folder: f.folder.clone(),
        name: f.name.clone(),
        chunks,
        inputs,
    })))
}

fn store(conn: &mut Connection, prep: &Prepared, vecs: &[Vec<f32>]) -> Result<()> {
    let p = &prep.parsed;
    let tx = conn.transaction()?;
    tx.execute(
        "INSERT INTO messages (id, message_id, in_reply_to, refs, folder, maildir_name, date_utc, \
         from_addr, from_name, to_addrs, subject, snippet, has_attach) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        params![
            p.id,
            p.message_id,
            p.in_reply_to,
            p.refs,
            prep.folder,
            prep.name,
            p.date,
            p.from_addr,
            p.from_name,
            p.to,
            p.subject,
            p.snippet,
            p.has_attach as i64
        ],
    )?;
    for (i, (c, v)) in prep.chunks.iter().zip(vecs.iter()).enumerate() {
        tx.execute(
            "INSERT INTO chunks (msg_id, chunk_no, text) VALUES (?1, ?2, ?3)",
            params![p.id, i as i64, c],
        )?;
        let cid = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO chunks_fts (rowid, text, subject, sender) VALUES (?1, ?2, ?3, ?4)",
            params![
                cid,
                c,
                p.subject,
                format!("{} {}", p.from_name, p.from_addr)
            ],
        )?;
        tx.execute(
            "INSERT INTO chunk_vectors (rowid, embedding) VALUES (?1, ?2)",
            params![cid, embed::to_blob(v)],
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// Embeds all waiting messages together (few requests, friendly to API rate limits),
/// then stores them. Returns how many messages were stored.
fn flush(conn: &mut Connection, cfg: &Config, batch: &mut Vec<Prepared>) -> Result<usize> {
    if batch.is_empty() {
        return Ok(0);
    }
    let all_inputs: Vec<String> = batch
        .iter()
        .flat_map(|p| p.inputs.iter().cloned())
        .collect();
    let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(all_inputs.len());
    for part in all_inputs.chunks(cfg.embed.batch.max(1)) {
        vecs.extend(embed::embed(&cfg.embed, part, Kind::Document)?);
    }
    let mut it = vecs.into_iter();
    let mut stored = 0;
    for prep in batch.drain(..) {
        let mine: Vec<Vec<f32>> = it.by_ref().take(prep.inputs.len()).collect();
        store(conn, &prep, &mine)?;
        stored += 1;
    }
    Ok(stored)
}

/// True when removing `gone` of `total` indexed messages looks like a mistake, not housekeeping.
fn removal_blocked(gone: usize, total: usize) -> bool {
    gone >= MIN_REMOVE_GUARD && gone * 100 > total * MAX_REMOVE_PERCENT
}

#[tracing::instrument(skip_all)]
fn cmd_index(cfg: &Config, force: bool) -> Result<()> {
    let mut conn = open_db(cfg)?;
    check_fingerprint(&conn, &cfg.embed)?;
    let found = scan(&cfg.maildir, &cfg.skip)?;
    let on_disk: HashSet<(String, String)> = found
        .iter()
        .map(|f| (f.folder.clone(), f.name.clone()))
        .collect();

    let mut known: HashSet<(String, String)> = HashSet::new();
    {
        let mut st = conn.prepare("SELECT folder, maildir_name FROM messages")?;
        let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        for r in rows {
            known.insert(r?);
        }
    }

    let (mut added, mut moved, mut dups, mut failed) = (0usize, 0usize, 0usize, 0usize);
    let mut batch: Vec<Prepared> = Vec::new();
    let mut pending_ids: HashSet<String> = HashSet::new();
    let mut pending_inputs = 0usize;
    for f in found
        .iter()
        .filter(|f| !known.contains(&(f.folder.clone(), f.name.clone())))
    {
        match prepare(&conn, f, &pending_ids) {
            Ok(Prep::Moved) => moved += 1,
            Ok(Prep::Duplicate) => dups += 1,
            Ok(Prep::New(p)) => {
                pending_ids.insert(p.parsed.id.clone());
                pending_inputs += p.inputs.len();
                batch.push(*p);
                if pending_inputs >= cfg.embed.batch {
                    added += flush(&mut conn, cfg, &mut batch)
                        .context("embedding or storing failed; run 'index' again to resume")?;
                    pending_ids.clear();
                    pending_inputs = 0;
                    tracing::info!(added, "indexed messages so far");
                }
            }
            Err(e) => {
                failed += 1;
                tracing::warn!(path = %f.path.display(), "skipped message: {e:#}");
            }
        }
    }
    added += flush(&mut conn, cfg, &mut batch)
        .context("embedding or storing failed; run 'index' again to resume")?;

    // Remove messages whose file is gone (after moves were applied above).
    let gone: Vec<String> = {
        let mut st = conn.prepare("SELECT id, folder, maildir_name FROM messages")?;
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut v = Vec::new();
        for r in rows {
            let (id, folder, name) = r?;
            if !on_disk.contains(&(folder, name)) {
                v.push(id);
            }
        }
        v
    };
    let total: usize =
        conn.query_row("SELECT COUNT(*) FROM messages", [], |r| r.get::<_, i64>(0))? as usize;
    if !force && removal_blocked(gone.len(), total) {
        tracing::error!(
            gone = gone.len(),
            total,
            "refusing to remove {} of {} indexed messages (more than {MAX_REMOVE_PERCENT}%)",
            gone.len(),
            total
        );
        bail!(
            "{} of {total} indexed messages are no longer on disk (more than {MAX_REMOVE_PERCENT}%). \
             Is MAILDIR correct and readable? Nothing was removed; run 'index --force' if this is intended",
            gone.len()
        );
    }
    for id in &gone {
        let tx = conn.transaction()?;
        // Delete chunks explicitly so the trigger cleans FTS and vectors.
        tx.execute("DELETE FROM chunks WHERE msg_id = ?1", params![id])?;
        tx.execute("DELETE FROM messages WHERE id = ?1", params![id])?;
        tx.commit()?;
    }

    println!(
        "added {added}, moved {moved}, duplicates {dups}, removed {}, failed {failed}",
        gone.len()
    );
    Ok(())
}

fn cmd_reset(cfg: &Config) -> Result<()> {
    let mut conn = open_db(cfg)?;
    let tx = conn.transaction()?;
    // Chunks first, so the trigger empties the FTS and vector tables too.
    tx.execute("DELETE FROM chunks", [])?;
    tx.execute("DELETE FROM messages", [])?;
    tx.execute("DELETE FROM meta WHERE key = 'embed_fingerprint'", [])?;
    tx.commit()?;
    println!("index emptied; run 'index' to rebuild it");
    Ok(())
}

// ---------------------------------------------------------------- search and show

#[tracing::instrument(skip_all)]
fn cmd_search(
    cfg: &Config,
    query: &str,
    filters: &search::Filters,
    limit: usize,
    opts: &search::Options,
    json: bool,
) -> Result<()> {
    // Searching never writes, so it also works where the database is read-only.
    let conn = open_conn_ro(&cfg.db)?;
    check_fingerprint_ro(&conn, &cfg.embed)?;
    let results = search::search(&conn, &cfg.embed, query, filters, limit, opts)?;
    print!("{}", search_output(&cfg.embed, &results, json));
    Ok(())
}

/// What `search` prints: JSON for programs, or numbered lines for people.
fn search_output(cfg: &EmbedConfig, results: &search::Results, json: bool) -> String {
    if json {
        return format!("{}\n", hits_json(cfg, results));
    }
    if results.hits.is_empty() {
        return "no results\n".to_string();
    }
    let mut out = String::new();
    for (i, h) in results.hits.iter().enumerate() {
        out.push_str(&format!(
            "{}. [{}] {}  {} <{}>  ({})  score {:.2}\n",
            i + 1,
            &h.id[..h.id.len().min(12)],
            h.date,
            h.from_name,
            h.from_addr,
            h.folder,
            h.score
        ));
        out.push_str(&format!("   {}\n", h.subject));
        out.push_str(&format!("   {}\n", h.snippet));
    }
    out
}

fn round_to(x: f64, decimals: i32) -> f64 {
    let f = 10f64.powi(decimals);
    (x * f).round() / f
}

/// Machine-readable search results, for other programs such as the Maildir MCP server.
/// Dates are RFC 3339 in UTC. `folder` and `maildir_name` locate the file in the Maildir.
/// This is a contract: fields may be added, never renamed or removed.
fn hits_json(cfg: &EmbedConfig, results: &search::Results) -> serde_json::Value {
    let hits: Vec<serde_json::Value> = results
        .hits
        .iter()
        .map(|h| {
            let mut v = serde_json::json!({
                "id": h.id,
                "folder": h.folder,
                "maildir_name": h.maildir_name,
                "date": format!("{}Z", h.date.replacen(' ', "T", 1)),
                "from_name": h.from_name,
                "from_addr": h.from_addr,
                "subject": h.subject,
                "snippet": h.snippet,
                "score": round_to(h.score, 3),
            });
            if let Some(d) = h.distance {
                v["distance"] = serde_json::json!(round_to(d, 4));
            }
            v
        })
        .collect();
    serde_json::json!({
        "fingerprint": cfg.fingerprint(),
        "scorer": results.scorer.name(),
        "hits": hits,
    })
}

/// Reports whether the index can be searched with the current settings, without calling
/// the embedding API. Fails (non-zero exit) when it cannot.
fn cmd_status(cfg: &Config, json: bool) -> Result<()> {
    let conn = open_conn_ro(&cfg.db)?;
    let stored = stored_fingerprint(&conn)?;
    let messages = message_count(&conn)?;
    let last_indexed: Option<String> = conn.query_row(
        "SELECT strftime('%Y-%m-%dT%H:%M:%SZ', MAX(indexed_at), 'unixepoch') FROM messages",
        [],
        |r| r.get(0),
    )?;
    let check = verify_fingerprint(stored.as_deref(), messages, &cfg.embed);
    if json {
        println!(
            "{}",
            serde_json::json!({
                "ok": check.is_ok(),
                "error": check.as_ref().err().map(|e| e.to_string()),
                "fingerprint": cfg.embed.fingerprint(),
                "stored_fingerprint": stored,
                "messages": messages,
                "last_indexed": last_indexed,
            })
        );
    } else {
        println!("Database:     {}", cfg.db.display());
        println!("Messages:     {messages}");
        println!(
            "Last indexed: {}",
            last_indexed.as_deref().unwrap_or("never")
        );
        println!(
            "Embeddings:   {} (index: {})",
            cfg.embed.fingerprint(),
            stored.as_deref().unwrap_or("none")
        );
    }
    check.map(|_| ())
}

/// A message found by id, with its file parsed.
struct MessageView {
    path: PathBuf,
    folder: String,
    message_id: Option<String>,
    date: String,
    parsed: Parsed,
}

/// Finds a message by the start of its id (hex only) and reads it from the Maildir.
fn lookup_message(conn: &Connection, maildir: &Path, id_prefix: &str) -> Result<MessageView> {
    if id_prefix.len() < 4 || !id_prefix.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("invalid message id");
    }
    let row = conn
        .query_row(
            "SELECT folder, maildir_name, message_id, datetime(date_utc, 'unixepoch') \
             FROM messages WHERE id LIKE ?1 || '%'",
            params![id_prefix],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, String>(3)?,
                ))
            },
        )
        .optional()?;
    let (folder, name, message_id, date) = row.ok_or_else(|| anyhow!("no message with that id"))?;
    let path = locate(maildir, &folder, &name)
        .ok_or_else(|| anyhow!("file not found on disk; run 'index' to refresh"))?;
    let parsed = parse_file(&path)?;
    Ok(MessageView {
        path,
        folder,
        message_id,
        date,
        parsed,
    })
}

fn cmd_show(cfg: &Config, id_prefix: &str) -> Result<()> {
    let conn = open_db(cfg)?;
    let v = lookup_message(&conn, &cfg.maildir, id_prefix)?;
    let p = &v.parsed;
    println!("File:    {}", v.path.display());
    println!("Folder:  {}", v.folder);
    println!("Date:    {} UTC", v.date);
    println!("From:    {} <{}>", p.from_name, p.from_addr);
    println!("To:      {}", p.to);
    println!("Subject: {}", p.subject);
    if let Some(m) = &v.message_id {
        println!("Link:    mid:{m}");
    }
    println!("\n{}", p.body);
    Ok(())
}

// ---------------------------------------------------------------- main

fn usage() {
    eprintln!(
        "usage:\n  mail-indexer index [--force] [--maildir DIR] [--db FILE] [--skip .Junk,.Trash]\n  \
         mail-indexer search \"text\" [--from YYYY-MM-DD] [--to YYYY-MM-DD] [--sender TEXT] [--folder .Name] [--limit N] [--min-score 0..1] [--json]\n  \
         mail-indexer status [--json]\n  \
         mail-indexer show <id-prefix> [--maildir DIR]\n  \
         mail-indexer serve [--maildir DIR] [--db FILE]\n  \
         mail-indexer reset --yes [--db FILE]"
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else {
        usage();
        return Ok(());
    };

    let _ = dotenvy::dotenv().ok();
    // Flushes pending traces when main returns.
    let _telemetry = telemetry::init();
    let mut opts: HashMap<String, String> = HashMap::new();
    let mut pos: Vec<String> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        // "--" ends the options: everything after it is text, even if it starts with "--".
        // Programs that pass untrusted search text (such as the MCP server) rely on this.
        if args[i] == "--" {
            pos.extend(args[i + 1..].iter().cloned());
            break;
        }
        if let Some(k) = args[i].strip_prefix("--") {
            if k == "yes" || k == "force" || k == "json" {
                opts.insert(k.to_string(), "1".to_string());
                i += 1;
                continue;
            }
            let v = args
                .get(i + 1)
                .cloned()
                .ok_or_else(|| anyhow!("--{k} needs a value"))?;
            opts.insert(k.to_string(), v);
            i += 2;
        } else {
            pos.push(args[i].clone());
            i += 1;
        }
    }

    let get = |flag: &str, var: &str, default: &str| -> String {
        opts.get(flag)
            .cloned()
            .or_else(|| env::var(var).ok())
            .unwrap_or_else(|| default.to_string())
    };

    // Secrets come from the environment only, never from flags.
    let api_key = env::var("VOYAGE_API_KEY").unwrap_or_default();
    let default_provider = if api_key.is_empty() {
        "ollama"
    } else {
        "voyage"
    };
    let provider = get("embed-provider", "EMBED_PROVIDER", default_provider);
    let (default_url, default_model) = match provider.as_str() {
        "voyage" => ("https://api.voyageai.com/v1/embeddings", "voyage-4"),
        "ollama" => ("http://localhost:11434/api/embed", "bge-m3"),
        other => bail!("unknown EMBED_PROVIDER '{other}' (use voyage or ollama)"),
    };
    let embed_cfg = EmbedConfig {
        url: get("embed-url", "EMBED_URL", default_url),
        model: get("embed-model", "EMBED_MODEL", default_model),
        dim: get("embed-dim", "EMBED_DIM", "1024")
            .parse()
            .context("EMBED_DIM must be a number")?,
        batch: get("embed-batch", "EMBED_BATCH", "64")
            .parse()
            .context("EMBED_BATCH must be a number")?,
        provider,
        api_key,
    };
    let cfg = Config {
        maildir: PathBuf::from(get("maildir", "MAILDIR", "")),
        db: PathBuf::from(get("db", "DB", "mail-index.db")),
        embed: embed_cfg,
        skip: get("skip", "SKIP_FOLDERS", "")
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
    };
    let need_maildir = || -> Result<()> {
        if cfg.maildir.as_os_str().is_empty() {
            bail!("set --maildir or MAILDIR");
        }
        Ok(())
    };

    match cmd.as_str() {
        "index" => {
            need_maildir()?;
            cmd_index(&cfg, opts.contains_key("force"))
        }
        "search" => {
            if pos.is_empty() {
                bail!("usage: search \"text\"");
            }
            let limit = opts
                .get("limit")
                .map(|s| s.parse::<usize>())
                .transpose()
                .context("--limit must be a number")?
                .unwrap_or(10);
            let filters = search::Filters {
                from: opts.get("from").cloned(),
                to: opts.get("to").cloned(),
                sender: opts.get("sender").cloned(),
                folder: opts.get("folder").cloned(),
            };
            let mut search_opts = search::Options::from_env()?;
            search_opts.min_score = opts
                .get("min-score")
                .map(|s| search::parse_min_score(s))
                .transpose()?;
            cmd_search(
                &cfg,
                &pos.join(" "),
                &filters,
                limit,
                &search_opts,
                opts.contains_key("json"),
            )
        }
        "status" => cmd_status(&cfg, opts.contains_key("json")),
        "show" => {
            need_maildir()?;
            let id = pos
                .first()
                .ok_or_else(|| anyhow!("usage: show <id-prefix>"))?;
            cmd_show(&cfg, id)
        }
        "serve" => {
            need_maildir()?;
            web::serve(cfg)
        }
        "reset" => {
            if !opts.contains_key("yes") {
                bail!("reset deletes the whole index; add --yes to confirm");
            }
            cmd_reset(&cfg)
        }
        _ => {
            usage();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removal_guard_blocks_mass_deletion_only() {
        assert!(!removal_blocked(0, 1000));
        assert!(!removal_blocked(200, 1000)); // exactly 20%
        assert!(removal_blocked(201, 1000));
        assert!(removal_blocked(1000, 1000)); // everything gone
        assert!(!removal_blocked(5, 10)); // small deletions never trip it
        assert!(removal_blocked(10, 20));
    }

    #[test]
    fn clean_body_drops_quotes_and_signature() {
        let body = "Hello\n> quoted line\nBye\n-- \nChad";
        assert_eq!(clean_body(body), "Hello\nBye");
    }

    #[test]
    fn make_chunks_groups_paragraphs_and_caps_the_count() {
        assert_eq!(make_chunks("one\n\ntwo"), vec!["one two".to_string()]);
        let long = "word ".repeat(10_000);
        assert!(make_chunks(&long).len() <= MAX_CHUNKS);
        assert!(make_chunks("").is_empty());
    }

    #[test]
    fn clean_ids_strips_angle_brackets() {
        assert_eq!(clean_ids("<a@x>  <b@y>"), "a@x b@y");
    }

    fn embed_cfg(provider: &str, model: &str, dim: usize, url: &str) -> EmbedConfig {
        EmbedConfig {
            provider: provider.into(),
            url: url.into(),
            model: model.into(),
            dim,
            api_key: String::new(),
            batch: 8,
        }
    }

    #[test]
    fn verify_fingerprint_accepts_only_the_same_vector_space() {
        let cfg = embed_cfg("voyage", "voyage-4", 1024, "");
        assert!(!verify_fingerprint(Some("voyage:voyage-4:1024"), 5, &cfg).unwrap());
        assert!(verify_fingerprint(Some("voyage:voyage-4:512"), 5, &cfg).is_err());
        // Nothing stored and nothing indexed: record it.
        assert!(verify_fingerprint(None, 0, &cfg).unwrap());
        // Nothing stored but messages present: only the legacy ollama/bge-m3 index is accepted.
        assert!(verify_fingerprint(None, 5, &cfg).is_err());
        let legacy = embed_cfg("ollama", "bge-m3", 1024, "");
        assert!(verify_fingerprint(None, 5, &legacy).unwrap());
    }

    #[test]
    fn hits_json_has_rfc3339_dates_and_maildir_location() {
        let cfg = embed_cfg("voyage", "voyage-4", 1024, "");
        let hit = search::Hit {
            id: "abc".into(),
            subject: "Invoice".into(),
            from_name: "Jim".into(),
            from_addr: "jim@example.com".into(),
            date: "2026-09-14 10:02:03".into(),
            folder: ".Church".into(),
            maildir_name: "1797220343.M1P2.host,S=10,W=12".into(),
            snippet: "Here is the invoice".into(),
            score: 0.98765,
            distance: Some(0.512345),
            chunk_id: 1,
        };
        let results = search::Results {
            hits: vec![hit],
            scorer: search::Scorer::Rrf,
        };
        let v = hits_json(&cfg, &results);
        assert_eq!(v["fingerprint"], "voyage:voyage-4:1024");
        assert_eq!(v["hits"][0]["date"], "2026-09-14T10:02:03Z");
        assert_eq!(v["hits"][0]["folder"], ".Church");
        assert_eq!(
            v["hits"][0]["maildir_name"],
            "1797220343.M1P2.host,S=10,W=12"
        );
        for field in [
            "id",
            "folder",
            "maildir_name",
            "date",
            "from_name",
            "from_addr",
            "subject",
            "snippet",
        ] {
            assert!(
                v["hits"][0][field].is_string(),
                "{field} must stay in the contract"
            );
        }
        assert_eq!(v["scorer"], "rrf");
        assert_eq!(v["hits"][0]["score"], 0.988);
        assert_eq!(v["hits"][0]["distance"], 0.5123);
    }

    #[test]
    fn empty_results_print_no_results_or_empty_hits() {
        let cfg = embed_cfg("voyage", "voyage-4", 1024, "");
        let empty = search::Results {
            hits: Vec::new(),
            scorer: search::Scorer::Rrf,
        };
        assert_eq!(search_output(&cfg, &empty, false), "no results\n");
        let v: serde_json::Value =
            serde_json::from_str(&search_output(&cfg, &empty, true)).unwrap();
        assert_eq!(v["hits"], serde_json::json!([]));
        assert_eq!(v["scorer"], "rrf");
    }

    /// Builds a tiny index, then searches it read-only through a fake Ollama server.
    #[test]
    fn read_only_search_filters_by_folder() {
        const DIM: usize = 4;
        // Fake Ollama: every query embeds to the same unit vector.
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}/api/embed", server.server_addr().to_ip().unwrap());
        std::thread::spawn(move || {
            for req in server.incoming_requests() {
                let body = r#"{"embeddings": [[1.0, 0.0, 0.0, 0.0]]}"#;
                let _ = req.respond(tiny_http::Response::from_string(body));
            }
        });
        let cfg = embed_cfg("ollama", "test-model", DIM, &url);

        let dir = env::temp_dir().join(format!("mail-indexer-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let db = dir.join("mail.db");
        let _ = fs::remove_file(&db);
        {
            let conn = open_conn(&db).unwrap();
            conn.execute_batch(&SCHEMA.replace("{DIM}", &DIM.to_string()))
                .unwrap();
            check_fingerprint(&conn, &cfg).unwrap();
            for (n, (folder, name, word)) in [
                ("INBOX", "111.M1.host", "septembre"),
                (".Church", "222.M2.host", "septembre"),
            ]
            .iter()
            .enumerate()
            {
                let id = format!("msg{n}");
                conn.execute(
                    "INSERT INTO messages (id, folder, maildir_name, date_utc, subject) \
                     VALUES (?1, ?2, ?3, 1789000000, 'Facture')",
                    params![id, folder, name],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO chunks (msg_id, chunk_no, text) VALUES (?1, 0, ?2)",
                    params![id, word],
                )
                .unwrap();
                let cid = conn.last_insert_rowid();
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, text, subject, sender) VALUES (?1, ?2, 'Facture', '')",
                    params![cid, word],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO chunk_vectors (rowid, embedding) VALUES (?1, ?2)",
                    params![cid, embed::to_blob(&[1.0, 0.0, 0.0, 0.0])],
                )
                .unwrap();
            }
        }

        let conn = open_conn_ro(&db).unwrap();
        check_fingerprint_ro(&conn, &cfg).unwrap();
        assert!(
            conn.execute("DELETE FROM messages", []).is_err(),
            "connection must be read-only"
        );

        let all = search::search(
            &conn,
            &cfg,
            "facture septembre",
            &Default::default(),
            10,
            &Default::default(),
        )
        .unwrap()
        .hits;
        assert_eq!(all.len(), 2);
        // Only stop words: no keyword terms, the meaning list still answers.
        assert!(search::fts_terms("where are the messages from").is_empty());
        let meaning_only = search::search(
            &conn,
            &cfg,
            "where are the messages from",
            &Default::default(),
            10,
            &Default::default(),
        )
        .unwrap()
        .hits;
        assert_eq!(meaning_only.len(), 2);

        let filters = search::Filters {
            folder: Some(".Church".into()),
            ..Default::default()
        };
        let church = search::search(
            &conn,
            &cfg,
            "facture septembre",
            &filters,
            10,
            &Default::default(),
        )
        .unwrap()
        .hits;
        assert_eq!(church.len(), 1);
        assert_eq!(church[0].folder, ".Church");
        assert_eq!(church[0].maildir_name, "222.M2.host");

        let other = embed_cfg("ollama", "other-model", DIM, &url);
        assert!(check_fingerprint_ro(&conn, &other).is_err());

        drop(conn);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_only_open_does_not_create_a_database() {
        let missing =
            env::temp_dir().join(format!("mail-indexer-missing-{}.db", std::process::id()));
        assert!(open_conn_ro(&missing).is_err());
        assert!(!missing.exists());
    }
}
