//! Hybrid search: semantic (sqlite-vec) + full text (FTS5), merged with Reciprocal Rank Fusion.

use crate::embed::{self, EmbedConfig, HttpStatus, Kind};
use crate::rerank::{self, RerankConfig};
use anyhow::{anyhow, Result};
use rusqlite::{params, Connection, OptionalExtension, ToSql};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

/// Chunks fetched per list. Each list is then collapsed to one entry per message, so this
/// is larger than the number of messages it yields (a message has up to 8 chunks).
const KNN_K: usize = 200;
/// Reciprocal Rank Fusion constant: a list's rank r adds weight / (RRF_K + r).
const RRF_K: f64 = 60.0;
/// Weight of the meaning (vector) list in the fusion.
const VEC_WEIGHT: f64 = 1.0;
/// Weight of the keyword list when every search word matched: strong evidence.
const KW_WEIGHT_ALL: f64 = 1.0;
/// Weight of the keyword list when it had to fall back to "most" of the words.
const KW_WEIGHT_MOST: f64 = 0.5;
/// "Most" means at least this share of the words. Below it the keyword list is weak
/// evidence and is not used at all (the fallback stops before running such a query).
const KW_MOST_SHARE: f64 = 0.6;
/// Vector hits farther than this (L2 distance) are dropped; override with MAX_DIST.
/// Vectors are unit length, so cosine similarity = 1 - d²/2: 1.3 keeps everything down to
/// a similarity of about 0.15, which only removes clearly unrelated chunks. Calibrate it
/// on the real index (see the README).
pub const MAX_VEC_DIST: f64 = 1.3;

/// Optional filters. Dates are YYYY-MM-DD (or YYYY-MM-DD HH:MM:SS, UTC); `to` is exclusive.
#[derive(Default, Clone)]
pub struct Filters {
    pub from: Option<String>,
    pub to: Option<String>,
    pub sender: Option<String>,
    /// Exact folder as stored: 'INBOX' or a Maildir++ name such as '.Church'.
    pub folder: Option<String>,
}

pub struct Hit {
    pub id: String,
    pub subject: String,
    pub from_name: String,
    pub from_addr: String,
    /// "YYYY-MM-DD HH:MM:SS" in UTC
    pub date: String,
    pub folder: String,
    /// Maildir filename without the ':2,FLAGS' suffix.
    pub maildir_name: String,
    pub snippet: String,
    /// 0 to 1, higher is better. See `Results::scorer` for what it means.
    pub score: f64,
    /// L2 distance of the hit's best chunk to the query, when that chunk was in the
    /// meaning list. Comparable from one query to the next, unlike the RRF score.
    pub distance: Option<f64>,
    /// The message's best chunk (`chunks.id`): the meaning list's when the message was in
    /// both lists. Not part of the JSON.
    pub chunk_id: i64,
}

/// What the scores of a search mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scorer {
    /// Fused rank score divided by the best possible one (top of both lists). Says how a hit
    /// compares with the other hits of the same search, not how relevant it is.
    Rrf,
    /// The reranker's relevance score: read from the query and the text together, and
    /// comparable from one query to the next.
    Rerank,
}

impl Scorer {
    pub fn name(self) -> &'static str {
        match self {
            Scorer::Rrf => "rrf",
            Scorer::Rerank => "rerank",
        }
    }
}

pub struct Results {
    pub hits: Vec<Hit>,
    pub scorer: Scorer,
}

/// Search settings that are not filters.
#[derive(Clone, Debug)]
pub struct Options {
    /// Drop hits whose score is below this (0 to 1). None keeps every hit.
    pub min_score: Option<f64>,
    /// Drop vector hits farther than this.
    pub max_dist: f64,
    /// Reorder the best candidates with the reranker. None (the default) leaves it off.
    pub rerank: Option<RerankConfig>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            min_score: None,
            max_dist: MAX_VEC_DIST,
            rerank: None,
        }
    }
}

impl Options {
    /// Defaults, with `MAX_DIST` and the reranker settings from the environment.
    pub fn from_env() -> Result<Self> {
        let mut o = Options {
            rerank: RerankConfig::from_env()?,
            ..Default::default()
        };
        if let Ok(v) = std::env::var("MAX_DIST") {
            o.max_dist = v
                .trim()
                .parse()
                .ok()
                .filter(|d: &f64| *d > 0.0)
                .ok_or_else(|| anyhow!("MAX_DIST must be a positive number"))?;
        }
        Ok(o)
    }
}

/// Checks a --min-score value: a number from 0 to 1.
pub fn parse_min_score(s: &str) -> Result<f64> {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| anyhow!("--min-score must be a number from 0 to 1"))
}

/// Most search words sent to FTS5. With more, the longest are kept (long words are the rare ones).
const MAX_TERMS: usize = 8;

/// English function words and words people type at a search box. Lower case, diacritics
/// removed (see `fold`), sorted: checked with a binary search.
const STOP_EN: &[&str] = &[
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "also",
    "although",
    "among",
    "and",
    "another",
    "any",
    "anybody",
    "anyone",
    "anything",
    "are",
    "aren",
    "around",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "can",
    "cannot",
    "could",
    "couldn",
    "did",
    "didn",
    "does",
    "doesn",
    "doing",
    "don",
    "done",
    "down",
    "during",
    "each",
    "either",
    "else",
    "email",
    "emailed",
    "emails",
    "even",
    "ever",
    "every",
    "everyone",
    "everything",
    "few",
    "find",
    "for",
    "from",
    "get",
    "give",
    "got",
    "had",
    "hadn",
    "has",
    "hasn",
    "have",
    "haven",
    "having",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "however",
    "into",
    "isn",
    "its",
    "itself",
    "just",
    "know",
    "let",
    "list",
    "look",
    "looking",
    "mail",
    "mails",
    "may",
    "maybe",
    "message",
    "messages",
    "might",
    "mine",
    "more",
    "most",
    "much",
    "must",
    "myself",
    "neither",
    "nor",
    "not",
    "nothing",
    "now",
    "off",
    "once",
    "one",
    "ones",
    "only",
    "onto",
    "other",
    "others",
    "ought",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "please",
    "rather",
    "really",
    "same",
    "search",
    "sent",
    "shall",
    "she",
    "should",
    "shouldn",
    "show",
    "since",
    "some",
    "somebody",
    "someone",
    "something",
    "such",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "though",
    "through",
    "thus",
    "till",
    "too",
    "toward",
    "towards",
    "under",
    "until",
    "upon",
    "very",
    "want",
    "was",
    "wasn",
    "were",
    "weren",
    "what",
    "whatever",
    "when",
    "whenever",
    "where",
    "whereas",
    "wherever",
    "whether",
    "which",
    "while",
    "who",
    "whoever",
    "whom",
    "whose",
    "why",
    "will",
    "with",
    "within",
    "without",
    "won",
    "would",
    "wouldn",
    "yet",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
];

/// French function words and words people type at a search box, in the same form as `STOP_EN`.
const STOP_FR: &[&str] = &[
    "afficher",
    "affichez",
    "afin",
    "ainsi",
    "alors",
    "apres",
    "assez",
    "aucun",
    "aucune",
    "aupres",
    "auquel",
    "aura",
    "aurait",
    "aussi",
    "autre",
    "autres",
    "aux",
    "avaient",
    "avais",
    "avait",
    "avant",
    "avec",
    "avez",
    "aviez",
    "avions",
    "avoir",
    "avons",
    "ayant",
    "car",
    "ceci",
    "cela",
    "celle",
    "celles",
    "celui",
    "ces",
    "cet",
    "cette",
    "ceux",
    "chaque",
    "cherche",
    "chercher",
    "cherchez",
    "chez",
    "combien",
    "comme",
    "comment",
    "contre",
    "courriel",
    "courriels",
    "dans",
    "deja",
    "depuis",
    "des",
    "desquelles",
    "desquels",
    "doit",
    "donc",
    "dont",
    "duquel",
    "elle",
    "elles",
    "encore",
    "entre",
    "envoye",
    "envoyee",
    "envoyees",
    "envoyes",
    "est",
    "etaient",
    "etais",
    "etait",
    "etant",
    "etc",
    "ete",
    "etes",
    "etre",
    "eux",
    "faire",
    "fait",
    "font",
    "ici",
    "ils",
    "jusqu",
    "jusque",
    "laquelle",
    "lequel",
    "les",
    "lesquelles",
    "lesquels",
    "leur",
    "leurs",
    "lorsqu",
    "lorsque",
    "lui",
    "mail",
    "mails",
    "mais",
    "malgre",
    "meme",
    "memes",
    "mes",
    "message",
    "messages",
    "moi",
    "moins",
    "mon",
    "nos",
    "notre",
    "nous",
    "ont",
    "oui",
    "par",
    "parce",
    "parmi",
    "pas",
    "pendant",
    "peu",
    "peut",
    "peuvent",
    "plus",
    "pour",
    "pourquoi",
    "puis",
    "puisque",
    "quand",
    "que",
    "quel",
    "quelle",
    "quelles",
    "quelqu",
    "quelque",
    "quelques",
    "quels",
    "qui",
    "quoi",
    "rien",
    "sans",
    "sera",
    "serait",
    "seront",
    "ses",
    "soit",
    "sommes",
    "son",
    "sont",
    "sous",
    "suis",
    "sur",
    "tandis",
    "tant",
    "tel",
    "telle",
    "telles",
    "tels",
    "tes",
    "toi",
    "ton",
    "tous",
    "tout",
    "toute",
    "toutes",
    "tres",
    "trouve",
    "trouver",
    "trouvez",
    "une",
    "vers",
    "voici",
    "voila",
    "vos",
    "votre",
    "vous",
];

/// Lower case with the common Latin diacritics removed, like FTS5's
/// `unicode61 remove_diacritics 2` ("Été" and "ete" fold to the same word).
pub fn fold(s: &str) -> String {
    s.chars()
        .flat_map(char::to_lowercase)
        .map(|c| match c {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' => 'a',
            'ç' | 'ć' | 'č' => 'c',
            'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ę' | 'ě' => 'e',
            'ì' | 'í' | 'î' | 'ï' | 'ī' => 'i',
            'ñ' | 'ń' | 'ň' => 'n',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ø' => 'o',
            'ù' | 'ú' | 'û' | 'ü' | 'ū' | 'ů' => 'u',
            'ý' | 'ÿ' => 'y',
            'š' | 'ś' => 's',
            'ž' | 'ź' | 'ż' => 'z',
            'ř' => 'r',
            'ł' => 'l',
            other => other,
        })
        .collect()
}

/// True for English and French function words (compared without case or diacritics).
pub fn is_stop_word(word: &str) -> bool {
    let w = fold(word);
    STOP_EN.binary_search(&w.as_str()).is_ok() || STOP_FR.binary_search(&w.as_str()).is_ok()
}

/// Quoted search words: 3+ characters, not stop words, deduplicated. If more than
/// `MAX_TERMS` remain, the longest are kept (ties: earlier word first), in query order.
/// Empty when every word is a stop word; the search then uses the meaning list alone.
pub fn fts_terms(q: &str) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for t in q.split(|c: char| !c.is_alphanumeric()) {
        let t = t.to_lowercase();
        if t.chars().count() < 3 || is_stop_word(&t) {
            continue;
        }
        let f = fold(&t);
        if !seen.contains(&f) {
            seen.push(f);
            toks.push(t);
        }
    }
    if toks.len() > MAX_TERMS {
        let mut idx: Vec<usize> = (0..toks.len()).collect();
        // Stable sort: equal lengths keep query order.
        idx.sort_by_key(|&i| std::cmp::Reverse(toks[i].chars().count()));
        idx.truncate(MAX_TERMS);
        idx.sort_unstable();
        toks = idx.into_iter().map(|i| toks[i].clone()).collect();
    }
    toks.into_iter().map(|t| format!("\"{t}\"")).collect()
}

/// FTS5 query matching any `k` of the terms: (a AND b) OR (a AND c) OR ...
pub fn fts_any_k(terms: &[String], k: usize) -> String {
    fn rec(terms: &[String], k: usize, cur: &mut Vec<String>, out: &mut Vec<String>) {
        if cur.len() == k {
            out.push(format!("({})", cur.join(" AND ")));
            return;
        }
        for i in 0..terms.len() {
            if terms.len() - i < k - cur.len() {
                break;
            }
            cur.push(terms[i].clone());
            rec(&terms[i + 1..], k, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    rec(terms, k, &mut Vec::new(), &mut out);
    out.join(" OR ")
}

/// Fusion weight of a keyword list whose chunks matched `k` of the `n` search words, or
/// `None` when that match is too weak to use. A one-word query is a full match.
pub fn keyword_weight(k: usize, n: usize) -> Option<f64> {
    if n == 0 || k == 0 {
        None
    } else if k >= n {
        Some(KW_WEIGHT_ALL)
    } else if k as f64 / n as f64 >= KW_MOST_SHARE {
        Some(KW_WEIGHT_MOST)
    } else {
        None
    }
}

/// Weighted Reciprocal Rank Fusion. Each list is ranked best first; an id at rank r
/// (from 1) of a list with weight w gains w / (RRF_K + r). Returns ids by descending
/// score; ties keep the order in which the ids were first seen.
/// The best fused score possible: rank 1 of both lists at full weight. Scores are divided
/// by it, so 1.0 means "top of both lists" and about 0.5 "top of one list".
pub fn best_possible_score() -> f64 {
    (VEC_WEIGHT + KW_WEIGHT_ALL) / (RRF_K + 1.0)
}

pub fn fuse<K: Clone + Eq + std::hash::Hash>(lists: &[(&[K], f64)]) -> Vec<(K, f64)> {
    let mut pos: HashMap<K, usize> = HashMap::new();
    let mut out: Vec<(K, f64)> = Vec::new();
    for (ids, weight) in lists {
        for (rank, id) in ids.iter().enumerate() {
            let add = weight / (RRF_K + rank as f64 + 1.0);
            match pos.entry(id.clone()) {
                Entry::Occupied(e) => out[*e.get()].1 += add,
                Entry::Vacant(e) => {
                    e.insert(out.len());
                    out.push((id.clone(), add));
                }
            }
        }
    }
    // Stable sort, so equal scores keep first-seen order.
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Escapes LIKE wildcards so that user text is matched literally (use with ESCAPE '\').
pub fn escape_like(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c == '\\' || c == '%' || c == '_' {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// The filter condition on `messages m`, shared by the keyword query, the meaning query
/// and the final lookup so that they cannot drift apart. Every value is a bound parameter
/// (:from, :to, :sender, :folder); a NULL parameter disables its condition.
const FILTER_SQL: &str = "(:from IS NULL OR m.date_utc >= :from) \
     AND (:to IS NULL OR m.date_utc < :to) \
     AND (:sender IS NULL OR m.from_addr LIKE :sender ESCAPE '\\' OR m.from_name LIKE :sender ESCAPE '\\') \
     AND (:folder IS NULL OR m.folder = :folder)";

/// Filter values ready to bind to `FILTER_SQL`.
struct BoundFilters {
    /// Unix time, inclusive.
    from: Option<i64>,
    /// Unix time, exclusive.
    to: Option<i64>,
    /// LIKE pattern: case-insensitive substring of address or name, wildcards escaped.
    sender: Option<String>,
    /// Exact folder.
    folder: Option<String>,
}

impl BoundFilters {
    fn new(conn: &Connection, f: &Filters) -> Result<Self> {
        Ok(BoundFilters {
            from: f.from.as_deref().map(|s| date_to_ts(conn, s)).transpose()?,
            to: f.to.as_deref().map(|s| date_to_ts(conn, s)).transpose()?,
            sender: f.sender.as_deref().map(|s| format!("%{}%", escape_like(s))),
            folder: f.folder.clone(),
        })
    }

    fn is_empty(&self) -> bool {
        self.from.is_none() && self.to.is_none() && self.sender.is_none() && self.folder.is_none()
    }

    /// The four filter parameters followed by `extra`.
    fn params<'a>(&'a self, extra: &[(&'a str, &'a dyn ToSql)]) -> Vec<(&'a str, &'a dyn ToSql)> {
        let mut v: Vec<(&str, &dyn ToSql)> = vec![
            (":from", &self.from),
            (":to", &self.to),
            (":sender", &self.sender),
            (":folder", &self.folder),
        ];
        v.extend_from_slice(extra);
        v
    }
}

/// The meaning list: chunk ids nearest to `qvec`, nearest first, with their L2 distance.
/// With filters, the chunks that pass them are handed to the vec0 query as a
/// `rowid IN (...)` pre-filter, so the result is the nearest chunks among those (vec0
/// compares every candidate vector; it has no approximate index that could miss one).
fn vector_list(conn: &Connection, qvec: &[f32], f: &BoundFilters) -> Result<Vec<(i64, f64)>> {
    let blob = embed::to_blob(qvec);
    let rows = if f.is_empty() {
        let mut st = conn.prepare(&format!(
            "SELECT rowid, distance FROM chunk_vectors WHERE embedding MATCH ?1 AND k = {KNN_K} ORDER BY distance"
        ))?;
        let rows = st.query_map(params![blob], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        })?;
        rows.collect::<rusqlite::Result<_>>()?
    } else {
        let mut st = conn.prepare(&format!(
            "SELECT rowid, distance FROM chunk_vectors WHERE embedding MATCH :vec AND k = {KNN_K} \
             AND rowid IN (SELECT c.id FROM chunks c JOIN messages m ON m.id = c.msg_id WHERE {FILTER_SQL}) \
             ORDER BY distance"
        ))?;
        let rows = st.query_map(f.params(&[(":vec", &blob)]).as_slice(), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        })?;
        rows.collect::<rusqlite::Result<_>>()?
    };
    Ok(rows)
}

/// Message id of each chunk.
fn messages_of(conn: &Connection, chunk_ids: &[i64]) -> Result<HashMap<i64, String>> {
    let ids = serde_json::to_string(chunk_ids)?;
    let mut st = conn
        .prepare("SELECT id, msg_id FROM chunks WHERE id IN (SELECT value FROM json_each(?1))")?;
    let rows = st.query_map(params![ids], |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Collapses a ranked chunk list to one entry per message, keeping each message's
/// best-ranked chunk: (message id, chunk id), best first, with no gaps in the ranks.
pub fn collapse(chunks: &[i64], msg_of: &HashMap<i64, String>) -> Vec<(String, i64)> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = Vec::new();
    for c in chunks {
        if let Some(m) = msg_of.get(c) {
            if seen.insert(m.as_str()) {
                out.push((m.clone(), *c));
            }
        }
    }
    out
}

/// The keyword list for one FTS5 query, best BM25 first, among chunks passing the filters.
fn keyword_list(conn: &Connection, fts_query: &str, f: &BoundFilters) -> Result<Vec<i64>> {
    if f.is_empty() {
        let mut st = conn.prepare(&format!(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?1 \
             ORDER BY bm25(chunks_fts) LIMIT {KNN_K}"
        ))?;
        let rows = st.query_map(params![fts_query], |r| r.get::<_, i64>(0))?;
        return Ok(rows.collect::<rusqlite::Result<_>>()?);
    }
    let mut st = conn.prepare(&format!(
        "SELECT chunks_fts.rowid FROM chunks_fts \
         JOIN chunks c ON c.id = chunks_fts.rowid \
         JOIN messages m ON m.id = c.msg_id \
         WHERE chunks_fts MATCH :q AND {FILTER_SQL} \
         ORDER BY bm25(chunks_fts) LIMIT {KNN_K}"
    ))?;
    let rows = st.query_map(f.params(&[(":q", &fts_query)]).as_slice(), |r| {
        r.get::<_, i64>(0)
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn date_to_ts(conn: &Connection, s: &str) -> Result<i64> {
    conn.query_row(
        "SELECT CAST(strftime('%s', ?1) AS INTEGER)",
        params![s],
        |r| r.get::<_, Option<i64>>(0),
    )?
    .ok_or_else(|| anyhow!("invalid date '{s}', use YYYY-MM-DD"))
}

#[tracing::instrument(skip_all, fields(query_len = query.chars().count(), limit))]
pub fn search(
    conn: &Connection,
    cfg: &EmbedConfig,
    query: &str,
    filters: &Filters,
    limit: usize,
    opts: &Options,
) -> Result<Results> {
    let bound = BoundFilters::new(conn, filters)?;

    // 1. Semantic ranking, among the chunks that pass the filters.
    let qvec = embed::embed(cfg, &[query.to_string()], Kind::Query)?.remove(0);
    let mut vec_ids: Vec<i64> = Vec::new();
    let mut dist_of: HashMap<i64, f64> = HashMap::new();
    let max_dist = opts.max_dist;
    let debug = std::env::var("SEARCH_DEBUG").is_ok();
    for (n, (id, dist)) in vector_list(conn, &qvec, &bound)?.into_iter().enumerate() {
        if debug && n < 30 {
            tracing::debug!(rank = n, chunk = id, dist, "vector hit");
        }
        if dist <= max_dist {
            vec_ids.push(id);
            dist_of.insert(id, dist);
        }
    }

    // 2. Full-text ranking, among the chunks that pass the filters.
    let mut fts_ids: Vec<i64> = Vec::new();
    let mut fts_weight = 0.0;
    // Prefer chunks with every word; step down while "most" of the words still match
    // (see keyword_weight), but never to a single word for a multi-word query.
    let terms = fts_terms(query);
    let n = terms.len();
    let min_k = n.min(2);
    for k in (min_k..=n).rev() {
        let Some(weight) = keyword_weight(k, n) else {
            break;
        };
        fts_ids = keyword_list(conn, &fts_any_k(&terms, k), &bound)?;
        if !fts_ids.is_empty() {
            fts_weight = weight;
            if debug {
                tracing::debug!(matched = k, terms = n, weight, "keyword level");
            }
            break;
        }
    }

    // 3. One entry per message: its best chunk in each list. Long mails no longer get a
    // try per chunk, and a message liked by both lists through different chunks adds up.
    let all_ids: Vec<i64> = vec_ids.iter().chain(fts_ids.iter()).copied().collect();
    let msg_of = messages_of(conn, &all_ids)?;
    let vec_msgs = collapse(&vec_ids, &msg_of);
    let mut fts_msgs = collapse(&fts_ids, &msg_of);
    // The message's best chunk: the meaning list's when it is in both.
    let mut best_chunk: HashMap<String, i64> = HashMap::new();
    for (m, c) in fts_msgs.iter().chain(vec_msgs.iter()) {
        best_chunk.insert(m.clone(), *c);
    }
    // The keyword list's chunk holds the search words, which makes the better snippet.
    let kw_chunk: HashMap<String, i64> = fts_msgs.iter().cloned().collect();
    // A message found by keywords alone has no distance to vouch for it: keep it only when
    // every search word matched (such as an invoice number), not on a partial match.
    if fts_weight < KW_WEIGHT_ALL {
        let in_vec: HashSet<&String> = vec_msgs.iter().map(|x| &x.0).collect();
        fts_msgs.retain(|(m, _)| in_vec.contains(m));
    }

    // 4. Weighted Reciprocal Rank Fusion, by message.
    let vec_list: Vec<String> = vec_msgs.iter().map(|x| x.0.clone()).collect();
    let fts_list: Vec<String> = fts_msgs.iter().map(|x| x.0.clone()).collect();
    let ranked = fuse(&[(&vec_list, VEC_WEIGHT), (&fts_list, fts_weight)]);
    if debug {
        for (n, (m, score)) in ranked.iter().take(30).enumerate() {
            tracing::debug!(rank = n, chunk = best_chunk[m], score, "fused hit");
        }
    }

    // 5. Look up each message. The filter clause stays as a safety net; both lists
    // already respect it.
    let mut st = conn.prepare(&format!(
        "SELECT m.id, m.subject, m.from_name, m.from_addr, datetime(m.date_utc, 'unixepoch'), \
                m.folder, m.snippet, m.maildir_name \
         FROM messages m WHERE m.id = :msg AND {FILTER_SQL}"
    ))?;
    let mut hits: Vec<Hit> = Vec::new();
    let best = best_possible_score();
    // With the reranker on, it gets the best `top` candidates and --min-score applies to
    // its score instead.
    let wanted = match &opts.rerank {
        Some(rc) => rc.top,
        None => limit,
    };
    for (msg, fused) in ranked {
        let score = (fused / best).clamp(0.0, 1.0);
        if opts.rerank.is_none() && opts.min_score.is_some_and(|m| score < m) {
            break; // descending order: every later hit is lower
        }
        let chunk_id = best_chunk[&msg];
        let row = st
            .query_row(bound.params(&[(":msg", &msg)]).as_slice(), |r| {
                Ok(Hit {
                    id: r.get::<_, String>(0)?,
                    subject: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                    from_name: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                    from_addr: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                    date: r.get::<_, String>(4)?,
                    folder: r.get::<_, String>(5)?,
                    snippet: r.get::<_, Option<String>>(6)?.unwrap_or_default(),
                    maildir_name: r.get::<_, String>(7)?,
                    score,
                    distance: dist_of.get(&chunk_id).copied(),
                    chunk_id,
                })
            })
            .optional()?;
        let Some(hit) = row else { continue };
        hits.push(hit);
        if hits.len() >= wanted {
            break;
        }
    }

    // 6. Optional reranking. It fails open: any error gives the fused order.
    let mut scorer = Scorer::Rrf;
    if let Some(rc) = &opts.rerank {
        match rerank_hits(conn, rc, query, hits) {
            Ok(reranked) => {
                hits = reranked;
                scorer = Scorer::Rerank;
            }
            Err((e, fused)) => {
                let code = e.downcast_ref::<HttpStatus>().map(|s| s.0);
                // Status code only: the error text could echo mail content.
                tracing::warn!(code, "reranker failed, keeping the fused order");
                hits = fused;
            }
        }
        if let Some(m) = opts.min_score {
            hits.retain(|h| h.score >= m);
        }
        hits.truncate(limit);
    }
    // 7. Snippets from the matching chunk.
    let words: Vec<String> = terms
        .iter()
        .map(|t| t.trim_matches('"').to_string())
        .collect();
    for h in &mut hits {
        h.snippet = snippet_for(conn, h, kw_chunk.get(&h.id).copied(), &words)?;
    }
    tracing::debug!(
        vector = vec_ids.len(),
        text = fts_ids.len(),
        hits = hits.len(),
        "search done"
    );
    Ok(Results { hits, scorer })
}

/// The snippet shown for a hit: a window of its chunk around the first search word. The
/// keyword list's chunk is used when it shows a word, else the hit's best chunk. Falls back
/// to the stored `messages.snippet` (cleaned) when the chunk text is empty.
fn snippet_for(
    conn: &Connection,
    h: &Hit,
    kw_chunk: Option<i64>,
    words: &[String],
) -> Result<String> {
    let chunk_text = |id: i64| -> Result<String> {
        Ok(conn
            .query_row("SELECT text FROM chunks WHERE id = ?1", params![id], |r| {
                r.get::<_, String>(0)
            })
            .optional()?
            .unwrap_or_default())
    };
    let best = chunk_text(h.chunk_id)?;
    let mut text = best.clone();
    if let Some(k) = kw_chunk.filter(|k| *k != h.chunk_id) {
        let kw = chunk_text(k)?;
        let shows = |t: &str| {
            let f = fold(t);
            words.iter().any(|w| f.contains(&fold(w)))
        };
        if shows(&kw) && !shows(&best) {
            text = kw;
        }
    }
    let snippet = crate::text::snippet_window(&text, words);
    if snippet.is_empty() {
        return Ok(crate::text::clean_line(&h.snippet));
    }
    Ok(snippet)
}

/// Reorders hits by the reranker's relevance score, which becomes their score. Each hit
/// is sent as the text that was embedded for its best chunk. On failure, returns the
/// error with the hits unchanged.
fn rerank_hits(
    conn: &Connection,
    rc: &RerankConfig,
    query: &str,
    hits: Vec<Hit>,
) -> std::result::Result<Vec<Hit>, (anyhow::Error, Vec<Hit>)> {
    if hits.is_empty() {
        return Ok(hits);
    }
    let docs: Result<Vec<String>> = hits
        .iter()
        .map(|h| {
            let text: String = conn.query_row(
                "SELECT text FROM chunks WHERE id = ?1",
                params![h.chunk_id],
                |r| r.get(0),
            )?;
            // Same shape as the indexed text (see `prepare` in main.rs).
            Ok(format!(
                "Subject: {}\nFrom: {} <{}>\n\n{}",
                h.subject, h.from_name, h.from_addr, text
            ))
        })
        .collect();
    let order = match docs.and_then(|d| rerank::rerank(rc, query, &d)) {
        Ok(o) => o,
        Err(e) => return Err((e, hits)),
    };
    let mut slots: Vec<Option<Hit>> = hits.into_iter().map(Some).collect();
    Ok(order
        .into_iter()
        .filter_map(|(i, score)| {
            slots[i].take().map(|mut h| {
                h.score = score.clamp(0.0, 1.0);
                h
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fts_terms_quotes_words_and_drops_short_ones() {
        assert_eq!(
            fts_terms("la facture de septembre"),
            vec!["\"facture\"", "\"septembre\""]
        );
        assert!(fts_terms("a b").is_empty());
    }

    #[test]
    fn fts_terms_strips_operators_and_dedupes() {
        assert_eq!(fts_terms("foo\" OR bar* Foo"), vec!["\"foo\"", "\"bar\""]);
    }

    #[test]
    fn stop_word_lists_are_sorted_and_folded() {
        for list in [STOP_EN, STOP_FR] {
            assert!(
                list.windows(2).all(|w| w[0] < w[1]),
                "list must be sorted and unique"
            );
            assert!(list.iter().all(|w| fold(w) == *w), "list must be folded");
        }
    }

    #[test]
    fn fts_terms_drops_english_and_french_stop_words() {
        assert_eq!(
            fts_terms("how are the invoices for the choir event"),
            vec!["\"invoices\"", "\"choir\"", "\"event\""]
        );
        assert_eq!(
            fts_terms("où sont les factures de la chorale"),
            vec!["\"factures\"", "\"chorale\""]
        );
        // Accented and unaccented spellings are both caught.
        assert!(is_stop_word("été") && is_stop_word("ete") && is_stop_word("DÉJÀ"));
        assert!(is_stop_word("Comment") && is_stop_word("quand") && is_stop_word("trouve"));
        assert!(!is_stop_word("facture") && !is_stop_word("chorale"));
    }

    #[test]
    fn fts_terms_of_only_stop_words_is_empty() {
        assert!(fts_terms("what are the messages from them").is_empty());
        assert!(fts_terms("où est le courriel de la").is_empty());
    }

    #[test]
    fn fts_terms_keeps_the_longest_eight_in_query_order() {
        let q = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilometre";
        // Ten content words: drop the two shortest (echo, golf), keep query order.
        assert_eq!(
            fts_terms(q),
            vec![
                "\"alpha\"",
                "\"bravo\"",
                "\"charlie\"",
                "\"delta\"",
                "\"foxtrot\"",
                "\"hotel\"",
                "\"juliet\"",
                "\"kilometre\""
            ]
        );
        // Ties keep the earlier word: nine 3-letter words, the last one goes.
        let t = fts_terms("aaa bbb ccc ddd eee fff ggg hhh iii");
        assert_eq!(t.len(), 8);
        assert_eq!(t[7], "\"hhh\"");
    }

    #[test]
    fn keyword_weight_follows_the_match_level() {
        assert_eq!(keyword_weight(2, 2), Some(1.0));
        assert_eq!(keyword_weight(1, 1), Some(1.0));
        assert_eq!(keyword_weight(4, 5), Some(0.5));
        assert_eq!(keyword_weight(3, 5), Some(0.5));
        assert_eq!(keyword_weight(2, 5), None);
        assert_eq!(keyword_weight(2, 6), None);
        assert_eq!(keyword_weight(0, 0), None);
    }

    #[test]
    fn fuse_adds_agreeing_lists() {
        // 2 is at rank 2 in both lists, 1 and 3 at rank 1 of one list only.
        let fused = fuse(&[(&[1, 2], 1.0), (&[3, 2], 1.0)]);
        assert_eq!(fused[0].0, 2);
        // Same rank in one list only: tie, first seen first.
        let fused = fuse(&[(&[1], 1.0), (&[3], 1.0)]);
        assert_eq!(fused.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(fused[0].1, fused[1].1);
    }

    #[test]
    fn fuse_weights_the_keyword_list() {
        let fused = fuse(&[(&[3], 0.5), (&[1], 1.0)]);
        assert_eq!(fused.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((fused[1].1 - 0.5 / 61.0).abs() < 1e-12);
        // A zero-weight list adds nothing and changes no order.
        let fused = fuse(&[(&[1, 2], 1.0), (&[2], 0.0)]);
        assert_eq!(fused.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
    }

    use crate::testutil::{at_angle, Msg, TestIndex};

    fn ids(hits: &[Hit]) -> Vec<String> {
        hits.iter().map(|h| h.id.clone()).collect()
    }

    #[test]
    fn weak_keyword_matches_are_dropped() {
        let ix = TestIndex::new(at_angle(0.0));
        // Five search words; no chunk holds more than two of them.
        let words = ["alpha", "bravo", "charlie", "delta", "echo"];
        for (i, pair) in [(0, 1), (2, 3), (1, 4), (3, 4)].iter().enumerate() {
            let text = format!("{} and {}", words[pair.0], words[pair.1]);
            // The farther in meaning, the more likely a keyword boost would reorder them.
            ix.add(&Msg::new(
                &format!("kw{i}"),
                vec![(text, at_angle(0.5 + i as f32 * 0.1))],
            ));
        }
        for i in 0..4 {
            ix.add(&Msg::new(
                &format!("m{i}"),
                vec![("nothing".into(), at_angle(0.45 + i as f32 * 0.1))],
            ));
        }
        let with_words = search(
            &ix.conn,
            &ix.cfg,
            "alpha bravo charlie delta echo",
            &Filters::default(),
            10,
            &Options::default(),
        )
        .unwrap()
        .hits;
        let meaning_only = search(
            &ix.conn,
            &ix.cfg,
            "what is this",
            &Filters::default(),
            10,
            &Options::default(),
        )
        .unwrap()
        .hits;
        assert_eq!(ids(&with_words), ids(&meaning_only));
        assert_eq!(with_words.len(), 8);
    }

    #[test]
    fn full_keyword_match_lifts_a_chunk() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new(
            "near",
            vec![("unrelated words".into(), at_angle(0.1))],
        ));
        ix.add(&Msg::new(
            "both",
            vec![("facture septembre".into(), at_angle(0.2))],
        ));
        let hits = search(
            &ix.conn,
            &ix.cfg,
            "facture septembre",
            &Filters::default(),
            10,
            &Options::default(),
        )
        .unwrap()
        .hits;
        assert_eq!(ids(&hits), vec!["both", "near"]);
    }

    fn run(ix: &TestIndex, q: &str, opts: &Options) -> Vec<Hit> {
        search(&ix.conn, &ix.cfg, q, &Filters::default(), 10, opts)
            .unwrap()
            .hits
    }

    #[test]
    fn scores_are_normalised_and_descending() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new(
            "top",
            vec![("facture septembre".into(), at_angle(0.0))],
        ));
        for i in 0..5 {
            ix.add(&Msg::new(
                &format!("m{i}"),
                vec![("autre".into(), at_angle(0.1 + i as f32 * 0.1))],
            ));
        }
        let r = search(
            &ix.conn,
            &ix.cfg,
            "facture septembre",
            &Filters::default(),
            10,
            &Options::default(),
        )
        .unwrap();
        assert_eq!(r.scorer, Scorer::Rrf);
        assert_eq!(r.hits.len(), 6);
        // Rank 1 of both lists: the best possible score.
        assert_eq!(r.hits[0].id, "top");
        assert!((r.hits[0].score - 1.0).abs() < 1e-9);
        // Rank 2 of the meaning list only: a little under one half.
        assert!(r.hits[1].score > 0.45 && r.hits[1].score < 0.5);
        assert!(r.hits.windows(2).all(|w| w[0].score >= w[1].score));
        assert!(r.hits.iter().all(|h| (0.0..=1.0).contains(&h.score)));
        assert!(r.hits.iter().all(|h| h.distance.is_some()));
        assert!(r.hits[0].distance.unwrap() < 1e-6);
    }

    #[test]
    fn distance_cutoff_drops_far_chunks() {
        let ix = TestIndex::new(at_angle(0.0));
        // L2 distance of unit vectors at angle t is 2 sin(t / 2).
        ix.add(&Msg::new("near", vec![("un".into(), at_angle(0.2))])); // 0.20
        ix.add(&Msg::new("far", vec![("deux".into(), at_angle(1.2))])); // 1.13
        let tight = Options {
            max_dist: 0.5,
            ..Default::default()
        };
        assert_eq!(ids(&run(&ix, "rien", &tight)), vec!["near"]);
        let tighter = Options {
            max_dist: 0.1,
            ..Default::default()
        };
        assert!(run(&ix, "rien", &tighter).is_empty());
        assert_eq!(run(&ix, "rien", &Options::default()).len(), 2);
        // The default keeps cosine similarity down to about 0.15.
        assert!((1.0 - MAX_VEC_DIST * MAX_VEC_DIST / 2.0 - 0.155).abs() < 0.01);
    }

    #[test]
    fn keyword_only_hits_need_a_full_match() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new("near", vec![("bonjour".into(), at_angle(0.1))]));
        ix.add(&Msg::new(
            "invoice",
            vec![("facture septembre 4711".into(), at_angle(1.5))],
        ));
        let tight = Options {
            max_dist: 0.5,
            ..Default::default()
        };
        // Every word matched: kept although it is far in meaning, with no distance.
        let hits = run(&ix, "facture 4711", &tight);
        // Rank 1 of one list each: a tie, the meaning list's hit first.
        assert_eq!(ids(&hits), vec!["near", "invoice"]);
        assert!(hits[1].distance.is_none());
        // 2 of 3 words: a partial match alone does not get a far chunk in.
        assert_eq!(
            ids(&run(&ix, "facture septembre octobre", &tight)),
            vec!["near"]
        );
    }

    #[test]
    fn min_score_drops_weaker_hits() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new(
            "top",
            vec![("facture septembre".into(), at_angle(0.0))],
        ));
        ix.add(&Msg::new("other", vec![("autre".into(), at_angle(0.1))]));
        let opts = Options {
            min_score: Some(0.9),
            ..Default::default()
        };
        let hits = run(&ix, "facture septembre", &opts);
        assert_eq!(ids(&hits), vec!["top"]);
        assert!(hits.iter().all(|h| h.score >= 0.9));
        assert_eq!(parse_min_score("0.9").unwrap(), 0.9);
        assert_eq!(parse_min_score("0").unwrap(), 0.0);
        assert_eq!(parse_min_score("1").unwrap(), 1.0);
        assert!(parse_min_score("2").is_err());
        assert!(parse_min_score("-0.1").is_err());
        assert!(parse_min_score("NaN").is_err());
        assert!(parse_min_score("high").is_err());
    }

    /// 250 INBOX messages that match "facture" better, in meaning and in words, than one
    /// other message `odd`, built by `make_odd`.
    fn crowded_index(make_odd: impl Fn(Msg) -> Msg) -> TestIndex {
        let ix = TestIndex::new(at_angle(0.0));
        for i in 0..250 {
            let id = format!("inbox{i}");
            ix.add(&Msg::new(
                &id,
                vec![("facture".into(), at_angle(0.001 * i as f32))],
            ));
        }
        let filler =
            "facture et beaucoup d'autres mots qui diluent le score du mot recherché ".repeat(5);
        let odd = Msg::new("odd", vec![(filler, at_angle(0.6))]);
        ix.add(&make_odd(odd));
        ix
    }

    fn filtered(ix: &TestIndex, f: &Filters) -> Vec<String> {
        ids(
            &search(&ix.conn, &ix.cfg, "facture", f, 10, &Options::default())
                .unwrap()
                .hits,
        )
    }

    #[test]
    fn folder_filter_applies_inside_both_lists() {
        let ix = crowded_index(|m| Msg {
            folder: ".Church",
            ..m
        });
        // Not in the global top 100 of either list.
        assert!(!filtered(&ix, &Filters::default()).contains(&"odd".to_string()));
        let f = Filters {
            folder: Some(".Church".into()),
            ..Default::default()
        };
        assert_eq!(filtered(&ix, &f), vec!["odd"]);
    }

    #[test]
    fn date_filter_applies_inside_both_lists() {
        // 2020-01-15, the others are in 2026.
        let ix = crowded_index(|m| Msg {
            date: 1_579_046_400,
            ..m
        });
        let f = Filters {
            from: Some("2020-01-01".into()),
            to: Some("2020-02-01".into()),
            ..Default::default()
        };
        assert_eq!(filtered(&ix, &f), vec!["odd"]);
        // `to` is exclusive.
        let f = Filters {
            to: Some("2020-01-15".into()),
            ..Default::default()
        };
        assert!(filtered(&ix, &f).is_empty());
    }

    #[test]
    fn sender_filter_applies_inside_both_lists() {
        let ix = crowded_index(|m| Msg {
            from: "Treasurer_50%@church.example",
            ..m
        });
        let f = Filters {
            sender: Some("TREASURER_50%".into()),
            ..Default::default()
        };
        assert_eq!(filtered(&ix, &f), vec!["odd"]);
        // Wildcards in the filter are literal: "_" does not match any character.
        let f = Filters {
            sender: Some("treasurer_5_%".into()),
            ..Default::default()
        };
        assert!(filtered(&ix, &f).is_empty());
    }

    /// The filtered meaning list by brute force, to check the vec0 pre-filter against.
    fn exact_scan(conn: &Connection, q: &[f32], f: &BoundFilters) -> Vec<(i64, f64)> {
        let mut st = conn
            .prepare(&format!(
                "SELECT c.id, vec_distance_L2(v.embedding, :vec) AS d \
                 FROM chunks c JOIN messages m ON m.id = c.msg_id \
                 JOIN chunk_vectors v ON v.rowid = c.id \
                 WHERE {FILTER_SQL} ORDER BY d, c.id LIMIT {KNN_K}"
            ))
            .unwrap();
        let blob = embed::to_blob(q);
        st.query_map(f.params(&[(":vec", &blob)]).as_slice(), |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
    }

    #[test]
    fn filtered_vector_list_is_exact() {
        let ix = crowded_index(|m| Msg {
            folder: ".Church",
            ..m
        });
        let q = at_angle(0.0);
        for folder in [".Church", "INBOX"] {
            let f = BoundFilters::new(
                &ix.conn,
                &Filters {
                    folder: Some(folder.into()),
                    ..Default::default()
                },
            )
            .unwrap();
            let got = vector_list(&ix.conn, &q, &f).unwrap();
            let want = exact_scan(&ix.conn, &q, &f);
            assert_eq!(got.len(), want.len());
            assert_eq!(got.len(), if folder == "INBOX" { KNN_K } else { 1 });
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.0, w.0);
                assert!((g.1 - w.1).abs() < 1e-5);
            }
        }
    }

    /// Times the meaning-list paths on a synthetic index of random unit vectors in a
    /// temporary directory. Not part of the normal run:
    /// `BENCH_CHUNKS=100000 cargo test --release bench_vector_paths -- --ignored --nocapture`
    /// (BENCH_SLOW=1 also times the exact scan on the wide folders: seconds per search).
    #[test]
    #[ignore]
    fn bench_vector_paths() {
        const DIM: usize = 1024;
        let chunks: usize = std::env::var("BENCH_CHUNKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100_000);
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut unit = move || {
            let mut v: Vec<f32> = (0..DIM)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
                })
                .collect();
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= n);
            v
        };
        let mut q = unit();
        let ix = TestIndex::new(std::mem::take(&mut q));
        let q = unit();
        let t = std::time::Instant::now();
        ix.conn.execute_batch("BEGIN").unwrap();
        // Two chunks per message: 1% of messages in .Small, 20% in .Mid, the rest in INBOX.
        for m in 0..chunks / 2 {
            let folder = match m % 100 {
                0 => ".Small",
                1..=20 => ".Mid",
                _ => "INBOX",
            };
            let id = format!("m{m}");
            ix.add(&Msg {
                folder,
                ..Msg::new(&id, vec![("a".into(), unit()), ("b".into(), unit())])
            });
        }
        ix.conn.execute_batch("COMMIT").unwrap();
        println!("built {chunks} chunks in {:?}", t.elapsed());
        let bound = |folder: Option<&str>| {
            BoundFilters::new(
                &ix.conn,
                &Filters {
                    folder: folder.map(String::from),
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let time = |label: &str, run: &dyn Fn() -> usize| {
            run(); // warm the cache
            let runs = 5;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                assert!(run() > 0);
            }
            println!("{label}: {:?} per search", t.elapsed() / runs);
        };
        let conn = &ix.conn;
        let q = &q;
        time(&format!("no filter, KNN k={KNN_K}"), &|| {
            vector_list(conn, q, &bound(None)).unwrap().len()
        });
        for (folder, share) in [(".Small", "1%"), (".Mid", "20%"), ("INBOX", "79%")] {
            let f = bound(Some(folder));
            time(
                &format!("{folder} ({share} of chunks), KNN with rowid IN"),
                &|| vector_list(conn, q, &f).unwrap().len(),
            );
            if folder == ".Small" || std::env::var("BENCH_SLOW").is_ok() {
                time(
                    &format!("{folder} ({share} of chunks), exact scan with vec_distance_L2"),
                    &|| exact_scan(conn, q, &f).len(),
                );
            }
        }
    }

    #[test]
    fn collapse_keeps_the_best_chunk_per_message() {
        let msg_of: HashMap<i64, String> = [(1, "a"), (2, "a"), (3, "b"), (4, "a"), (5, "c")]
            .iter()
            .map(|(c, m)| (*c, m.to_string()))
            .collect();
        assert_eq!(
            collapse(&[2, 1, 3, 4, 5], &msg_of),
            vec![
                ("a".to_string(), 2),
                ("b".to_string(), 3),
                ("c".to_string(), 5)
            ]
        );
    }

    #[test]
    fn long_mails_get_one_entry() {
        let ix = TestIndex::new(at_angle(0.0));
        // A's 8 chunks all match fairly well; B and C a little less than A's best, but
        // better than most of A's other chunks.
        let a: Vec<(String, Vec<f32>)> = (0..8)
            .map(|i| (format!("a{i}"), at_angle(0.010 + 0.001 * i as f32)))
            .collect();
        ix.add(&Msg::new("A", a));
        ix.add(&Msg::new("B", vec![("b".into(), at_angle(0.0115))]));
        ix.add(&Msg::new("C", vec![("c".into(), at_angle(0.0135))]));
        let hits = run(&ix, "rien", &Options::default());
        assert_eq!(ids(&hits), vec!["A", "B", "C"]);
        // B and C hold ranks 2 and 3 of the meaning list, not 3 and 6.
        let best = best_possible_score();
        assert!((hits[1].score - (1.0 / 62.0) / best).abs() < 1e-9);
        assert!((hits[2].score - (1.0 / 63.0) / best).abs() < 1e-9);
    }

    #[test]
    fn lists_agree_through_different_chunks() {
        let ix = TestIndex::new(at_angle(0.0));
        let filler = " avec des mots en plus pour baisser le score".repeat(4);
        ix.add(&Msg::new("X", vec![("un".into(), at_angle(0.0))]));
        ix.add(&Msg::new("E", vec![("deux".into(), at_angle(0.1))]));
        // D: one chunk close in meaning, another far one that holds the word.
        ix.add(&Msg::new(
            "D",
            vec![
                ("trois".into(), at_angle(0.2)),
                (format!("facture{filler}"), at_angle(1.5)),
            ],
        ));
        ix.add(&Msg::new("Y", vec![("facture".into(), at_angle(1.5))]));
        ix.add(&Msg::new("Z", vec![("facture".into(), at_angle(1.5))]));
        // Far chunks are out of the meaning list; the keyword list is Y, Z, D.
        let opts = Options {
            max_dist: 1.0,
            ..Default::default()
        };
        let hits = run(&ix, "facture", &opts);
        let order = ids(&hits);
        let pos = |id: &str| order.iter().position(|x| x == id).unwrap();
        assert!(pos("D") < pos("E"), "{order:?}");
        let mut unique = order.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), order.len(), "each message once");
        // D's best chunk is the meaning list's, so it has a distance.
        let d = &hits[pos("D")];
        assert!(d.distance.is_some());
        let near_chunk: i64 = ix
            .conn
            .query_row(
                "SELECT id FROM chunks WHERE msg_id = 'D' AND chunk_no = 0",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(d.chunk_id, near_chunk);
        assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
        assert!(hits.iter().all(|h| (0.0..=1.0).contains(&h.score)));
    }

    fn rerank_cfg(url: &str, top: usize) -> Options {
        Options {
            rerank: RerankConfig::new("rerank-test", url, top, "test-key"),
            ..Default::default()
        }
    }

    /// Four messages in meaning order m0, m1, m2, m3.
    fn four_messages() -> TestIndex {
        let ix = TestIndex::new(at_angle(0.0));
        for i in 0..4 {
            let id = format!("m{i}");
            let m = Msg {
                subject: "Sujet",
                ..Msg::new(
                    &id,
                    vec![(format!("texte {i}"), at_angle(0.1 * (i + 1) as f32))],
                )
            };
            ix.add(&m);
        }
        ix
    }

    #[test]
    fn reranker_order_and_scores_are_used() {
        let ix = four_messages();
        // Reverse the order it is given, scores 0.9, 0.8, ...
        let (base, seen) = crate::testutil::fake_server(|body| {
            let v: serde_json::Value = serde_json::from_str(body).unwrap();
            let n = v["documents"].as_array().unwrap().len();
            let data: Vec<_> = (0..n)
                .map(|k| serde_json::json!({"index": n - 1 - k, "relevance_score": 0.9 - 0.1 * k as f64}))
                .collect();
            (200, serde_json::json!({ "data": data }).to_string())
        });
        let opts = rerank_cfg(&format!("{base}/v1/rerank"), 3);
        let r = search(&ix.conn, &ix.cfg, "texte", &Filters::default(), 2, &opts).unwrap();
        assert_eq!(r.scorer, Scorer::Rerank);
        // m0, m1, m2 were sent; m2 comes back first.
        assert_eq!(ids(&r.hits), vec!["m2", "m1"]);
        assert!((r.hits[0].score - 0.9).abs() < 1e-9);
        assert!((r.hits[1].score - 0.8).abs() < 1e-9);
        // One request, with at most RERANK_TOP documents, in the indexed text's shape.
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1);
        let req: serde_json::Value = serde_json::from_str(&reqs[0]).unwrap();
        assert_eq!(req["model"], "rerank-test");
        assert_eq!(req["query"], "texte");
        assert_eq!(req["top_k"], 3);
        let docs = req["documents"].as_array().unwrap();
        assert_eq!(docs.len(), 3);
        assert_eq!(
            docs[0],
            "Subject: Sujet\nFrom:  <someone@example.com>\n\ntexte 0"
        );

        // --min-score applies to the reranker's score.
        let opts = Options {
            min_score: Some(0.85),
            ..opts
        };
        let r = search(&ix.conn, &ix.cfg, "texte", &Filters::default(), 2, &opts).unwrap();
        assert_eq!(ids(&r.hits), vec!["m2"]);
    }

    #[test]
    fn reranker_failure_keeps_the_fused_order() {
        let ix = four_messages();
        let plain = search(
            &ix.conn,
            &ix.cfg,
            "texte",
            &Filters::default(),
            3,
            &Options::default(),
        )
        .unwrap();
        assert_eq!(plain.scorer, Scorer::Rrf);
        let (base, seen) = crate::testutil::fake_server(|_| (500, "boom".into()));
        let (closing, connections) = crate::testutil::closing_server();
        for url in [format!("{base}/v1/rerank"), format!("{closing}/v1/rerank")] {
            let r = search(
                &ix.conn,
                &ix.cfg,
                "texte",
                &Filters::default(),
                3,
                &rerank_cfg(&url, 30),
            )
            .unwrap();
            assert_eq!(r.scorer, Scorer::Rrf);
            assert_eq!(ids(&r.hits), ids(&plain.hits));
            let scores = |h: &[Hit]| h.iter().map(|x| x.score).collect::<Vec<_>>();
            assert_eq!(scores(&r.hits), scores(&plain.hits));
        }
        // At most one retry.
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert_eq!(*connections.lock().unwrap(), 2);
    }

    #[test]
    fn snippet_comes_from_the_matching_chunk() {
        let ix = TestIndex::new(at_angle(0.0));
        let intro = "Bonjour à tous, voici les nouvelles de la paroisse. ".repeat(4);
        let middle = "Les travaux de la salle avancent bien cette semaine. ".repeat(4);
        let third = format!(
            "{} Le grand événement de la chorale aura lieu samedi. {}",
            middle, middle
        );
        // The first chunk is the closest in meaning; the word is only in the third.
        ix.add(&Msg::new(
            "news",
            vec![
                (intro.clone(), at_angle(0.1)),
                (middle.clone(), at_angle(0.2)),
                (third, at_angle(0.3)),
            ],
        ));
        let hits = run(&ix, "evenement chorale", &Options::default());
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.contains("chorale"), "{}", hits[0].snippet);
        assert!(hits[0].snippet.contains("événement"), "{}", hits[0].snippet);
        // Found by meaning only: the start of its best chunk.
        let hits = run(&ix, "rien du tout", &Options::default());
        assert!(
            hits[0].snippet.starts_with("Bonjour à tous"),
            "{}",
            hits[0].snippet
        );
    }

    #[test]
    fn empty_chunk_falls_back_to_the_cleaned_stored_snippet() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new("empty", vec![(String::new(), at_angle(0.1))]));
        ix.conn
            .execute("UPDATE messages SET snippet = 'Promo\u{200c}\u{a0}\u{34f} du jour' WHERE id = 'empty'", [])
            .unwrap();
        let hits = run(&ix, "promo", &Options::default());
        assert_eq!(hits[0].snippet, "Promo du jour");
    }

    #[test]
    fn fts_any_k_combines_terms() {
        let t = fts_terms("alpha beta gamma");
        assert_eq!(fts_any_k(&t, 3), "(\"alpha\" AND \"beta\" AND \"gamma\")");
        assert_eq!(
            fts_any_k(&t, 2),
            "(\"alpha\" AND \"beta\") OR (\"alpha\" AND \"gamma\") OR (\"beta\" AND \"gamma\")"
        );
    }

    #[test]
    fn escape_like_escapes_wildcards() {
        assert_eq!(escape_like("50%_off\\"), "50\\%\\_off\\\\");
    }
}
