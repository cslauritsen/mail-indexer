//! Hybrid search: semantic (sqlite-vec) + full text (FTS5), merged with Reciprocal Rank Fusion.

use crate::embed::{self, EmbedConfig, Kind};
use anyhow::{anyhow, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};
use std::collections::hash_map::Entry;

const KNN_K: usize = 100;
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
}

/// What the scores of a search mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scorer {
    /// Fused rank score divided by the best possible one (top of both lists). Says how a hit
    /// compares with the other hits of the same search, not how relevant it is.
    Rrf,
}

impl Scorer {
    pub fn name(self) -> &'static str {
        match self {
            Scorer::Rrf => "rrf",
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
}

impl Default for Options {
    fn default() -> Self {
        Options {
            min_score: None,
            max_dist: MAX_VEC_DIST,
        }
    }
}

impl Options {
    /// Defaults, with `MAX_DIST` from the environment when it is set.
    pub fn from_env() -> Result<Self> {
        let mut o = Options::default();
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
    "about", "above", "after", "again", "against", "all", "also", "although", "among", "and",
    "another", "any", "anybody", "anyone", "anything", "are", "aren", "around", "because", "been",
    "before", "being", "below", "between", "both", "but", "can", "cannot", "could", "couldn",
    "did", "didn", "does", "doesn", "doing", "don", "done", "down", "during", "each", "either",
    "else", "email", "emailed", "emails", "even", "ever", "every", "everyone", "everything",
    "few", "find", "for", "from", "get", "give", "got", "had", "hadn", "has", "hasn", "have",
    "haven", "having", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "however", "into", "isn", "its", "itself", "just", "know", "let", "list", "look", "looking",
    "mail", "mails", "may", "maybe", "message", "messages", "might", "mine", "more", "most",
    "much", "must", "myself", "neither", "nor", "not", "nothing", "now", "off", "once", "one",
    "ones", "only", "onto", "other", "others", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "please", "rather", "really", "same", "search", "sent", "shall", "she", "should",
    "shouldn", "show", "since", "some", "somebody", "someone", "something", "such", "tell",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "though", "through", "thus", "till", "too", "toward", "towards",
    "under", "until", "upon", "very", "want", "was", "wasn", "were", "weren", "what",
    "whatever", "when", "whenever", "where", "whereas", "wherever", "whether", "which", "while",
    "who", "whoever", "whom", "whose", "why", "will", "with", "within", "without", "won",
    "would", "wouldn", "yet", "you", "your", "yours", "yourself", "yourselves",
];

/// French function words and words people type at a search box, in the same form as `STOP_EN`.
const STOP_FR: &[&str] = &[
    "afficher", "affichez", "afin", "ainsi", "alors", "apres", "assez", "aucun", "aucune",
    "aupres", "auquel", "aura", "aurait", "aussi", "autre", "autres", "aux", "avaient", "avais",
    "avait", "avant", "avec", "avez", "aviez", "avions", "avoir", "avons", "ayant", "car", "ceci",
    "cela", "celle", "celles", "celui", "ces", "cet", "cette", "ceux", "chaque", "cherche",
    "chercher", "cherchez", "chez", "combien", "comme", "comment", "contre", "courriel",
    "courriels", "dans", "deja", "depuis", "des", "desquelles", "desquels", "doit", "donc", "dont",
    "duquel", "elle", "elles", "encore", "entre", "envoye", "envoyee", "envoyees", "envoyes",
    "est", "etaient", "etais", "etait", "etant", "etc", "ete", "etes", "etre", "eux", "faire",
    "fait", "font", "ici", "ils", "jusqu", "jusque", "laquelle", "lequel", "les", "lesquelles",
    "lesquels", "leur", "leurs", "lorsqu", "lorsque", "lui", "mail", "mails", "mais", "malgre",
    "meme", "memes", "mes", "message", "messages", "moi", "moins", "mon", "nos", "notre", "nous",
    "ont", "oui", "par", "parce", "parmi", "pas", "pendant", "peu", "peut", "peuvent", "plus",
    "pour", "pourquoi", "puis", "puisque", "quand", "que", "quel", "quelle", "quelles", "quelqu",
    "quelque", "quelques", "quels", "qui", "quoi", "rien", "sans", "sera", "serait", "seront",
    "ses", "soit", "sommes", "son", "sont", "sous", "suis", "sur", "tandis", "tant", "tel",
    "telle", "telles", "tels", "tes", "toi", "ton", "tous", "tout", "toute", "toutes", "tres",
    "trouve", "trouver", "trouvez", "une", "vers", "voici", "voila", "vos", "votre", "vous",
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

pub fn fuse(lists: &[(&[i64], f64)]) -> Vec<(i64, f64)> {
    let mut pos: HashMap<i64, usize> = HashMap::new();
    let mut out: Vec<(i64, f64)> = Vec::new();
    for (ids, weight) in lists {
        for (rank, id) in ids.iter().enumerate() {
            let add = weight / (RRF_K + rank as f64 + 1.0);
            match pos.entry(*id) {
                Entry::Occupied(e) => out[*e.get()].1 += add,
                Entry::Vacant(e) => {
                    e.insert(out.len());
                    out.push((*id, add));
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
    let date_from = filters
        .from
        .as_deref()
        .map(|s| date_to_ts(conn, s))
        .transpose()?;
    let date_to = filters
        .to
        .as_deref()
        .map(|s| date_to_ts(conn, s))
        .transpose()?;
    let sender_pat = filters
        .sender
        .as_deref()
        .map(|s| format!("%{}%", escape_like(s)));

    // 1. Semantic ranking.
    let qvec = embed::embed(cfg, &[query.to_string()], Kind::Query)?.remove(0);
    let mut vec_ids: Vec<i64> = Vec::new();
    let mut dist_of: HashMap<i64, f64> = HashMap::new();
    let max_dist = opts.max_dist;
    let debug = std::env::var("SEARCH_DEBUG").is_ok();
    {
        let sql = format!(
            "SELECT rowid, distance FROM chunk_vectors WHERE embedding MATCH ?1 AND k = {KNN_K} ORDER BY distance"
        );
        let mut st = conn.prepare(&sql)?;
        let rows = st.query_map(params![embed::to_blob(&qvec)], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        })?;
        for (n, r) in rows.enumerate() {
            let (id, dist) = r?;
            if debug && n < 30 {
                tracing::debug!(rank = n, chunk = id, dist, "vector hit");
            }
            if dist <= max_dist {
                vec_ids.push(id);
                dist_of.insert(id, dist);
            }
        }
    }

    // 2. Full-text ranking.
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
        let q = fts_any_k(&terms, k);
        let mut st = conn.prepare(&format!(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?1 \
             ORDER BY bm25(chunks_fts) LIMIT {KNN_K}"
        ))?;
        let rows = st.query_map(params![q], |r| r.get::<_, i64>(0))?;
        for r in rows {
            fts_ids.push(r?);
        }
        if !fts_ids.is_empty() {
            fts_weight = weight;
            if debug {
                tracing::debug!(matched = k, terms = n, weight, "keyword level");
            }
            break;
        }
    }

    // A chunk found by keywords alone has no distance to vouch for it: keep it only when
    // every search word matched (such as an invoice number), not on a partial match.
    if fts_weight < KW_WEIGHT_ALL {
        fts_ids.retain(|id| dist_of.contains_key(id));
    }

    // 3. Weighted Reciprocal Rank Fusion.
    let ranked = fuse(&[(&vec_ids, VEC_WEIGHT), (&fts_ids, fts_weight)]);
    if debug {
        for (n, (id, score)) in ranked.iter().take(30).enumerate() {
            tracing::debug!(rank = n, chunk = id, score, "fused hit");
        }
    }

    // 4. Apply filters, keep the best chunk per message.
    let mut st = conn.prepare(
        "SELECT m.id, m.subject, m.from_name, m.from_addr, datetime(m.date_utc, 'unixepoch'), \
                m.folder, m.snippet, m.maildir_name \
         FROM chunks c JOIN messages m ON m.id = c.msg_id \
         WHERE c.id = ?1 \
           AND (?2 IS NULL OR m.date_utc >= ?2) \
           AND (?3 IS NULL OR m.date_utc <  ?3) \
           AND (?4 IS NULL OR m.from_addr LIKE ?4 ESCAPE '\\' OR m.from_name LIKE ?4 ESCAPE '\\') \
           AND (?5 IS NULL OR m.folder = ?5)",
    )?;
    let mut seen: HashSet<String> = HashSet::new();
    let mut hits: Vec<Hit> = Vec::new();
    let best = best_possible_score();
    for (chunk_id, fused) in ranked {
        let score = (fused / best).clamp(0.0, 1.0);
        if opts.min_score.is_some_and(|m| score < m) {
            break; // descending order: every later hit is lower
        }
        let row = st
            .query_row(params![chunk_id, date_from, date_to, sender_pat, filters.folder], |r| {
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
                })
            })
            .optional()?;
        let Some(hit) = row else { continue };
        if !seen.insert(hit.id.clone()) {
            continue;
        }
        hits.push(hit);
        if hits.len() >= limit {
            break;
        }
    }
    tracing::debug!(vector = vec_ids.len(), text = fts_ids.len(), hits = hits.len(), "search done");
    Ok(Results {
        hits,
        scorer: Scorer::Rrf,
    })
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
            assert!(list.windows(2).all(|w| w[0] < w[1]), "list must be sorted and unique");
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
                "\"alpha\"", "\"bravo\"", "\"charlie\"", "\"delta\"", "\"foxtrot\"",
                "\"hotel\"", "\"juliet\"", "\"kilometre\""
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
            ix.add(&Msg::new(&format!("kw{i}"), vec![(text, at_angle(0.5 + i as f32 * 0.1))]));
        }
        for i in 0..4 {
            ix.add(&Msg::new(&format!("m{i}"), vec![("nothing".into(), at_angle(0.45 + i as f32 * 0.1))]));
        }
        let with_words = search(&ix.conn, &ix.cfg, "alpha bravo charlie delta echo", &Filters::default(), 10, &Options::default()).unwrap().hits;
        let meaning_only = search(&ix.conn, &ix.cfg, "what is this", &Filters::default(), 10, &Options::default()).unwrap().hits;
        assert_eq!(ids(&with_words), ids(&meaning_only));
        assert_eq!(with_words.len(), 8);
    }

    #[test]
    fn full_keyword_match_lifts_a_chunk() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new("near", vec![("unrelated words".into(), at_angle(0.1))]));
        ix.add(&Msg::new("both", vec![("facture septembre".into(), at_angle(0.2))]));
        let hits = search(&ix.conn, &ix.cfg, "facture septembre", &Filters::default(), 10, &Options::default()).unwrap().hits;
        assert_eq!(ids(&hits), vec!["both", "near"]);
    }

    fn run(ix: &TestIndex, q: &str, opts: &Options) -> Vec<Hit> {
        search(&ix.conn, &ix.cfg, q, &Filters::default(), 10, opts).unwrap().hits
    }

    #[test]
    fn scores_are_normalised_and_descending() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new("top", vec![("facture septembre".into(), at_angle(0.0))]));
        for i in 0..5 {
            ix.add(&Msg::new(&format!("m{i}"), vec![("autre".into(), at_angle(0.1 + i as f32 * 0.1))]));
        }
        let r = search(&ix.conn, &ix.cfg, "facture septembre", &Filters::default(), 10, &Options::default()).unwrap();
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
        let tight = Options { max_dist: 0.5, ..Default::default() };
        assert_eq!(ids(&run(&ix, "rien", &tight)), vec!["near"]);
        let tighter = Options { max_dist: 0.1, ..Default::default() };
        assert!(run(&ix, "rien", &tighter).is_empty());
        assert_eq!(run(&ix, "rien", &Options::default()).len(), 2);
        // The default keeps cosine similarity down to about 0.15.
        assert!((1.0 - MAX_VEC_DIST * MAX_VEC_DIST / 2.0 - 0.155).abs() < 0.01);
    }

    #[test]
    fn keyword_only_hits_need_a_full_match() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new("near", vec![("bonjour".into(), at_angle(0.1))]));
        ix.add(&Msg::new("invoice", vec![("facture septembre 4711".into(), at_angle(1.5))]));
        let tight = Options { max_dist: 0.5, ..Default::default() };
        // Every word matched: kept although it is far in meaning, with no distance.
        let hits = run(&ix, "facture 4711", &tight);
        // Rank 1 of one list each: a tie, the meaning list's hit first.
        assert_eq!(ids(&hits), vec!["near", "invoice"]);
        assert!(hits[1].distance.is_none());
        // 2 of 3 words: a partial match alone does not get a far chunk in.
        assert_eq!(ids(&run(&ix, "facture septembre octobre", &tight)), vec!["near"]);
    }

    #[test]
    fn min_score_drops_weaker_hits() {
        let ix = TestIndex::new(at_angle(0.0));
        ix.add(&Msg::new("top", vec![("facture septembre".into(), at_angle(0.0))]));
        ix.add(&Msg::new("other", vec![("autre".into(), at_angle(0.1))]));
        let opts = Options { min_score: Some(0.9), ..Default::default() };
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
