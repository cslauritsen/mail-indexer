//! Hybrid search: semantic (sqlite-vec) + full text (FTS5), merged with Reciprocal Rank Fusion.

use crate::embed::{self, EmbedConfig, Kind};
use anyhow::{anyhow, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};

const KNN_K: usize = 100;
const RRF_K: f64 = 60.0;
/// Vector hits farther than this are dropped (override with MAX_DIST).
const MAX_VEC_DIST: f64 = f64::INFINITY;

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
) -> Result<Vec<Hit>> {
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
    let max_dist: f64 = std::env::var("MAX_DIST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(MAX_VEC_DIST);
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
            }
        }
    }

    // 2. Full-text ranking.
    let mut fts_ids: Vec<i64> = Vec::new();
    // Prefer messages with every word; step down to "any 2 words" if none,
    // but never to a single word for a multi-word query.
    let terms = fts_terms(query);
    let min_k = terms.len().min(2);
    for k in (min_k..=terms.len()).rev() {
        if k == 0 {
            break;
        }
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
            break;
        }
    }

    // 3. Reciprocal Rank Fusion.
    let mut score: HashMap<i64, f64> = HashMap::new();
    for ids in [&vec_ids, &fts_ids] {
        for (rank, id) in ids.iter().enumerate() {
            *score.entry(*id).or_default() += 1.0 / (RRF_K + rank as f64 + 1.0);
        }
    }
    let mut ranked: Vec<(i64, f64)> = score.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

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
    for (chunk_id, _) in ranked {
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
    Ok(hits)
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
