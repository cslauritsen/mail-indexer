//! Text cleaning for indexing and display: HTML to text, invisible characters, snippets.

/// Visible text of an HTML document: tags removed (each replaced by a space), the contents
/// of `<style>`, `<script>` and `<head>` and comments skipped, entities decoded.
pub fn strip_html(h: &str) -> String {
    let lower = h.to_ascii_lowercase(); // same byte offsets as `h`
    let mut out = String::with_capacity(h.len());
    let mut i = 0;
    while i < h.len() {
        let rest = &h[i..];
        if rest.starts_with("<!--") {
            i = match lower[i + 4..].find("-->") {
                Some(p) => i + 4 + p + 3,
                None => h.len(),
            };
            out.push(' ');
            continue;
        }
        if rest.starts_with('<') {
            let name: String = lower[i + 1..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            let end = tag_end(h, i);
            if matches!(name.as_str(), "style" | "script" | "head") {
                // Skip to the end of the matching closing tag.
                let close = format!("</{name}");
                i = match lower[end..].find(&close) {
                    Some(p) => tag_end(h, end + p),
                    None => h.len(),
                };
            } else {
                i = end;
            }
            out.push(' ');
            continue;
        }
        if rest.starts_with('&') {
            if let Some((decoded, len)) = decode_entity(rest) {
                out.push_str(&decoded);
                i += len;
                continue;
            }
        }
        let c = rest.chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// Byte offset just past the `>` that closes the tag starting at `start`, skipping quoted
/// attribute values.
fn tag_end(h: &str, start: usize) -> usize {
    let mut quote: Option<char> = None;
    for (off, c) in h[start..].char_indices() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '"') | (None, '\'') => quote = Some(c),
            (None, '>') => return start + off + 1,
            _ => {}
        }
    }
    h.len()
}

/// Decodes the entity at the start of `s` ("&amp;", "&#8204;", "&#x200c;"). Returns the
/// text and the number of bytes consumed, or None when it is not a known entity.
fn decode_entity(s: &str) -> Option<(String, usize)> {
    let semi = s[..s.len().min(12)].find(';')?;
    let body = &s[1..semi];
    let text = if let Some(num) = body.strip_prefix('#') {
        let code = match num.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => num.parse::<u32>().ok()?,
        };
        char::from_u32(code)?.to_string()
    } else {
        let c = match body {
            "nbsp" => '\u{a0}',
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            "zwnj" => '\u{200c}',
            "zwj" => '\u{200d}',
            "shy" => '\u{ad}',
            "ensp" | "emsp" | "thinsp" => ' ',
            "ndash" => '–',
            "mdash" => '—',
            "hellip" => '…',
            "lsquo" => '‘',
            "rsquo" => '’',
            "ldquo" => '“',
            "rdquo" => '”',
            "laquo" => '«',
            "raquo" => '»',
            "euro" => '€',
            "copy" => '©',
            "reg" => '®',
            "trade" => '™',
            "middot" => '·',
            "bull" => '•',
            "deg" => '°',
            "agrave" => 'à',
            "aacute" => 'á',
            "acirc" => 'â',
            "auml" => 'ä',
            "ccedil" => 'ç',
            "egrave" => 'è',
            "eacute" => 'é',
            "ecirc" => 'ê',
            "euml" => 'ë',
            "igrave" => 'ì',
            "iacute" => 'í',
            "icirc" => 'î',
            "iuml" => 'ï',
            "ntilde" => 'ñ',
            "ograve" => 'ò',
            "oacute" => 'ó',
            "ocirc" => 'ô',
            "ouml" => 'ö',
            "ugrave" => 'ù',
            "uacute" => 'ú',
            "ucirc" => 'û',
            "uuml" => 'ü',
            "yuml" => 'ÿ',
            "oelig" => 'œ',
            "aelig" => 'æ',
            "szlig" => 'ß',
            "Agrave" => 'À',
            "Aacute" => 'Á',
            "Acirc" => 'Â',
            "Ccedil" => 'Ç',
            "Egrave" => 'È',
            "Eacute" => 'É',
            "Ecirc" => 'Ê',
            "Icirc" => 'Î',
            "Ocirc" => 'Ô',
            "Ugrave" => 'Ù',
            "Ucirc" => 'Û',
            "OElig" => 'Œ',
            _ => return None,
        };
        c.to_string()
    };
    Some((text, semi + 1))
}

/// Removes invisible characters (zero-width and directional marks, soft hyphen, byte
/// order mark, control characters other than newline and tab) and turns non-breaking and
/// other Unicode spaces into plain spaces. Marketing "preheaders" are padded with these.
pub fn clean_text(s: &str) -> String {
    s.chars()
        .filter_map(|c| match c {
            '\n' | '\t' => Some(c),
            '\u{200b}'..='\u{200d}'
            | '\u{2060}'
            | '\u{feff}'
            | '\u{ad}'
            | '\u{34f}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}' => None,
            '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

/// `clean_text`, then every run of white space as one space, trimmed.
pub fn clean_line(s: &str) -> String {
    clean_text(s)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// About how many characters a snippet has.
pub const SNIPPET_CHARS: usize = 200;
/// At most this many words of context are shown before the first matching term.
const LEAD_WORDS: usize = 4;

/// Character index of the first place in `chars` where one of `terms` (already folded)
/// starts at a word boundary, comparing without case or diacritics.
fn first_match(chars: &[char], terms: &[String]) -> Option<usize> {
    // Fold character by character, remembering where each folded char came from.
    let mut folded: Vec<char> = Vec::with_capacity(chars.len());
    let mut origin: Vec<usize> = Vec::with_capacity(chars.len());
    for (i, c) in chars.iter().enumerate() {
        for f in crate::search::fold(&c.to_string()).chars() {
            folded.push(f);
            origin.push(i);
        }
    }
    let mut best: Option<usize> = None;
    for t in terms {
        let t: Vec<char> = t.chars().collect();
        if t.is_empty() || t.len() > folded.len() {
            continue;
        }
        for start in 0..=folded.len() - t.len() {
            let at_word_start = start == 0 || !folded[start - 1].is_alphanumeric();
            if at_word_start && folded[start..start + t.len()] == t[..] {
                let pos = origin[start];
                if best.is_none_or(|b| pos < b) {
                    best = Some(pos);
                }
                break;
            }
        }
    }
    best
}

/// A snippet of about `SNIPPET_CHARS` characters from `text`, starting a few words before
/// the first occurrence of one of `terms` (search words without quotes), or at the start
/// when none occurs. `…` marks each end that was cut. Cuts fall on word boundaries.
pub fn snippet_window(text: &str, terms: &[String]) -> String {
    let line = clean_line(text);
    let chars: Vec<char> = line.chars().collect();
    if chars.len() <= SNIPPET_CHARS {
        return line;
    }
    let folded_terms: Vec<String> = terms.iter().map(|t| crate::search::fold(t)).collect();
    let mut start = 0;
    if let Some(p) = first_match(&chars, &folded_terms) {
        // Back up LEAD_WORDS words (at most a quarter of the snippet).
        let mut s = p;
        for _ in 0..LEAD_WORDS {
            let mut k = s;
            while k > 0 && chars[k - 1] == ' ' {
                k -= 1;
            }
            while k > 0 && chars[k - 1] != ' ' {
                k -= 1;
            }
            if p - k > SNIPPET_CHARS / 4 {
                break;
            }
            s = k;
        }
        start = s;
        // Near the end: show a full-length window if that still keeps the match in view.
        if chars.len() - start < SNIPPET_CHARS {
            let mut s = chars.len() - SNIPPET_CHARS;
            while s < start && s > 0 && chars[s - 1] != ' ' {
                s += 1;
            }
            start = s.min(start);
        }
    }
    let mut end = (start + SNIPPET_CHARS).min(chars.len());
    if end < chars.len() {
        // End on a word boundary unless that would lose too much.
        if let Some(sp) = (start + SNIPPET_CHARS * 3 / 4..end)
            .rev()
            .find(|&k| chars[k] == ' ')
        {
            end = sp;
        }
    }
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.extend(chars[start..end].iter());
    let trimmed_len = out.trim_end().len();
    out.truncate(trimmed_len);
    if end < chars.len() {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_html_keeps_only_visible_text() {
        let html = "<html><head><title>T</title><style>p { color: red; }</style></head>\
                    <body><!-- hidden <b>comment</b> --><script>var x = '<p>';</script>\
                    <p class=\"a>b\">Caf&eacute; &amp; th&eacute;&nbsp;&zwnj;</p>\
                    <P>&#8204;&#x200C;&lt;ok&gt; &quot;x&quot; &apos;y&apos; &unknown; &#233;t&#xE9;</P>\
                    <STYLE>.x{}</STYLE>fin</body></html>";
        let text = clean_line(&strip_html(html));
        assert_eq!(text, "Café & thé <ok> \"x\" 'y' &unknown; été fin");
    }

    #[test]
    fn strip_html_survives_unclosed_parts() {
        assert_eq!(clean_line(&strip_html("a <!-- never closed")), "a");
        assert_eq!(clean_line(&strip_html("a <script>never closed")), "a");
        assert_eq!(clean_line(&strip_html("a & b &")), "a & b &");
    }

    #[test]
    fn clean_text_removes_preheader_padding() {
        let pre = "Soldes d'été\u{200c}\u{a0}\u{34f}\u{200c}\u{a0}\u{34f}\u{200b}\u{feff}\u{2060}\u{ad} jusqu'à -50%\u{200e}\u{202a}\u{2066}\u{7}";
        assert_eq!(clean_line(pre), "Soldes d'été jusqu'à -50%");
        let fr = "Réunion à l'église : où, quand ? Noël, œuvre, garçon.\n\tFin";
        assert_eq!(clean_text(fr), fr);
    }

    fn long_text() -> String {
        let before =
            "Bonjour à tous, voici les nouvelles de la semaine pour la paroisse. ".repeat(5);
        let after = " Merci de votre attention et à bientôt pour la suite des activités.".repeat(5);
        format!("{before}Le grand événement de la chorale aura lieu samedi.{after}")
    }

    #[test]
    fn window_centres_on_the_first_term() {
        let s = snippet_window(&long_text(), &["chorale".into()]);
        assert!(s.contains("chorale"), "{s}");
        assert!(s.starts_with('…') && s.ends_with('…'), "{s}");
        assert!(s.chars().count() <= SNIPPET_CHARS + 2);
        // A few words of context before it, starting on a word.
        assert!(
            s.starts_with("…Le grand événement de la chorale")
                || s.contains("événement de la chorale"),
            "{s}"
        );
        assert!(!s[3..].starts_with(' '));
    }

    #[test]
    fn window_matches_without_accents() {
        let s = snippet_window(&long_text(), &["evenement".into()]);
        assert!(s.contains("événement"), "{s}");
        let s = snippet_window(&long_text(), &["ÉVÉNEMENT".into()]);
        assert!(s.contains("événement"), "{s}");
    }

    #[test]
    fn window_without_a_match_is_the_start() {
        let s = snippet_window(&long_text(), &["absent".into()]);
        assert!(s.starts_with("Bonjour à tous"), "{s}");
        assert!(s.ends_with('…'));
        let short = "Court message.";
        assert_eq!(snippet_window(short, &["message".into()]), short);
    }

    #[test]
    fn window_near_the_end_keeps_a_full_length() {
        let text = format!("{} final mot", "début ".repeat(60));
        let s = snippet_window(&text, &["final".into()]);
        assert!(
            s.contains("final mot") && s.starts_with('…') && !s.ends_with('…'),
            "{s}"
        );
        assert!(s.chars().count() > SNIPPET_CHARS / 2);
    }

    #[test]
    fn window_does_not_panic_on_multibyte_text() {
        let emoji = "😀🎉👍🏽".repeat(100);
        let s = snippet_window(&emoji, &["x".into()]);
        assert!(s.chars().count() <= SNIPPET_CHARS + 1);
        let accents = "éèêëàâäôöûüçœæ ".repeat(40);
        for t in ["eeee", "œæ", "ç", ""] {
            let _ = snippet_window(&accents, &[t.into()]);
        }
        let mixed = format!("{}İstanbul {}", "ß".repeat(150), "ǅ".repeat(150));
        assert!(snippet_window(&mixed, &["istanbul".into()]).contains("stanbul"));
    }
}
