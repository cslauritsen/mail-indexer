# 1. Stop words in keyword search

Biggest cause of bad rankings, and the smallest fix.

## Problem

`fts_terms` in `src/search.rs` keeps every word of 3 or more characters, up to 8 words. So
"the", "how", "are", "for", "les", "des", "pour" all become search terms. Two things go
wrong:

- **Noise.** The keyword search steps down to "any 2 of the words". With common words in
  the list, almost every mail matches two of them. Those 100 near-random chunks then count
  as much as the meaning list in the fusion.
- **Lost words.** The cap takes the *first* 8 words. In a long question the common words
  fill the cap and the real words at the end are dropped. In a query about a choir event,
  "event" was cut.

## What to do

1. Add an English and French stop-word list to `src/search.rs` and drop those words in
   `fts_terms` before the cap applies. A `const` sorted slice or a `match` is enough; do not
   add a dependency for this.
2. The FTS5 table uses `unicode61 remove_diacritics 2`, so "été" and "ete" are the same
   token there. Compare against the list with diacritics removed and in lower case, so
   that "à", "été", "déjà", "où" are caught in either spelling.
3. Keep the list to function words: articles, pronouns, prepositions, conjunctions,
   auxiliaries, question words ("how", "what", "when", "comment", "quand", "quel"), and
   the words people use to address a search box ("find", "show", "mail", "email",
   "message", "trouve", "cherche", "courriel"). Do not include content words. About 150
   words per language is plenty.
4. If every word of the query is a stop word, return no terms. The search then runs on the
   meaning list alone, which the code already handles (`min_k` is 0 and the loop ends).
5. Keep the cap, but it now applies after stop words are removed. If more than 8 words
   remain, keep the 8 longest instead of the first 8 (ties: earlier word first), then put
   them back in query order. Long words are the rare ones.

## Out of scope

Stemming, synonyms, changing the "any 2 words" fallback (brief 2 covers that), changing
the FTS5 tokenizer.

## Done when

- `fts_terms("how are the invoices for the choir event")` returns `invoices`, `choir`,
  `event`.
- `fts_terms("où sont les factures de la chorale")` returns `factures`, `chorale`.
- A query of only stop words returns an empty list, and `search` still returns meaning
  results for it (extend the fake-Ollama test).
- A query with more than 8 content words keeps its longest 8.
- The two existing `fts_terms` tests still pass; "la facture de septembre" must still give
  `facture`, `septembre`.
