# Search ranking briefs

Seven briefs for improving the rankings that `mail-indexer search` returns. They come from
using the index through the Maildir MCP server (`semantic_search` runs
`mail-indexer search --json`). Each brief is written to be handed to one agent and to land as
one pull request.

| # | Brief | Size | Needs |
|---|---|---|---|
| 1 | [Stop words in keyword search](01-stop-words.md) | small | none |
| 2 | [Weight the keyword list below the meaning list](02-fusion-weights.md) | small | 1 |
| 3 | [Cutoff, score in the JSON, `--min-score`](03-cutoff-and-score.md) | medium | 2 |
| 4 | [Apply filters inside the queries](04-filters-in-queries.md) | medium | none |
| 5 | [One entry per message before fusion](05-best-chunk-per-message.md) | small | 2 |
| 6 | [Voyage reranker](06-reranker.md) | medium | 3, 5 |
| 7 | [Cleaner snippets from the matching chunk](07-snippets.md) | medium | 5 for part B |

Do them in number order. Briefs 1 to 3 fix most of the problem and are the cheapest. Almost
all of the work is in `src/search.rs`, so run the briefs one after another, not in parallel:
they would conflict.

## What every brief assumes

Read `src/search.rs` first (about 250 lines). The search does this today:

1. Embeds the query and takes the 100 nearest chunks from `chunk_vectors` (the meaning list).
2. Builds an FTS5 query from the query's words and takes the 100 best chunks by BM25 (the
   keyword list). It first requires every word; if that finds nothing it requires any
   `n-1` words, and so on down to any 2 words.
3. Fuses the two lists with Reciprocal Rank Fusion, each list with equal weight.
4. Walks the fused list, drops chunks whose message fails the date, sender or folder filter,
   keeps the first chunk of each message, and stops at `limit`.

Two callers use `search::search`: the `search` command (`cmd_search` in `src/main.rs`) and
the web application (`src/web.rs`, `RESULT_LIMIT` of 20).

## Rules for every brief

- **The JSON output is a contract.** The Maildir MCP server parses
  `{"fingerprint", "hits": [{"id", "folder", "maildir_name", "date", "from_name",
  "from_addr", "subject", "snippet"}]}`. You may add fields. Do not rename or remove any.
- **Do not reindex and do not change `schema.sql`** unless the brief says so. Reindexing a
  real mailbox costs embedding API calls and time. If a change only takes effect after a
  reindex, say so in the pull request.
- **Tests cannot use a real mailbox or the Voyage API.** Follow
  `read_only_search_filters_by_folder` in `src/main.rs`: it builds a tiny index in a
  temporary database and answers embedding requests from a fake Ollama server. Pure
  functions (term extraction, fusion, snippet cleaning) get plain unit tests in the file
  they live in.
- **Mail is in English and French.** Tests and word lists must cover both.
- `cargo test` must pass. Update the "Search runs a vector query…" paragraph and the
  `search --json` section of `README.md` when the behaviour they describe changes.
- Never log search text or mail content (see the telemetry section of `README.md`).

## How to check a ranking change by hand

Unit tests show the logic is right; they do not show the ranking is better. `SEARCH_DEBUG=1`
with `RUST_LOG=debug` already logs the first 30 vector hits with their distances. If you
add debug output for the keyword list or the fused scores, keep it behind the same switch
and log chunk ids and numbers only. The owner will compare before and after on the real
index; in the pull request, list two or three query shapes worth trying (a long
natural-language question, a two-word query, a query with a folder filter).
