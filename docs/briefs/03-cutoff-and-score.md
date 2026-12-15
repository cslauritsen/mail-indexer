# 3. Cutoff, score in the JSON, `--min-score`

Do this after brief 2.

## Problem

- `MAX_VEC_DIST` in `src/search.rs` is `f64::INFINITY`. Every one of the 100 nearest chunks
  is accepted, however far it is. A search for something that is not in the mailbox still
  returns `limit` results.
- No score comes back. `Hit` and the JSON carry no number, so the Maildir MCP server and
  the model reading its output cannot tell a strong match from filler.

## What to do

### A. A score on every hit

1. Add `score: f64` to `Hit`, between 0 and 1, higher is better. Add `"score"` to each hit
   in `hits_json` (`src/main.rs`), rounded to 3 decimals. Adding a field does not break
   the JSON contract.
2. Use the fused score from brief 2 divided by the best score possible (rank 1 in both
   lists at full weight). So 1.0 means "top of both lists" and about 0.5 means "top of one
   list".
3. Add a top-level `"scorer": "rrf"` next to `"fingerprint"`. Brief 6 will change what the
   score means and set this to `"rerank"`; callers need to be able to tell.
4. Also add `"distance"` to a hit when its best chunk was in the meaning list (omit the
   field otherwise). It is the only number that means the same thing from one query to
   the next, and the owner needs it to pick the cutoff in part B.

Be honest in the README about what the RRF score is: it is derived from ranks, so it says
how a hit compares with the other hits of the same search, not how relevant it is in
absolute terms. The distance cutoff is what removes irrelevant results.

### B. A default distance cutoff

1. Give `MAX_VEC_DIST` a finite default. `chunk_vectors` is a `vec0` table with no
   `distance_metric`, so distances are L2. Voyage vectors are normalised to length 1, so
   L2 distance `d` and cosine similarity `c` are related by `c = 1 - d²/2`. Check that
   Ollama's `bge-m3` vectors are normalised too; if they are not, the default cannot be
   shared and must depend on the provider.
2. The right value depends on the model, and it cannot be found without the real index.
   Start with a loose default that only removes clearly unrelated chunks, keep the
   `MAX_DIST` environment override, and document it in the README's settings table. In
   the pull request, tell the owner how to calibrate it: run a few queries with a known
   answer and a few with none, with `SEARCH_DEBUG=1 RUST_LOG=debug`, and compare the
   logged distances.
3. A chunk that is only in the keyword list has no distance. Keep it only if the keyword
   match was a full match (all terms). This is what stops an exact-word hit such as an
   invoice number from being cut.

### C. `--min-score`

1. Add `--min-score F` to the `search` command and a `min_score: Option<f64>` argument (or
   a field on a small options struct) to `search::search`. Hits below it are dropped. No
   default: without the flag nothing is dropped by score.
2. Reject values outside 0 to 1 with a clear error, as `--limit` does for non-numbers.
3. The web application passes `None`.

### D. Follow-up in the Maildir MCP server (separate repository, separate pull request)

Not part of this change, but write it up in the pull request so it can be handed over:
`semantic_search` should pass a new optional `min_score` argument through as
`--min-score`, return `score` with each result, and say in its tool description that
fewer results than `limit`, or none, is a normal answer.

## Out of scope

The reranker (brief 6). Changing the fusion weights.

## Done when

- `search --json` output has `scorer` at the top level and `score` on every hit; hits are
  in descending score order.
- With `MAX_DIST` set low in a test, far vectors are dropped and a search can return
  fewer than `limit` hits, including none. "no results" is printed in text mode and
  `{"hits": []}` in JSON mode, with exit status 0.
- A keyword-only hit survives the cutoff when all terms matched, and is dropped when
  they did not.
- `--min-score 0.9` returns only hits at or above 0.9; `--min-score 2` is an error.
- `hits_json_has_rfc3339_dates_and_maildir_location` still passes with the new fields.
- README: the JSON example, the meaning of `score`, `scorer` and `distance`, `--min-score`
  and `MAX_DIST`.
