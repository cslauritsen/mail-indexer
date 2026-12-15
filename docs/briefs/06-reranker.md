# 6. Voyage reranker

The biggest quality gain after briefs 1 to 3. Do this after briefs 3 and 5.

## Why

The meaning list compares one vector for the query with one vector per chunk. A reranker
reads the query and each candidate text together and scores the pair, which is much more
accurate, but too slow to run over a whole mailbox. So: let the existing search pick
about 30 candidates, then let the reranker put them in order. It costs one small API call
per search.

## What to do

1. Read Voyage's current reranker documentation before writing code, for the endpoint,
   the model names, the request and response fields and the size limits. Do not rely on
   memory for these. Expect a `POST` with `query`, `documents`, `model` and a `top_k`,
   answered with an index and a relevance score per document.
2. Add a `rerank` function beside `embed` in `src/embed.rs` (or a new `src/rerank.rs`).
   Reuse `post_json`, but with a short timeout and at most one retry: `post_json` today
   waits up to 120 seconds and retries 8 times, which is right for indexing and wrong for
   an interactive search.
3. In `search`, after fusion and the cutoffs from brief 3, take the top `RERANK_TOP`
   messages (default 30). For each, send the same text that was embedded for its best
   chunk: `Subject: …\nFrom: … <…>\n\n<chunk text>` (see how `inputs` is built in
   `src/main.rs`). Order the hits by the returned relevance score, then cut to `limit`.
4. `score` on each hit becomes the reranker's relevance score, and the top-level
   `"scorer"` becomes `"rerank"`. `--min-score` applies to this score. Unlike the RRF
   score, this one is comparable between queries, so say in the README that `--min-score`
   is most useful with the reranker on.
5. **Fail open.** If the reranker call fails or times out, log a warning (status code
   only, no text) and return the fused order with `"scorer": "rrf"`. A search must never
   fail because the reranker did.
6. Settings, following how the embedding settings are read in `src/main.rs`:

   | Setting | Default | Meaning |
   |---|---|---|
   | `RERANK_MODEL` | off unless set | Voyage reranker model; empty or unset disables it |
   | `RERANK_URL` | Voyage's rerank endpoint | |
   | `RERANK_TOP` | `30` | Candidates sent |

   It uses `VOYAGE_API_KEY`. It is independent of `EMBED_PROVIDER`: an index built with
   Ollama can still use the Voyage reranker if a key is set. With no key, it is off.
   Add the settings to the README table and to `.env.example`.
7. Add a `rerank` tracing span like the `embed` one, with the candidate count and the
   model, and no text.

## Privacy: this needs the owner's decision, which is why it is off by default

The README says: "The text of your mail is sent to Voyage while indexing. […] Only the
search text is sent when you search." With the reranker on, the text of up to 30 mail
chunks is sent to Voyage on every search. For a Voyage-built index that is text Voyage has
already received. For an Ollama-built index it is the first time any mail text leaves the
machine. Rewrite that README sentence to say exactly this, and keep the reranker off
unless `RERANK_MODEL` is set.

## Out of scope

A local reranker, reranking more than one chunk per message, caching.

## Done when

- Tests against a fake HTTP server (same approach as the fake Ollama server): the
  reranker's order is the order of the results; `score` and `scorer` reflect it; a 500
  or a dropped connection gives the fused order with `scorer: "rrf"` and exit status 0.
- With `RERANK_MODEL` unset, no request is made and the output is identical to before.
- One reranker request per search, with at most `RERANK_TOP` documents.
- README: settings, the privacy paragraph, the changed meaning of `score`.
