# 2. Weight the keyword list below the meaning list

Do this after brief 1.

## Problem

In step 3 of `search` (`src/search.rs`), both lists add `1 / (60 + rank)` to a chunk's
score. A chunk at rank 1 of the keyword list scores the same as the chunk at rank 1 of the
meaning list. But the two lists are not equally reliable:

- The meaning list is always the 100 nearest chunks to the query.
- The keyword list is only as good as its match level. When every word matched, it is
  strong evidence. When it fell back to "any 2 of 6 words", it is weak, and it still fills
  100 slots.

So weak keyword matches are interleaved one-for-one with good meaning matches.

## What to do

1. Record which match level the keyword search stopped at: `k` words matched out of `n`
   terms.
2. Give the keyword list a weight that depends on `k / n`, and multiply its RRF
   contribution by it. Starting values, as named constants:

   | Match | Weight |
   |---|---|
   | all terms (`k == n`) | 1.0 |
   | most terms (`k / n >= 0.6`) | 0.5 |
   | fewer | list is dropped |

   The meaning list keeps weight 1.0. With these values a full keyword match still lifts a
   chunk that both lists agree on, and a 2-of-6 match no longer contributes at all.
3. Stop the fallback loop once `k / n` goes below the "most terms" line, instead of
   running the query and throwing the result away.
4. Keep the existing rule that a multi-word query never falls back to one word. A
   one-term query (`n == 1`) is a full match and keeps weight 1.0.
5. Move the fusion into a small pure function, for example
   `fuse(lists: &[(&[i64], f64)]) -> Vec<(i64, f64)>`, so it can be unit tested without a
   database. Brief 3 and brief 5 build on it.

The weights are a starting point. Make them easy to change (constants at the top of the
file, with a comment that says what each does), and say in the pull request that the owner
should try them on the real index.

## Out of scope

BM25 column weights, a score cutoff (brief 3), collapsing chunks per message (brief 5).

## Done when

- Unit tests on the fusion function: an id in both lists outranks an id at the same rank
  in one list; with keyword weight 0.5, the meaning list's rank 1 outranks the keyword
  list's rank 1.
- A test on the fallback: with 5 terms where only 2 co-occur in any chunk, the keyword
  list is empty and the results equal the meaning-only results.
- With 2 terms that both match, behaviour is as before (weight 1.0).
- The README paragraph on how search fuses ranks describes the weights.
