# 4. Apply filters inside the queries

Independent of the other briefs, but touches the same two queries; do it in order.

## Problem

The date, sender and folder filters are applied in step 4 of `search` (`src/search.rs`),
after each list has already been cut to its best 100 chunks over the *whole* mailbox. A
narrow search, such as one small folder or one week three years ago, only finds a mail if
one of its chunks happens to be in the global top 100. Often none is, and the search
returns nothing or one stray result although good matches exist in that folder.

## What to do

Make both queries return the best 100 chunks *among the chunks that pass the filters*.
When no filter is set, keep today's queries unchanged.

### Keyword list

Join inside the FTS query, keeping the BM25 order:

```sql
SELECT f.rowid FROM chunks_fts f
JOIN chunks c   ON c.id = f.rowid
JOIN messages m ON m.id = c.msg_id
WHERE chunks_fts MATCH ?1 AND <filters on m>
ORDER BY bm25(chunks_fts) LIMIT 100
```

### Meaning list

`vec0` nearest-neighbour queries cannot join. Two ways to filter them without changing
the schema; the repository pins `sqlite-vec` 0.1.9, check its documentation for both:

- **Exact scan over the filtered chunks.** Select the chunk ids that pass the filters,
  then order them by `vec_distance_L2(embedding, ?1)` and take 100. Exact, simple, and
  fast when the filter is narrow. Slow when it is wide, since it reads every vector that
  passes (for example "everything since 2015").
- **`rowid IN (...)` inside the KNN query**, which `vec0` accepts as a pre-filter.

Recommended: count the chunks that pass the filters first. Under a threshold (start at
20,000, a named constant) use the exact scan. Over it, the filter is wide enough that the
global top 100 is unlikely to miss, so run the KNN query with a larger `k` (for example
500) and keep today's post-filter. Measure both paths on an index of realistic size and
put the timings in the pull request; generate a synthetic index for this (random unit
vectors are fine), do not ask for a real one.

Do not add metadata or partition columns to `chunk_vectors`. That would work, but it
changes `schema.sql` and forces a full reindex. Mention it in the pull request as a later
option if the measurements are poor.

### Keep

- One place that builds the filter SQL and its parameters, used by both queries and by
  the final lookup, so the three cannot drift apart.
- The filter semantics exactly as they are: `from` inclusive, `to` exclusive, sender is a
  case-insensitive substring of address or name with `LIKE` wildcards escaped
  (`escape_like`), folder is an exact match.
- The final per-hit lookup may keep its filter clause as a safety net.
- All values go in as bound parameters. Nothing from the query or the filters is
  formatted into SQL text.

## Out of scope

Schema changes, new filters, ranking changes.

## Done when

- A test index with at least 150 chunks in `INBOX` that all match the query better than
  one chunk in `.Church`: searching with `--folder .Church` returns the `.Church` message.
  This fails on today's code. Same test shape for a date range and for a sender.
- Searches without filters return the same hits in the same order as before the change.
- `read_only_search_filters_by_folder` still passes, and search still works on a database
  opened read-only.
- The README paragraph that says filters are applied after fusion is corrected.
