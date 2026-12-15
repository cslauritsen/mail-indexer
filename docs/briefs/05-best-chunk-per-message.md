# 5. One entry per message before fusion

Do this after brief 2.

## Problem

Messages are split into up to 8 chunks, and each chunk competes on its own in both lists.
The search only collapses chunks to messages at the very end, after fusion. That has
three effects:

- **Long mails get extra chances.** A newsletter has 8 chunks and so 8 tries at landing
  near the top; a three-line reply has one.
- **Long mails crowd the lists.** One newsletter can hold 8 of the 100 slots in a list,
  pushing other messages out before fusion even starts.
- **Agreement between the lists is missed.** If the meaning list likes chunk 2 of a mail
  and the keyword list likes chunk 5 of the same mail, the two scores are never added,
  because fusion is keyed by chunk id. A mail that both lists agree on can rank below a
  mail that only one list found.

## What to do

1. After each list is fetched, map its chunk ids to message ids (one query per list, or
   return `msg_id` from the list queries by joining `chunks`).
2. Collapse each list to one entry per message: keep the message's best-ranked chunk and
   drop its other chunks. The ranks used in the fusion are the ranks *after* collapsing,
   so the list has no gaps.
3. Fuse by message id. For each message remember its best chunk, taking the meaning
   list's chunk when the message is in both. Brief 7 uses it for the snippet and brief 6
   sends it to the reranker; add it to `Hit` as `chunk_id` (not to the JSON).
4. Because collapsing shrinks the lists, raise the number of chunks fetched per list
   (`KNN_K`, today 100) to 200 so that each list still holds a useful number of messages.
5. The end of `search` then needs no `seen` set; it looks up one message per fused entry.

## Out of scope

Changing how mail is chunked, or `MAX_CHUNKS`. Penalising long mails beyond removing
their extra entries.

## Done when

- Test: message A has 8 chunks that all match the query fairly well; messages B and C
  have one chunk each that match slightly less well than A's best. All three are
  returned, A once, and B and C are not pushed down by A's other chunks.
- Test: message D is in the meaning list through one chunk and in the keyword list
  through a different chunk; message E is in the meaning list only, one rank above D. D
  ranks above E. This fails on today's code.
- Each message appears at most once in the results.
- If brief 3 has landed: scores are still between 0 and 1 and in descending order.
