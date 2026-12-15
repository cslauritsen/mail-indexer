# 7. Cleaner snippets from the matching chunk

Part A stands alone. Part B needs brief 5 (it provides each hit's best chunk).

## Problem

The snippet shown with each hit is `messages.snippet`: the first 200 characters of the
cleaned body, stored at indexing time (`parse_file` in `src/main.rs`). Two things are
wrong with it:

- **It is often junk.** Marketing mail starts with a hidden "preheader" padded with
  invisible characters, so the snippet is a run of zero-width characters and
  non-breaking spaces. For HTML-only mail, `strip_html` only removes tags: the contents
  of `<style>` and `<script>` stay in, entities such as `&nbsp;` and `&zwnj;` are not
  decoded, and comments are handled by luck. So snippets show CSS and `&nbsp;&zwnj;`.
- **It is the start of the mail, not the match.** When the query matched the sixth
  paragraph of a newsletter, the snippet still shows the greeting. A reader, or a model
  reading the JSON, cannot see why the mail was returned.

## What to do

### A. Clean text (affects new indexing, and output at search time)

1. Make `strip_html` skip the contents of `<style>`, `<script>` and `<head>`, skip
   comments, and decode entities: the named ones that appear in mail (`&nbsp;`, `&amp;`,
   `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&zwnj;`, `&zwj;`, `&shy;`, common accented
   letters) and numeric ones (`&#8204;`, `&#x200c;`). Write it by hand or use a small,
   well-known crate; say which and why in the pull request.
2. Add a `clean_text` function that removes invisible characters: zero-width space,
   non-joiner and joiner (U+200B to U+200D), word joiner (U+2060), byte order mark
   (U+FEFF), soft hyphen (U+00AD), combining grapheme joiner (U+034F), the directional
   marks (U+200E, U+200F, U+202A to U+202E, U+2066 to U+2069), and other control
   characters except newline and tab. Turn non-breaking and other Unicode spaces into
   plain spaces. Apply it to plain-text bodies as well as stripped HTML: preheaders
   appear in both.
3. Use it in `parse_file` before the snippet is taken and before chunking, so that new
   mail is indexed clean. Mail already in the index keeps its old text until a reindex;
   **do not reindex**, state this in the pull request and let the owner decide.
4. Also apply `clean_text` to the snippet at search time, so that existing indexes
   improve at once without a reindex.

### B. Snippet from the matching chunk

1. In `search`, build the snippet from the text of the hit's best chunk (`chunks.text`
   for `Hit.chunk_id`) instead of `messages.snippet`.
2. Pick the window inside the chunk: find the first position where one of the query's
   keyword terms (the output of `fts_terms`, without the quotes) occurs, comparing in
   lower case with diacritics removed. Start the snippet a few words before it, on a
   word boundary, and take about 200 characters. Put `…` at each end that was cut. If no
   term occurs, as for a hit found by meaning only, take the start of the chunk.
3. Cut on character boundaries, never on bytes; mail is full of multi-byte text.
4. Fall back to `messages.snippet` if the chunk text is empty.
5. No highlighting markup in the snippet. The web application escapes it as plain text
   (`esc(&h.snippet)` in `src/web.rs`) and the MCP server passes it on as text.

The field name stays `snippet` and stays a plain string of about 200 characters, so
neither caller needs to change.

## Out of scope

Reindexing. Changing chunk sizes. Dropping boilerplate such as unsubscribe footers.

## Done when

- Unit tests for `strip_html`: a document with `<style>`, `<script>`, a comment and
  entities yields only the visible text.
- Unit tests for `clean_text`: a preheader padded with `\u{200c}\u{a0}\u{34f}` reduces to
  its visible words; French accented text is unchanged.
- Unit tests for the window: the term in the middle of a long chunk gives a snippet that
  contains it, with `…` at both ends; a query written "evenement" finds "événement"; no
  term gives the start of the chunk; no panic on text made of emoji or accented letters.
- A search test: the matching word is in a message's third chunk, and the hit's snippet
  contains that word.
- The existing snippet-related tests still pass.
