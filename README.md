# mail-indexer

Indexes a Dovecot Maildir into one SQLite file (FTS5 for exact words, sqlite-vec for meaning),
searches it with hybrid ranking (Reciprocal Rank Fusion), and serves a small web application
behind Cloudflare Access (or with its own Google sign-in). Natural-language questions such as "the church treasurer's email about the
September invoice" are understood by the Claude API.

## Requirements

- Rust toolchain and a C compiler (SQLite and sqlite-vec are built from source)
- A [Voyage AI](https://www.voyageai.com) API key for embeddings (hosted, nothing to run locally).
  A local Ollama server with `bge-m3` still works as an alternative.
- For the web application: a Cloudflare Access application (or a Google OAuth client), and
  optionally an Anthropic API key

## Command line

```
export MAILDIR=/var/mail/chad/Maildir
export DB=/var/lib/mail-index/mail.db
export VOYAGE_API_KEY=...

mail-indexer index                      # first run embeds everything; later runs are incremental
mail-indexer search "facture de septembre du trésorier" --from 2026-09-01 --to 2026-10-01
mail-indexer search "facture" --folder .Church --json   # machine-readable, see below
mail-indexer status                     # can the index be searched with these settings?
mail-indexer show a3f9c1d2e4b5          # id prefix as printed by search
mail-indexer reset --yes                # empty the index (needed when the embedding model changes)
```

| Variable | Default | Meaning |
|---|---|---|
| `MAILDIR` | | Maildir root (required for `index`, `show`, `serve`) |
| `DB` | `mail-index.db` | SQLite file |
| `SKIP_FOLDERS` | | Folders to ignore, e.g. `.Junk,.Trash` |
| `VOYAGE_API_KEY` | | Selects the `voyage` provider when set |
| `EMBED_PROVIDER` | `voyage` if a key is set, else `ollama` | `voyage` or `ollama` |
| `EMBED_MODEL` | `voyage-4` (`bge-m3` for ollama) | Embedding model |
| `EMBED_DIM` | `1024` | Vector size; must be supported by the model |
| `EMBED_URL` | Voyage API (`http://localhost:11434/api/embed` for ollama) | Endpoint |
| `EMBED_BATCH` | `64` | Texts per embedding request |
| `MAX_DIST` | `1.3` | Search: chunks farther than this from the query (L2 distance) are dropped, see below |
| `RERANK_MODEL` | off | Voyage reranker model, e.g. `rerank-2.5`. Empty or unset: no reranking. Needs `VOYAGE_API_KEY`; read the privacy note below first |
| `RERANK_URL` | `https://api.voyageai.com/v1/rerank` | Reranker endpoint |
| `RERANK_TOP` | `30` | Candidates sent to the reranker per search (also the most hits a search returns with it on) |

`search` and `status` open the database read-only and never create it. Search filters:
`--from` and `--to` (`YYYY-MM-DD` or `YYYY-MM-DD HH:MM:SS` in UTC, `--to` exclusive), `--sender`,
`--folder` (as stored: `INBOX` or a Maildir++ name such as `.Church`) and `--limit`.
`--min-score F` (0 to 1) drops hits whose `score` is below `F`; without it nothing is dropped
by score. A search can return fewer hits than `--limit`, or none (`no results`, or
`"hits": []` with `--json`); that is a normal answer, with exit status 0.

`search --json` prints one JSON object for other programs (the Maildir MCP server uses it).
Put `--` before untrusted search text so that it is never read as an option
(`mail-indexer search --json --limit 5 -- "$QUERY"`):

```json
{"fingerprint": "voyage:voyage-4:1024", "scorer": "rrf",
 "hits": [{"id": "a3f9…", "folder": ".Church", "maildir_name": "1797220343.M336929P1206013.localhost,S=23114,W=23470",
           "date": "2026-09-14T10:02:03Z", "from_name": "…", "from_addr": "…", "subject": "…", "snippet": "…",
           "score": 0.742, "distance": 0.8213}]}
```

`folder` plus `maildir_name` (the filename without its `:2,FLAGS` suffix) locate the file.
Hits are in descending `score` order. Fields may be added in later versions; none is renamed
or removed.

- `scorer` says what `score` means. `"rerank"` (reranker on, see below): the reranker's
  relevance score for the query and the hit's text, read together. It is comparable from one
  query to the next, so `--min-score` is most useful with the reranker on. `"rrf"`: the
  fused rank score divided by the best one possible, so 1.0 means "first in both the meaning
  and the keyword list" and about 0.5 "first in one of them". It is derived from ranks: it
  says how a hit compares with the other hits of the same search, not how relevant it is in
  absolute terms. A weak search still has a top hit near 0.5. If the reranker is on but fails or times out, the search still answers,
  in the fused order with `"scorer": "rrf"`.
- `snippet` is about 200 characters of plain text from the part of the mail that matched:
  it starts a few words before the first search word (compared without case or accents),
  or at the start of the best-matching chunk when the hit was found by meaning alone. `…`
  marks a cut end. No markup.
- `distance` is the L2 distance between the query vector and the hit's best chunk (0 is
  identical; vectors are unit length, so cosine similarity = 1 − distance²/2). It is present
  only when that chunk was found by meaning, and it is the number that means the same thing
  from one query to the next.
- What removes unrelated results is the distance cutoff `MAX_DIST` (default 1.3, cosine
  similarity about 0.15, which only drops clearly unrelated chunks). A chunk found only by
  its words has no distance; it is kept only when every search word matched (an invoice
  number, for example). The right value depends on the embedding model. To calibrate it,
  run a few queries with a known answer and a few that have none with
  `SEARCH_DEBUG=1 RUST_LOG=debug` (logs the first 30 distances, never the text) or read
  `distance` in `--json`, and set `MAX_DIST` between the two groups.
`status --json` reports `ok`, `error`, both fingerprints, the message count and the last indexing
time without calling the embedding API, and exits non-zero when the index cannot be searched.

Vectors from different models cannot be compared. The index remembers which provider, model and
size built it and refuses to run with other settings; run `reset --yes` and then `index` to
rebuild. An index created by an earlier version (ollama, `bge-m3`) is recognised automatically.

### Voyage notes

- Without a payment method Voyage limits accounts to 3 requests and 10,000 tokens per minute,
  which makes the first indexing of a real mailbox impractical. Adding a payment method raises
  the limits to tier 1, and the first 200 million tokens are still free.
- Requests are batched and retried on HTTP 429/5xx, honouring `Retry-After`. If a run stops, run
  `index` again: it resumes where it stopped.
- The text of your mail is sent to Voyage while indexing. Read their terms and data-use settings
  first. When you search, only the search text is sent, unless the reranker is on.
- The reranker is off unless `RERANK_MODEL` is set. With it on, every search also sends the
  search text and the text of up to `RERANK_TOP` (30) mail chunks, with their subject and
  sender, to Voyage. For an index built with Voyage that is text Voyage has already received.
  For an index built with Ollama it is the first time any mail text leaves the machine.
  It uses `VOYAGE_API_KEY` and works with either embedding provider.
- The reranker lets the hybrid search pick its best `RERANK_TOP` candidates and puts them in
  order by reading the query with each one (one small API call per search, 8-second timeout,
  one retry). The request format follows Voyage's rerank API (`query`, `documents`, `model`,
  `top_k`; answers carry `index` and `relevance_score`).

## Web application

```
export CF_ACCESS_TEAM_DOMAIN=yourteam.cloudflareaccess.com
export CF_ACCESS_AUD=...                # the Access application's AUD tag
export ALLOWED_EMAILS=you@example.com,partner@example.com
export ANTHROPIC_API_KEY=...            # optional: enables natural-language interpretation
mail-indexer serve                      # listens on 127.0.0.1:8080
```

| Variable | Default | Meaning |
|---|---|---|
| `AUTH_MODE` | `cloudflare_jwt` | `cloudflare_jwt`: trust the token Cloudflare Access adds to each request. `google_oidc`: Google sign-in in the application |
| `ALLOWED_EMAILS` | | Comma-separated addresses that may use the application (checked in both modes) |
| `CF_ACCESS_TEAM_DOMAIN` | | `cloudflare_jwt`: team domain, e.g. `yourteam.cloudflareaccess.com` |
| `CF_ACCESS_AUD` | | `cloudflare_jwt`: Application Audience (AUD) tag of the Access application |
| `BASE_URL` | | `google_oidc`: public URL, no trailing slash. Used for the Google redirect URI |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | | `google_oidc`: Google OAuth client |
| `LISTEN` | `127.0.0.1:8080` | Address to bind |
| `ANTHROPIC_API_KEY` | | Enables the "understand the sentence with Claude" option |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Model used to interpret questions |

The web application only reads the index. `deploy/` has systemd units that keep it current:

```
sudo cp deploy/mail-indexer*.{service,path,timer} /etc/systemd/system/
sudo chown -R csl /var/lib/mail-index
sudo systemctl daemon-reload
sudo systemctl enable --now mail-indexer.service mail-indexer-index.path mail-indexer-index.timer
```

Or let Ansible do it (see `deploy/ansible/playbook.yml`): build the binary into `./dist`, copy
`deploy/ansible/inventory.example.ini` to `inventory.ini`, then run
`ansible-playbook -i deploy/ansible/inventory.ini deploy/ansible/playbook.yml`. The first run
installs a template `/etc/mail-indexer.env` and stops; fill in the secrets and run it again.

`mail-indexer-index.path` runs `index` about 10 seconds after mail lands in `INBOX/new`; the timer
runs it every 15 minutes to pick up moves, deletions and other folders. Both start the same
service, and systemd never runs two copies at once. Add a `PathChanged=` line for each extra
folder you want indexed quickly.

`index` refuses to remove more than 20% of the indexed messages in one run (when at least 10
would go): a renamed Maildir or lost permissions look like mass deletion. It exits with an
error and removes nothing; check `MAILDIR`, or run `index --force` if the deletion is real.

Run `index` and `serve` as the same user: SQLite's write-ahead log needs write access to the
database directory even for readers.

### Logging and tracing

Logs go to stderr (stdout is command output). Traces are exported over OTLP when configured.
Everything is set from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `RUST_LOG` | `info` | Log filter, e.g. `debug` or `mail_indexer=debug,warn` |
| `LOG_FORMAT` | `text` | `json` for one JSON object per line |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | | OTLP/HTTP collector, e.g. `http://localhost:4318`. Setting it (or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) turns trace export on |
| `OTEL_SERVICE_NAME` | `mail-indexer` | Service name on the traces |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | parent-based, always on | Sampling, e.g. `parentbased_traceidratio` and `0.1` |
| `OTEL_EXPORTER_OTLP_HEADERS` | | Auth headers for a hosted collector |
| `OTEL_TRACES_EXPORTER` | | `none` disables export even if an endpoint is set |

Only OTLP over HTTP/protobuf is supported (not gRPC). Each web request is a span
(`http.request`, with method, path and status; the query string is left out) containing the
`search`, `embed`, `rerank` and `interpret` spans. Search text and mail content are never recorded,
only lengths and counts. Spans are flushed when a command exits.

### Cloudflare Access setup (`AUTH_MODE=cloudflare_jwt`)

1. In Zero Trust, add a self-hosted Access application for the hostname, with a policy that
   lets in your addresses (any identity provider works, Google included).
2. Copy its **Application Audience (AUD) tag** into `CF_ACCESS_AUD`, and your team domain
   (Zero Trust → Settings, "Team name and domain"; it is also the host of the Access login
   page) into `CF_ACCESS_TEAM_DOMAIN`.
3. Put the same addresses in `ALLOWED_EMAILS`: the application checks them again.

The "Déconnexion" button goes to `/cdn-cgi/access/logout`, which ends the Access session.

### Google setup (`AUTH_MODE=google_oidc`)

1. In the Google Cloud console, create an OAuth client of type **Web application**.
2. Add the authorized redirect URI `https://<your host>/auth/callback` (it must equal
   `BASE_URL` + `/auth/callback`).
3. On the consent screen, use scopes `openid` and `email`. While the app is in "Testing",
   list your addresses as test users.

### Cloudflare Tunnel

Point a public hostname at the local listener, for example in `config.yml`:

```yaml
ingress:
  - hostname: mail.example.com
    service: http://127.0.0.1:8080
  - service: http_status:404
```

`deploy/mail-indexer.service` is a systemd unit that reads its settings and secrets from
`/etc/mail-indexer.env` (see `.env.example`; keep that file readable by root only).

### Security notes

- With `cloudflare_jwt`, every request must carry a `Cf-Access-Jwt-Assertion` token signed with
  one of the team's keys (RS256, keys fetched from `<team>/cdn-cgi/access/certs` and refreshed
  hourly or when an unknown key id appears, at most every 30 seconds). Issuer, audience,
  expiry and not-before (60 seconds of leeway) are checked, and the email must be in
  `ALLOWED_EMAILS`. Requests that did not pass through Access, including ones from other
  processes on the server, are refused and logged. There is no session in the application.
- With `google_oidc`, only the Google accounts in `ALLOWED_EMAILS` get in, and only with a verified address.
  Sign-in uses the authorization code flow with PKCE, `state` and `nonce`.
- The ID token comes straight from Google's token endpoint over TLS, so its signature is not
  checked (OpenID Connect Core 3.1.3.7, step 6). Issuer, audience, expiry, nonce and
  `email_verified` are checked.
- Sessions live in memory (cookie: `HttpOnly`, `SameSite=Lax`, `Secure` under https, 12 hours).
  Restarting the server signs everyone out.
- Pages ship a strict Content-Security-Policy and no JavaScript. Mail is shown as escaped text.
- Only the question text is sent to Anthropic, never mail content. The Claude step is optional.

## How it works

- Message id = sha256(Message-ID), falling back to sha256(raw file). Location is stored as
  (folder, filename without the `:2,FLAGS` suffix), so flag changes do not matter.
- `index` adds new files, updates the folder when a message moved, and removes messages
  whose file is gone.
- HTML-only mail is turned into text without the contents of `<style>`, `<script>`, `<head>`
  and comments, with entities such as `&nbsp;` and `&#8204;` decoded. Invisible characters
  (zero-width and directional marks, soft hyphens, the padding of marketing "preheaders")
  are removed and non-breaking spaces become plain spaces, in plain-text mail too. Mail
  indexed before this cleaning keeps its old text until the index is rebuilt
  (`reset --yes`, then `index`); its snippets are cleaned when shown.
- Quoted replies and signatures are dropped before chunking (about 1200 characters, at most
  8 chunks per message). Subject and sender are added to the text that gets embedded.
- Search runs a vector query and an FTS5 query (200 chunks each), collapses each list to
  one entry per message (its best chunk), and fuses the ranks by message: a long mail gets
  one try, not one per chunk, and a mail that the two lists find through different chunks
  adds both scores. The date, sender and folder filters apply inside both queries, so each
  returns its best 200 chunks among the mail that passes them, and a narrow search (one small folder, one
  week years ago) finds its matches even when they are nowhere near the top of the whole
  mailbox. The vector query hands the passing chunks to sqlite-vec as a `rowid IN (…)`
  pre-filter, which stays exact. The fusion is weighted Reciprocal Rank Fusion:
  rank r of a list adds weight / (60 + r). The meaning list has weight 1. The keyword list
  first requires every search word (weight 1); if nothing matches it steps down to "most"
  of the words, at least 60% of them (weight 0.5), and stops there: a weaker keyword match
  is not used and the meaning list decides alone. Vector hits beyond `MAX_DIST` are dropped
  first, and a keyword-only hit needs a full match. The weights are constants at the top of
  `src/search.rs`. The FTS5 query leaves out English and French
  function words ("the", "how", "les", "pour", "où", …) and words addressed to the search
  box ("find", "email", "trouve", "courriel", …), compared without case or accents; when
  more than 8 words remain it keeps the 8 longest. A query made only of such words is
  searched by meaning alone. Filters typed in the form win over those that
  Claude infers from the question.

## Known limits

- The same Message-ID in two folders (copies) counts as one message; its stored location
  flips between the copies on each run. Harmless, but noisy.
- `show` and the web viewer scan the folder to find the file; fine for a personal mailbox.
- Attachments are not indexed; only the text and HTML bodies.
- Sessions are not shared between processes and are lost on restart.
- Not done yet: a `thread` view (follow In-Reply-To/References) and the `search@` Sieve
  handler. The Maildir MCP server offers semantic search by running `search --json`.

## Build for Intel Ubuntu 22.04 LTS

Cross-compile on the Mac, without Docker or emulation, into `dist/mail-indexer`:

```sh
brew install zig && cargo install cargo-zigbuild --locked   # once
make linux
```

zig acts as the C cross-compiler for SQLite, sqlite-vec and ring, and links against
glibc 2.35, so the binary runs on Ubuntu 22.04 and later.

The `Dockerfile` remains as an alternative:

```sh
docker buildx build --platform linux/amd64 --output type=local,dest=./dist .
```
