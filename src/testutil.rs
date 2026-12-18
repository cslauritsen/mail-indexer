//! Test helpers: a temporary index and fake HTTP servers (no real mailbox, no real API).

use crate::embed::{self, EmbedConfig};
use rusqlite::{params, Connection};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// Starts a fake HTTP server on a free port. `handler` gets the request body and returns
/// the status and body to answer with. Every request body is recorded in the returned list.
pub fn fake_server<F>(handler: F) -> (String, Arc<Mutex<Vec<String>>>)
where
    F: Fn(&str) -> (u16, String) + Send + 'static,
{
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let base = format!("http://{}", server.server_addr().to_ip().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    std::thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let mut body = String::new();
            let _ = req.as_reader().read_to_string(&mut body);
            log.lock().unwrap().push(body.clone());
            let (code, text) = handler(&body);
            let _ = req.respond(tiny_http::Response::from_string(text).with_status_code(code));
        }
    });
    (base, seen)
}

/// A server that accepts each connection and closes it without answering. Returns its
/// base URL and the number of connections it took.
pub fn closing_server() -> (String, Arc<Mutex<usize>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let count = Arc::new(Mutex::new(0));
    let c = count.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            *c.lock().unwrap() += 1;
            drop(stream);
        }
    });
    (base, count)
}

/// Fake Ollama embedding server: every input embeds to `vector`.
pub fn fake_ollama(vector: Vec<f32>) -> String {
    let (base, _) = fake_server(move |body| {
        let n = serde_json::from_str::<serde_json::Value>(body)
            .ok()
            .and_then(|v| v["input"].as_array().map(|a| a.len()))
            .unwrap_or(1);
        let embeddings = vec![vector.clone(); n];
        (
            200,
            serde_json::json!({ "embeddings": embeddings }).to_string(),
        )
    });
    format!("{base}/api/embed")
}

pub fn embed_cfg(dim: usize, url: &str) -> EmbedConfig {
    EmbedConfig {
        provider: "ollama".into(),
        url: url.into(),
        model: "test-model".into(),
        dim,
        api_key: String::new(),
        batch: 8,
    }
}

/// One message for `TestIndex::add`.
pub struct Msg<'a> {
    pub id: &'a str,
    pub folder: &'a str,
    pub date: i64,
    pub from: &'a str,
    pub subject: &'a str,
    /// (chunk text, chunk vector)
    pub chunks: Vec<(String, Vec<f32>)>,
}

impl<'a> Msg<'a> {
    pub fn new(id: &'a str, chunks: Vec<(String, Vec<f32>)>) -> Self {
        Msg {
            id,
            folder: "INBOX",
            date: 1_789_000_000,
            from: "someone@example.com",
            subject: "",
            chunks,
        }
    }
}

/// A temporary index in its own directory, removed on drop.
pub struct TestIndex {
    pub dir: PathBuf,
    pub cfg: EmbedConfig,
    pub conn: Connection,
}

impl TestIndex {
    /// An empty index of `dim`-sized vectors whose queries all embed to `query`.
    pub fn new(query: Vec<f32>) -> Self {
        let dim = query.len();
        let url = fake_ollama(query);
        let cfg = embed_cfg(dim, &url);
        let dir = std::env::temp_dir().join(format!(
            "mail-indexer-t{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("mail.db");
        let conn = crate::open_conn(&db).unwrap();
        conn.execute_batch(&crate::SCHEMA.replace("{DIM}", &dim.to_string()))
            .unwrap();
        crate::check_fingerprint(&conn, &cfg).unwrap();
        TestIndex { dir, cfg, conn }
    }

    pub fn add(&self, m: &Msg) {
        self.conn
            .execute(
                "INSERT INTO messages (id, folder, maildir_name, date_utc, from_addr, from_name, subject, snippet) \
                 VALUES (?1, ?2, ?3, ?4, ?5, '', ?6, ?7)",
                params![
                    m.id,
                    m.folder,
                    format!("{}.M1.host", m.id),
                    m.date,
                    m.from,
                    m.subject,
                    m.chunks.first().map(|c| c.0.chars().take(200).collect::<String>())
                ],
            )
            .unwrap();
        for (n, (text, v)) in m.chunks.iter().enumerate() {
            self.conn
                .execute(
                    "INSERT INTO chunks (msg_id, chunk_no, text) VALUES (?1, ?2, ?3)",
                    params![m.id, n as i64, text],
                )
                .unwrap();
            let cid = self.conn.last_insert_rowid();
            self.conn
                .execute(
                    "INSERT INTO chunks_fts (rowid, text, subject, sender) VALUES (?1, ?2, ?3, ?4)",
                    params![cid, text, m.subject, m.from],
                )
                .unwrap();
            self.conn
                .execute(
                    "INSERT INTO chunk_vectors (rowid, embedding) VALUES (?1, ?2)",
                    params![cid, embed::to_blob(v)],
                )
                .unwrap();
        }
    }
}

impl Drop for TestIndex {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A unit vector in 4 dimensions at `t` radians from (1, 0, 0, 0): larger `t`, farther away.
pub fn at_angle(t: f32) -> Vec<f32> {
    vec![t.cos(), t.sin(), 0.0, 0.0]
}
