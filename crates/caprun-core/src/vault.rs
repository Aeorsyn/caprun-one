use rusqlite::{params, Connection};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize)]
pub struct AuditEntry {
    pub id: i64,
    pub ts: u64,
    pub tier: String,
    pub action: String,
    pub detail: String,
    pub chain_hash: String,
}

#[derive(Clone)]
pub struct HashVault {
    db: Arc<Mutex<Connection>>,
}

impl HashVault {
    pub fn open(db_path: &Path) -> Self {
        if let Some(p) = db_path.parent() {
            let _ = fs::create_dir_all(p);
        }
        let conn = Connection::open(db_path)
            .unwrap_or_else(|_| Connection::open_in_memory().expect("in-memory sqlite"));
        let _ = conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA busy_timeout=4000;
             CREATE TABLE IF NOT EXISTS audit_chain (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts INTEGER NOT NULL,
                 tier TEXT NOT NULL,
                 action TEXT NOT NULL,
                 detail TEXT NOT NULL,
                 prev_hash TEXT NOT NULL,
                 chain_hash TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_ac_ts ON audit_chain(ts DESC);",
        );
        Self { db: Arc::new(Mutex::new(conn)) }
    }

    pub fn append(&self, tier: &str, action: &str, detail: &str) -> String {
        let Ok(conn) = self.db.lock() else { return String::new() };
        let ts = now_s();
        let prev: String = conn
            .query_row("SELECT chain_hash FROM audit_chain ORDER BY id DESC LIMIT 1", [], |r| r.get(0))
            .unwrap_or_else(|_| "GENESIS".into());
        let line = format!("{prev}|{ts}|{tier}|{action}|{detail}");
        let chain_hash = sha256_hex(line.as_bytes());
        let _ = conn.execute(
            "INSERT INTO audit_chain (ts, tier, action, detail, prev_hash, chain_hash) VALUES (?1,?2,?3,?4,?5,?6)",
            params![ts as i64, tier, action, detail, prev, chain_hash],
        );
        chain_hash
    }

    pub fn recent(&self, limit: usize) -> Vec<AuditEntry> {
        let Ok(conn) = self.db.lock() else { return Vec::new() };
        let Ok(mut stmt) = conn.prepare(
            "SELECT id, ts, tier, action, detail, chain_hash FROM audit_chain ORDER BY id DESC LIMIT ?1",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![limit.clamp(1, 100) as i64], |r| {
            Ok(AuditEntry {
                id: r.get(0)?,
                ts: r.get::<_, i64>(1)? as u64,
                tier: r.get(2)?,
                action: r.get(3)?,
                detail: r.get(4)?,
                chain_hash: r.get(5)?,
            })
        }) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn now_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
