//! Crabcode session parser
//!
//! Parses assistant messages from Crabcode's SQLite database:
//! - `~/.local/state/crabcode/data.db` (or `$XDG_STATE_HOME/crabcode/data.db`)
//!
//! Crabcode schema: sessions + messages + workspaces (v2).
//! Token info: `tokens_used` (total), `output_tokens` (output-only).
//! No input/reasoning/cache breakdown or cost per-message.

use super::utils::open_readonly_sqlite;
use super::{normalize_workspace_key, workspace_label_from_key, UnifiedMessage};
use crate::TokenBreakdown;
use rusqlite::params;
use std::path::Path;

pub fn parse_crabcode_sqlite(db_path: &Path) -> Vec<UnifiedMessage> {
    let Some(conn) = open_readonly_sqlite(db_path) else {
        return Vec::new();
    };

    // Try V2 schema (with workspaces join), fall back to V1 (no workspaces)
    let query = r#"
        SELECT
            m.id,
            s.id AS session_id,
            m.timestamp,
            m.tokens_used,
            m.output_tokens,
            m.model,
            m.provider,
            m.agent_mode,
            COALESCE(m.duration_ms, 0),
            COALESCE(w.root_path, NULL)
        FROM messages m
        JOIN sessions s ON s.id = m.session_id
        LEFT JOIN workspaces w ON w.id = s.workspace_id
        WHERE m.role = 'assistant'
          AND (
            COALESCE(m.tokens_used, 0) > 0 OR
            COALESCE(m.output_tokens, 0) > 0
          )
        ORDER BY m.timestamp, m.id
    "#;

    let v1_query = r#"
        SELECT
            m.id,
            s.id AS session_id,
            m.timestamp,
            m.tokens_used,
            m.output_tokens,
            m.model,
            m.provider,
            m.agent_mode,
            COALESCE(m.duration_ms, 0),
            NULL
        FROM messages m
        JOIN sessions s ON s.id = m.session_id
        WHERE m.role = 'assistant'
          AND (
            COALESCE(m.tokens_used, 0) > 0 OR
            COALESCE(m.output_tokens, 0) > 0
          )
        ORDER BY m.timestamp, m.id
    "#;

    let mut stmt = match conn
        .prepare(query)
        .or_else(|_| conn.prepare(v1_query))
    {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };

    let rows = match stmt.query_map(params![], |row| {
        Ok((
            row.get::<_, String>(0)?,          // id
            row.get::<_, i64>(1)?,             // session_id (int)
            row.get::<_, i64>(2)?,             // timestamp (epoch sec)
            row.get::<_, Option<i32>>(3)?,      // tokens_used
            row.get::<_, Option<i64>>(4)?,      // output_tokens
            row.get::<_, Option<String>>(5)?,   // model
            row.get::<_, Option<String>>(6)?,   // provider
            row.get::<_, Option<String>>(7)?,   // agent_mode
            row.get::<_, i64>(8)?,              // duration_ms
            row.get::<_, Option<String>>(9)?,   // workspace root_path
        ))
    }) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };

    let mut messages: Vec<UnifiedMessage> = Vec::new();

    for row_result in rows {
        let (id, session_id, timestamp, tokens_used, output_tokens, model, provider, agent_mode, duration_ms, workspace_root) =
            match row_result {
                Ok(r) => r,
                Err(_) => continue,
            };

        let model_id = match model {
            Some(ref m) if !m.trim().is_empty() => m.clone(),
            _ => continue,
        };

        let provider_id = provider
            .as_deref()
            .filter(|p| !p.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| "crabcode".to_string());

        let total = tokens_used.unwrap_or(0).max(0) as i64;
        let output = output_tokens.unwrap_or(0).max(0);
        // Crabcode doesn't separately track input — treat total - output as input
        let input = (total - output).max(0);

        let agent = agent_mode.filter(|a| !a.trim().is_empty());
        let session_str = session_id.to_string();

        let mut unified = UnifiedMessage::new_with_agent(
            "crabcode",
            model_id,
            provider_id,
            session_str,
            timestamp,
            TokenBreakdown {
                input,
                output,
                cache_read: 0,
                cache_write: 0,
                reasoning: 0,
            },
            0.0, // No per-message cost in crabcode schema
            agent,
        );

        if duration_ms > 0 {
            unified.duration_ms = Some(duration_ms);
        }
        unified.dedup_key = Some(id);

        let ws_key = workspace_root
            .as_deref()
            .filter(|r| !r.trim().is_empty())
            .and_then(normalize_workspace_key);
        let ws_label = ws_key.as_deref().and_then(workspace_label_from_key);
        unified.set_workspace(ws_key, ws_label);

        messages.push(unified);
    }

    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    fn create_crabcode_v1_db(db_path: &Path) -> Connection {
        let conn = Connection::open(db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_identifier TEXT NOT NULL,
                name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                parts TEXT NOT NULL DEFAULT '[]',
                timestamp INTEGER NOT NULL,
                tokens_used INTEGER DEFAULT 0,
                model TEXT,
                provider TEXT,
                agent_mode TEXT,
                duration_ms INTEGER DEFAULT 0,
                output_tokens INTEGER,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );",
        )
        .unwrap();
        conn
    }

    fn create_crabcode_v2_db(db_path: &Path) -> Connection {
        let conn = create_crabcode_v1_db(db_path);
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS workspaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                root_path TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL
            );
            ALTER TABLE sessions ADD COLUMN workspace_id INTEGER;",
        )
        .unwrap();
        conn
    }

    #[test]
    fn test_parse_crabcode_basic_message() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("data.db");
        let conn = create_crabcode_v1_db(&db_path);

        conn.execute(
            "INSERT INTO sessions (id, session_identifier, name) VALUES (?1, ?2, ?3)",
            params![1, "ses_abc", "My Session"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages (id, session_id, role, timestamp, tokens_used, output_tokens, model, provider, agent_mode)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params!["msg_001", 1, "assistant", 1700000000, 1200, 500, "claude-sonnet-4", "anthropic", "craft"],
        )
        .unwrap();
        drop(conn);

        let messages = parse_crabcode_sqlite(&db_path);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].client, "crabcode");
        assert_eq!(messages[0].model_id, "claude-sonnet-4");
        assert_eq!(messages[0].provider_id, "anthropic");
        assert_eq!(messages[0].tokens.input, 700); // total - output
        assert_eq!(messages[0].tokens.output, 500);
        assert_eq!(messages[0].agent.as_deref(), Some("craft"));
        assert_eq!(messages[0].dedup_key.as_deref(), Some("msg_001"));
    }

    #[test]
    fn test_parse_crabcode_skips_non_assistant() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("data.db");
        let conn = create_crabcode_v1_db(&db_path);

        conn.execute(
            "INSERT INTO sessions (id, session_identifier, name) VALUES (?1, ?2, ?3)",
            params![1, "ses_001", "Session"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages (id, session_id, role, timestamp, tokens_used, model)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params!["msg_user", 1, "user", 1700000000, 0, "claude-sonnet-4"],
        )
        .unwrap();
        drop(conn);

        let messages = parse_crabcode_sqlite(&db_path);
        assert_eq!(messages.len(), 0);
    }

    #[test]
    fn test_parse_crabcode_skips_zero_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("data.db");
        let conn = create_crabcode_v1_db(&db_path);

        conn.execute(
            "INSERT INTO sessions (id, session_identifier, name) VALUES (?1, ?2, ?3)",
            params![1, "ses_001", "Session"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages (id, session_id, role, timestamp, tokens_used, output_tokens, model)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params!["msg_zero", 1, "assistant", 1700000000, 0, 0, "claude-sonnet-4"],
        )
        .unwrap();
        drop(conn);

        let messages = parse_crabcode_sqlite(&db_path);
        assert_eq!(messages.len(), 0);
    }

    #[test]
    fn test_parse_crabcode_v2_with_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("data.db");
        let conn = create_crabcode_v2_db(&db_path);

        conn.execute(
            "INSERT INTO workspaces (id, root_path, display_name) VALUES (?1, ?2, ?3)",
            params![10, "/Users/alice/rust-project", "rust-project"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO sessions (id, session_identifier, name, workspace_id) VALUES (?1, ?2, ?3, ?4)",
            params![1, "ses_abc", "Session", 10],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages (id, session_id, role, timestamp, tokens_used, model, provider)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params!["msg_002", 1, "assistant", 1700000000, 100, "gpt-5", "openai"],
        )
        .unwrap();
        drop(conn);

        let messages = parse_crabcode_sqlite(&db_path);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].workspace_key.as_deref(), Some("/Users/alice/rust-project"));
        assert_eq!(messages[0].workspace_label.as_deref(), Some("rust-project"));
    }

    #[test]
    fn test_parse_crabcode_duration_ms() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("data.db");
        let conn = create_crabcode_v1_db(&db_path);

        conn.execute(
            "INSERT INTO sessions (id, session_identifier, name) VALUES (?1, ?2, ?3)",
            params![1, "ses_001", "Session"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO messages (id, session_id, role, timestamp, tokens_used, model, duration_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params!["msg_dur", 1, "assistant", 1700000000, 500, "claude-sonnet-4", 2500],
        )
        .unwrap();
        drop(conn);

        let messages = parse_crabcode_sqlite(&db_path);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].duration_ms, Some(2500));
    }
}
