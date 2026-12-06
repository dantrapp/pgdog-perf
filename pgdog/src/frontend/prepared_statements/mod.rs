//! Prepared statements cache.

use std::{collections::HashMap, sync::Arc};

use bytes::Bytes;
use once_cell::sync::Lazy;
use parking_lot::RwLock;

use crate::{
    config::PreparedStatementsLevel,
    frontend::router::parser::rewrite::statement::{offset::OffsetPlan, plan::BindParams},
    net::{Parse, Prepare, ProtocolMessage},
};

mod cache_key;
mod cached_statement;
pub(crate) mod error;
pub(crate) mod global_cache;
mod maintenance;
mod prelude;
pub(crate) mod rewrite;
pub(crate) mod statement;

pub(crate) use cache_key::CacheKey;
pub(crate) use cached_statement::global_name;
pub(crate) use cached_statement::{CachedStmt, Counter};
pub(crate) use error::Error;
pub(crate) use global_cache::GlobalCache;
// Maintenance tasks are spawned in main.rs.
pub(crate) use maintenance::*;
pub(crate) use rewrite::Rewrite;
pub(crate) use statement::{PreparedPlan, Statement, StatementType};

static CACHE: Lazy<PreparedStatements> = Lazy::new(PreparedStatements::default);

#[derive(Clone, Debug)]
pub(super) struct LocalEntry {
    name: String,
    cstr: Bytes,
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedStatements {
    pub(super) global: Arc<RwLock<GlobalCache>>,
    // mapping the client statement name -> __pgdog__ name + pre-encoded C-string from global cache
    pub(super) local: HashMap<String, LocalEntry>,
    pub(super) level: PreparedStatementsLevel,
    pub(super) memory_used: usize,
}

impl Default for PreparedStatements {
    fn default() -> Self {
        Self {
            global: Arc::new(RwLock::new(GlobalCache::default())),
            local: HashMap::default(),
            level: PreparedStatementsLevel::Extended,
            memory_used: 0,
        }
    }
}

impl PreparedStatements {
    /// New shared prepared statements cache instance.
    ///
    /// Has access to the global cache singleton.
    ///
    pub(crate) fn new() -> Self {
        CACHE.clone()
    }

    /// Get global prepared statements cache singleton.
    pub(crate) fn global() -> Arc<RwLock<GlobalCache>> {
        Self::new().global.clone()
    }

    pub(crate) fn cross_shard_variant(name: &str, query: &str) -> Option<String> {
        let cache = Self::global();
        // Existing variants are the hot path; only creation needs the global
        // write lock.
        if let Some(variant) = cache.read().existing_cross_shard_variant_name(name) {
            return Some(variant);
        }

        cache.write().cross_shard_variant(name, query)
    }

    /// Rewrite extended protocol messages to use global names. This allows multiple
    /// clients to re-use the same statement prepared on a Postgres server.
    ///
    /// # Arguments
    ///
    /// * `message`: Any protocol message. Unsupported messages are not rewritten.
    ///
    pub(crate) fn maybe_rewrite(&mut self, message: &mut ProtocolMessage) -> Result<(), Error> {
        let mut rewrite = Rewrite::new(self);
        rewrite.rewrite(message)?;
        Ok(())
    }

    /// Register prepared statement with the global cache and rewrite it
    /// to use the globally unique name.
    ///
    /// # Arguments
    ///
    /// * `parse`: [`Parse`] message. It will be renamed in-place.
    ///
    pub(super) fn insert(&mut self, parse: &mut Parse) {
        let reuse = {
            let existing_global = self.local.get(parse.name()).map(|e| e.name.as_str());
            self.global.read().try_reuse_read(parse, existing_global)
        };

        if let Some((global_name, cstr, action)) = reuse {
            match action {
                global_cache::ReuseAction::SameLocal => {
                    parse.rename_bytes(cstr);
                    return;
                }
                global_cache::ReuseAction::Done => {
                    self.update_local_in_place(parse.name(), &global_name, cstr.clone(), false);
                    parse.rename_bytes(cstr);
                    return;
                }
                global_cache::ReuseAction::NeedCloseOld => {
                    if let Some(old_name) =
                        self.update_local_in_place(parse.name(), &global_name, cstr.clone(), true)
                    {
                        self.global.write().close(&old_name);
                    }
                    parse.rename_bytes(cstr);
                    return;
                }
            }
        }

        let (_new, name) = { self.global.write().insert(parse) };
        let key = parse.name();
        let cstr = crate::net::messages::c_string_bytes(&name);
        self.insert_internal(key, &name, cstr.clone());
        parse.rename_bytes(cstr);
    }

    /// Update `self.local` in place without allocating a new key or value `String`
    /// when `local` already exists. Only clones and returns the previous global name
    /// when `need_prev` is true.
    fn update_local_in_place(
        &mut self,
        local: &str,
        global: &str,
        cstr: Bytes,
        need_prev: bool,
    ) -> Option<String> {
        if let Some(entry) = self.local.get_mut(local) {
            let old_mem = str_mem(&entry.name);
            let prev = need_prev.then(|| entry.name.clone());
            entry.name.clear();
            entry.name.push_str(global);
            entry.cstr = cstr;
            self.memory_used = self.memory_used.saturating_sub(old_mem) + str_mem(global);
            prev
        } else {
            self.memory_used += str_mem(local) + str_mem(global);
            self.local.insert(
                local.to_owned(),
                LocalEntry {
                    name: global.to_owned(),
                    cstr,
                },
            );
            None
        }
    }

    fn insert_internal(&mut self, local: &str, global: &str, cstr: Bytes) {
        if let Some(old_value) = self.update_local_in_place(local, global, cstr, true) {
            self.global.write().close(&old_value);
        }
    }

    /// Insert PREPARE statement into the cache.
    pub(in crate::frontend) fn insert_prepare(
        &mut self,
        name: &str,
        original_query: Bytes,
        rewritten_query: Option<Bytes>,
        offset_plan: Option<OffsetPlan>,
        bind_params: BindParams,
    ) -> Prepare {
        let (_new, prepare) = {
            self.global.write().insert_prepare(
                original_query,
                rewritten_query,
                offset_plan,
                bind_params,
            )
        };

        let cstr = crate::net::messages::c_string_bytes(prepare.name());
        self.insert_internal(name, prepare.name(), cstr);

        prepare
    }

    #[cfg(test)]
    pub(crate) fn insert_test(&mut self, name: &str, original_query: Bytes) -> Prepare {
        self.insert_prepare(name, original_query, None, None, Default::default())
    }

    /// Get the global unique name for a prepared statement
    /// using the name the client gave us as key.
    pub(crate) fn name(&self, name: &str) -> Option<&String> {
        self.local.get(name).map(|e| &e.name)
    }

    /// Get the pre-encoded NULL-terminated global name `Bytes` for zero-alloc renames.
    #[inline]
    pub(crate) fn name_cstr(&self, name: &str) -> Option<Bytes> {
        self.local.get(name).map(|e| e.cstr.clone())
    }

    /// Get a globally unique `PreparedPlan` using the client name as key.
    pub(crate) fn prepared_plan(&self, name: &str) -> Option<PreparedPlan> {
        self.local
            .get(name)
            .and_then(|entry| self.global.read().prepared_plan(&entry.name))
    }

    /// Number of prepared statements in the client's cache.
    pub(crate) fn num_statements(&self) -> usize {
        self.local.len()
    }

    /// Remove prepared statement from client's cache.
    ///
    /// # Arguments
    ///
    /// * `name`: Name of the prepared statement according to the client.
    ///
    pub(crate) fn close(&mut self, name: &str) {
        if let Some(entry) = self.local.remove(name) {
            self.global.write().close(&entry.name);
            self.memory_used = self
                .memory_used
                .saturating_sub(str_mem(name) + str_mem(&entry.name));
        }
    }

    /// Close all prepared statements on this client.
    ///
    /// Called when the client disconnects or runs `DISCARD`. Updates
    /// the global usage counters of all of the client's prepared statements.
    pub(crate) fn close_all(&mut self) {
        if !self.local.is_empty() {
            let mut global = self.global.write();

            for entry in self.local.values() {
                global.close(&entry.name);
            }
        }

        self.local.clear();
        self.memory_used = 0;
    }

    /// How much memory is used, approximately, by the prepared statements cache
    /// for this client.
    pub(crate) fn memory_used(&self) -> usize {
        self.memory_used
    }

    /// Set the prepared statements level.
    pub(crate) fn set_level(&mut self, level: PreparedStatementsLevel) {
        self.level = level;
    }
}

/// Approximate memory used by a String.
fn str_mem(s: &str) -> usize {
    s.len() + std::mem::size_of::<String>()
}

#[cfg(test)]
mod test {

    impl PreparedStatements {
        /// Current prepared statements compatibility level.
        pub(crate) fn level(&self) -> PreparedStatementsLevel {
            self.level
        }
    }

    use crate::backend::Server;
    use crate::backend::server::test::{execute_prepared, prepared_in_postgres, test_server};
    use crate::net::messages::Bind;

    use super::*;

    async fn prepared_names(server: &mut Server) -> Vec<String> {
        prepared_in_postgres(server)
            .await
            .into_iter()
            .map(|statement| statement.name)
            .collect()
    }

    #[tokio::test]
    async fn test_close_unused_does_not_reuse_names() {
        let mut client = PreparedStatements::new();

        let mut first = Parse::named("client_a", "SELECT $1::bigint");
        client.insert(&mut first);
        let first_name = first.name();

        let mut server = test_server().await;
        assert_eq!(execute_prepared(&mut server, first_name, b"1").await, [1]);
        assert_eq!(prepared_names(&mut server).await, [first_name]);

        client.close("client_a");
        PreparedStatements::global().write().close_unused(0);
        assert!(PreparedStatements::global().read().is_empty());

        assert_eq!(prepared_names(&mut server).await, [first_name]);

        let mut second = Parse::named("client_b", "SELECT $1::bigint + 100");
        client.insert(&mut second);
        let second_name = second.name();
        assert_ne!(second_name, first_name);

        assert_eq!(
            execute_prepared(&mut server, second_name, b"1").await,
            [101]
        );
    }

    #[tokio::test]
    async fn test_close_unused_keeps_statements_clients_still_hold() {
        let mut client = PreparedStatements::new();

        let mut parse = Parse::named("client_a", "SELECT $1::bigint");
        client.insert(&mut parse);
        let name = parse.name();

        let mut warm = test_server().await;
        assert_eq!(execute_prepared(&mut warm, name, b"1").await, [1]);
        assert_eq!(prepared_names(&mut warm).await, [name]);

        PreparedStatements::global().write().close_unused(0);

        assert_eq!(execute_prepared(&mut warm, name, b"1").await, [1]);

        let mut cold = test_server().await;
        assert!(prepared_names(&mut cold).await.is_empty());
        assert_eq!(execute_prepared(&mut cold, name, b"1").await, [1]);
        assert_eq!(prepared_names(&mut cold).await, [name]);
    }

    #[test]
    fn test_maybe_rewrite() {
        let mut statements = PreparedStatements::default();

        let mut messages = vec![
            ProtocolMessage::from(Parse::named("__sqlx_1", "SELECT 1")),
            ProtocolMessage::from(Bind::new_statement("__sqlx_1")),
        ];

        for message in &mut messages {
            statements.maybe_rewrite(message).unwrap();
        }

        assert_eq!(statements.local.len(), 1);
        assert_eq!(statements.global.read().names().len(), 1);

        statements.close_all();

        assert!(statements.local.is_empty());

        let mut messages = vec![
            ProtocolMessage::from(Parse::named("__sqlx_1", "SELECT 1")),
            ProtocolMessage::from(Bind::new_statement("__sqlx_1")),
        ];

        for message in &mut messages {
            statements.maybe_rewrite(message).unwrap();
        }

        assert_eq!(statements.local.len(), 1);
        assert_eq!(statements.global.read().names().len(), 1);

        statements.close("__sqlx_1");

        assert!(statements.local.is_empty());
    }

    #[test]
    fn test_counted_only_once_per_client() {
        let mut statements = PreparedStatements::default();

        for _ in 0..25 {
            let mut messages = vec![
                ProtocolMessage::from(Parse::named("__sqlx_1", "SELECT 1")),
                ProtocolMessage::from(Bind::new_statement("__sqlx_1")),
            ];

            for message in &mut messages {
                statements.maybe_rewrite(message).unwrap();
            }
        }

        assert_eq!(
            statements
                .global
                .read()
                .statements()
                .iter()
                .next()
                .unwrap()
                .1
                .used(),
            1
        );

        statements.close("__sqlx_1");

        assert_eq!(
            statements
                .global
                .read()
                .statements()
                .iter()
                .next()
                .unwrap()
                .1
                .used(),
            0
        );
    }

    /// Regression test: anonymous statements with different query texts
    /// must decrement the OLD global entry, not the new one.
    /// Previously, the new entry was immediately set to used=0 (evictable)
    /// while the old entry leaked at used=1 forever.
    #[test]
    fn test_anonymous_different_queries_decrement_old() {
        let mut statements = PreparedStatements::default();

        // First anonymous Parse: "" → __pgdog_1, used: 1
        let mut parse1 = ProtocolMessage::from(Parse::new_anonymous("SELECT 1"));
        statements.maybe_rewrite(&mut parse1).unwrap();

        let global = statements.global.read();
        let first = global.statements().values().next().unwrap();
        assert_eq!(first.used(), 1);
        let first_name = first.name();
        drop(global);

        // Second anonymous Parse with DIFFERENT query: "" → __pgdog_2
        // This replaces the local "" mapping.
        let mut parse2 = ProtocolMessage::from(Parse::new_anonymous("SELECT 2"));
        statements.maybe_rewrite(&mut parse2).unwrap();

        let global = statements.global.read();
        assert_eq!(global.statements().len(), 2);

        for stmt in global.statements().values() {
            if stmt.name() == first_name {
                // Old entry: should be decremented to 0 (no longer referenced).
                assert_eq!(stmt.used(), 0, "old entry should be decremented");
            } else {
                // New entry: should stay at 1 (actively referenced).
                assert_eq!(stmt.used(), 1, "new entry should remain at used=1");
            }
        }
        drop(global);

        // Third anonymous Parse with yet another query.
        let mut parse3 = ProtocolMessage::from(Parse::new_anonymous("SELECT 3"));
        statements.maybe_rewrite(&mut parse3).unwrap();

        let global = statements.global.read();
        assert_eq!(global.statements().len(), 3);

        // Exactly one entry should have used=1 (the latest).
        let active = global.statements().values().filter(|s| s.used() == 1).count();
        assert_eq!(active, 1, "exactly one statement should be active");

        // The other two should have used=0.
        let unused = global.statements().values().filter(|s| s.used() == 0).count();
        assert_eq!(unused, 2, "old statements should be unused");

        let live = global
            .statements()
            .values()
            .find(|stmt| stmt.used() == 1)
            .unwrap()
            .name();
        drop(global);

        // Both replaced statements are evicted.
        assert_eq!(statements.global.write().close_unused(0), 2);

        // The statement the client still holds survives.
        let global = statements.global.read();
        assert_eq!(global.len(), 1);
        assert!(global.names().contains_key(&live));
    }

    #[test]
    #[ignore]
    fn bench_prepared_statements_concurrent() {
        use std::time::Instant;
        use crate::net::messages::Bind;

        const THREADS: usize = 4;
        const ITERS_PER_THREAD: usize = 50_000;
        let queries = [
            "SELECT id, email, plan, created_at FROM users WHERE tenant_id = $1 AND id = $2",
            "UPDATE orders SET status = $1, updated_at = $2 WHERE tenant_id = $3 AND id = $4",
            "SELECT count(*) FROM events WHERE tenant_id = $1 AND kind = $2 AND ts > $3",
            "INSERT INTO audit_log (tenant_id, actor_id, action) VALUES ($1, $2, $3)",
        ];

        let mut best_ms = f64::MAX;
        for _ in 0..3 {
            let shared = PreparedStatements::default();
            // Warm up global cache with all 4 queries
            {
                let mut w = shared.clone();
                for q in &queries {
                    let mut p = ProtocolMessage::from(Parse::new_anonymous(q));
                    w.maybe_rewrite(&mut p).unwrap();
                }
            }
            let t = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..THREADS {
                    let mut local = shared.clone();
                    s.spawn(move || {
                        for i in 0..ITERS_PER_THREAD {
                            let q = queries[(i + tid) & 3];
                            let mut p = ProtocolMessage::from(Parse::new_anonymous(q));
                            local.maybe_rewrite(&mut p).unwrap();
                            let mut b = ProtocolMessage::from(Bind::new_statement(""));
                            local.maybe_rewrite(&mut b).unwrap();
                        }
                    });
                }
            });
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if ms < best_ms {
                best_ms = ms;
            }
        }

        // Also benchmark c_string_buf_len on 1 KiB SQL strings (200k calls)
        let mut sql = vec![b'a'; 1024];
        sql.push(0);
        let mut best_cstr_ms = f64::MAX;
        let mut cstr_sum = 0usize;
        for _ in 0..5 {
            let t = Instant::now();
            let mut sum = 0usize;
            for _ in 0..200_000 {
                sum += crate::net::c_string_buf_len(std::hint::black_box(&sql));
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            cstr_sum = sum;
            if ms < best_cstr_ms {
                best_cstr_ms = ms;
            }
        }

        eprintln!(
            "BENCH pgdog::PreparedStatements::maybe_rewrite (4 threads x 50k anon Parse+Bind): best={:.2}ms",
            best_ms
        );
        eprintln!(
            "BENCH pgdog::net::c_string_buf_len (200k x 1 KiB SQL): best={:.2}ms (sum={})",
            best_cstr_ms, cstr_sum
        );
    }
}
