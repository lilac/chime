//! Adaptive user lexicon backed by an in-memory fast cache (`Cedar` prefix trie + hash maps)
//! and durable `SQLite` (`WAL` mode) persistence for habits, per-App affinity, and negative
//! feedback.

use std::{collections::HashMap, path::Path};

use cedarwood::Cedar;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::{LexiconError, PairKey, PairKeyRef};

/// Per-word dynamic statistics learned from user commits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserHabit {
    /// Decayed selection weight.
    pub weight: f32,
    /// Last commit timestamp in seconds.
    pub last_used_epoch_secs: u64,
    /// Total lifetime commits.
    pub commit_count: u64,
}

/// Portable, privacy-safe snapshot of learned personal language habits exported/imported as a
/// `.chimesync` file (e.g., via `AirDrop` between macOS and iOS).
///
/// Strictly excludes raw keystrokes (`typing_samples`), voice audio/debug logs
/// (`voice_debug_log`), and timeline history (`input_timeline`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncSnapshot {
    /// Snapshot schema version (`1`).
    pub version: u32,
    /// Unix timestamp (seconds) when this snapshot was exported.
    pub exported_at_secs: u64,
    /// Tombstone watermark (Unix epoch seconds): habits and bigrams last used strictly before
    /// this timestamp were explicitly cleared on a device and must not resurrect during sync.
    #[serde(default)]
    pub cleared_before_epoch: u64,
    /// Personal learned words & phrases.
    #[serde(default)]
    pub habits: Vec<UserSyncHabit>,
    /// Context bigram co-occurrence records.
    #[serde(default)]
    pub user_bigrams: Vec<UserSyncBigram>,
    /// Per-application word affinity counts.
    #[serde(default)]
    pub app_affinity: Vec<UserSyncAppAffinity>,
    /// Explicit negative-feedback correction pairs.
    #[serde(default)]
    pub negative_feedback: Vec<UserSyncNegativeFeedback>,
}

/// Exported personal word-habit row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncHabit {
    /// Normalized Pinyin / Shuangpin reading.
    pub reading: String,
    /// Committed Chinese / mixed surface text.
    pub surface: String,
    /// Learned selection weight.
    pub weight: f32,
    /// Last commit timestamp in epoch seconds.
    pub last_used_secs: u64,
    /// Total lifetime commit count.
    pub commit_count: u64,
}

/// Exported context bigram row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncBigram {
    /// Preceding committed phrase.
    pub prev_surface: String,
    /// Following committed phrase.
    pub next_surface: String,
    /// Observed transition count.
    pub count: u32,
    /// Last observation timestamp in epoch seconds.
    pub last_used_secs: u64,
}

/// Exported per-app affinity row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncAppAffinity {
    /// Host application bundle identifier.
    pub app_bundle_id: String,
    /// Preferred surface word in that app.
    pub surface: String,
    /// Commit count inside that app.
    pub count: u32,
}

/// Exported negative feedback preference row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncNegativeFeedback {
    /// Reading where the correction occurred.
    pub reading: String,
    /// Candidate surface rejected via Backspace.
    pub rejected_surface: String,
    /// Replacement surface chosen instead.
    pub preferred_surface: String,
    /// Observed override count.
    pub count: u32,
}

/// Summary returned after an idempotent `.chimesync` merge into [`UserStore`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserSyncImportReport {
    /// Number of personal habit entries merged.
    pub habits_merged: usize,
    /// Number of context bigram entries merged.
    pub bigrams_merged: usize,
    /// Number of per-app affinity entries merged.
    pub app_affinity_merged: usize,
    /// Number of negative feedback entries merged.
    pub negative_feedback_merged: usize,
    /// Total personal habits now stored in the local database.
    pub total_habits: usize,
}

/// Recorded local training sample for optional Colab `LoRA` personalization export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypingSample {
    /// Preceding context before cursor (up to 64 chars).
    pub left_context: String,
    /// Raw ASCII keys typed by user.
    pub raw_keys: String,
    /// Final surface text committed by user.
    pub committed_surface: String,
    /// Active `macOS` host app bundle ID.
    pub app_bundle_id: String,
}

/// Online user adaptation store with zero-blocking RAM reads and `SQLite` WAL write-through.
pub struct UserStore {
    /// `(normalized_reading, surface) -> UserHabit` (zero-allocation borrowed lookups).
    habits: HashMap<PairKey, UserHabit>,
    /// Fast dynamic prefix Double-Array Trie (`cedarwood`) of custom user readings.
    custom_words: HashMap<String, Vec<(String, f32)>>,
    reading_trie: Cedar,
    /// Backspace negative feedback indexed by `normalized_reading` for O(1) lookup in
    /// [`Self::score_boost`]: `reading -> Vec<(rejected_surface, preferred_surface, count)>`.
    negative_overrides: HashMap<String, Vec<(String, String, u32)>>,
    /// Per-App word affinity: `(app_bundle_id, surface) -> count` (zero-allocation borrowed
    /// lookups).
    app_affinity: HashMap<PairKey, u32>,
    /// Online user contextual transitions: `prev_surface -> Vec<(next_surface, count,
    /// last_used_secs)>`.
    user_bigrams: HashMap<String, Vec<(String, u32, u64)>>,
    /// Tombstone watermark (Unix epoch seconds) from the latest clear or peer sync.
    cleared_before_epoch: u64,
    /// Optional durable `SQLite` WAL connection.
    conn: Option<Connection>,
}

impl std::fmt::Debug for UserStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UserStore")
            .field("habits_len", &self.habits.len())
            .field("negative_overrides_len", &self.negative_overrides.len())
            .field("app_affinity_len", &self.app_affinity.len())
            .field("cleared_before_epoch", &self.cleared_before_epoch)
            .field("persistent", &self.conn.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for UserStore {
    fn default() -> Self {
        Self::new()
    }
}

impl UserStore {
    /// Creates an in-memory user adaptation store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            habits: HashMap::new(),
            custom_words: HashMap::new(),
            reading_trie: Cedar::new(),
            negative_overrides: HashMap::new(),
            app_affinity: HashMap::new(),
            user_bigrams: HashMap::new(),
            cleared_before_epoch: 0,
            conn: None,
        }
    }

    /// Opens or creates a persistent `SQLite` `WAL` user database at `db_path` and warms the RAM
    /// cache.
    ///
    /// # Errors
    ///
    /// Returns [`LexiconError::Sqlite`] if initialization or schema migration fails.
    #[allow(clippy::too_many_lines)]
    pub fn open_sqlite(db_path: &Path) -> Result<Self, LexiconError> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS user_habits (
                 reading TEXT NOT NULL,
                 surface TEXT NOT NULL,
                 weight REAL NOT NULL,
                 last_used_secs INTEGER NOT NULL,
                 commit_count INTEGER NOT NULL DEFAULT 1,
                 PRIMARY KEY (reading, surface)
             );
             CREATE TABLE IF NOT EXISTS negative_feedback (
                 reading TEXT NOT NULL,
                 rejected_surface TEXT NOT NULL,
                 preferred_surface TEXT NOT NULL,
                 count INTEGER NOT NULL,
                 PRIMARY KEY (reading, rejected_surface, preferred_surface)
             );
             CREATE TABLE IF NOT EXISTS app_affinity (
                 app_bundle_id TEXT NOT NULL,
                 surface TEXT NOT NULL,
                 count INTEGER NOT NULL,
                 PRIMARY KEY (app_bundle_id, surface)
             );
             CREATE TABLE IF NOT EXISTS user_bigrams (
                 prev_surface TEXT NOT NULL,
                 next_surface TEXT NOT NULL,
                 count INTEGER NOT NULL DEFAULT 1,
                 last_used_secs INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (prev_surface, next_surface)
             );
             CREATE TABLE IF NOT EXISTS typing_samples (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 left_context TEXT NOT NULL,
                 raw_keys TEXT NOT NULL,
                 committed_surface TEXT NOT NULL,
                 app_bundle_id TEXT NOT NULL,
                 created_secs INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS voice_debug_log (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 created_ms INTEGER NOT NULL,
                 app_bundle_id TEXT NOT NULL,
                 stop_reason TEXT NOT NULL,
                 audio_ms INTEGER NOT NULL,
                 pass1_ms INTEGER NOT NULL,
                 pass2_ms INTEGER NOT NULL,
                 pass1_draft TEXT NOT NULL,
                 rag_terms TEXT NOT NULL,
                 prev_commit TEXT NOT NULL,
                 pass2_raw TEXT NOT NULL,
                 final_text TEXT NOT NULL,
                 noop_guarded INTEGER NOT NULL DEFAULT 0,
                 wav_path TEXT NOT NULL DEFAULT '',
                 app_version TEXT NOT NULL DEFAULT '',
                 model_version TEXT NOT NULL DEFAULT '',
                 stage_trace TEXT NOT NULL DEFAULT ''
             );
             CREATE TABLE IF NOT EXISTS input_timeline (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 created_ms INTEGER NOT NULL,
                 modality TEXT NOT NULL,
                 app_bundle_id TEXT NOT NULL,
                 text TEXT NOT NULL,
                 diff_old TEXT NOT NULL DEFAULT '',
                 diff_new TEXT NOT NULL DEFAULT '',
                 voice_log_id INTEGER NOT NULL DEFAULT 0
             );
             CREATE TABLE IF NOT EXISTS sync_meta (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );",
        )?;
        // Non-destructive schema migration for existing `voice_debug_log` databases.
        for col in [
            "ALTER TABLE voice_debug_log ADD COLUMN app_version TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE voice_debug_log ADD COLUMN model_version TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE voice_debug_log ADD COLUMN stage_trace TEXT NOT NULL DEFAULT ''",
        ] {
            let _ = conn.execute(col, []);
        }

        let mut store = Self::new();
        store.load_tables_from_conn(&conn)?;
        store.conn = Some(conn);
        Ok(store)
    }

    fn load_tables_from_conn(&mut self, conn: &Connection) -> rusqlite::Result<()> {
        self.habits.clear();
        self.custom_words.clear();
        self.reading_trie = Cedar::new();
        self.negative_overrides.clear();
        self.app_affinity.clear();
        self.user_bigrams.clear();
        self.cleared_before_epoch = 0;

        {
            let mut stmt =
                conn.prepare("SELECT value FROM sync_meta WHERE key = 'cleared_before_epoch'")?;
            let mut rows = stmt.query([])?;
            if let Some(row) = rows.next()? {
                let raw: String = row.get(0)?;
                self.cleared_before_epoch = raw.parse::<u64>().unwrap_or(0);
            }
        }

        {
            let mut stmt = conn.prepare(
                "SELECT reading, surface, weight, last_used_secs, commit_count FROM user_habits",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let reading: String = row.get(0)?;
                let surface: String = row.get(1)?;
                let weight: f32 = row.get(2)?;
                let last_used: i64 = row.get(3)?;
                let count: i64 = row.get(4)?;
                let habit = UserHabit {
                    weight,
                    last_used_epoch_secs: u64::try_from(last_used).unwrap_or(0),
                    commit_count: u64::try_from(count).unwrap_or(1),
                };
                self.index_custom_phrase(&reading, &surface, weight);
                self.habits.insert(PairKey(reading, surface), habit);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT reading, rejected_surface, preferred_surface, count FROM negative_feedback",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let r: String = row.get(0)?;
                let rej: String = row.get(1)?;
                let pref: String = row.get(2)?;
                let c: u32 = row.get(3)?;
                self.upsert_negative_override_ram(&r, &rej, &pref, c, false);
            }
        }
        {
            let mut stmt =
                conn.prepare("SELECT app_bundle_id, surface, count FROM app_affinity")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let app: String = row.get(0)?;
                let surf: String = row.get(1)?;
                let c: u32 = row.get(2)?;
                self.app_affinity.insert(PairKey(app, surf), c);
            }
        }
        {
            let mut stmt = conn.prepare(
                "SELECT prev_surface, next_surface, count, last_used_secs FROM user_bigrams",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let prev: String = row.get(0)?;
                let next: String = row.get(1)?;
                let c: u32 = row.get(2)?;
                let ts: i64 = row.get(3)?;
                self.user_bigrams.entry(prev).or_default().push((
                    next,
                    c,
                    u64::try_from(ts).unwrap_or(0),
                ));
            }
            for list in self.user_bigrams.values_mut() {
                list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
            }
        }
        Ok(())
    }

    fn upsert_negative_override_ram(
        &mut self,
        reading: &str,
        rejected: &str,
        preferred: &str,
        value: u32,
        increment: bool,
    ) -> u32 {
        let bucket = self
            .negative_overrides
            .entry(reading.to_string())
            .or_default();
        if let Some(existing) = bucket
            .iter_mut()
            .find(|(rej, pref, _)| rej == rejected && pref == preferred)
        {
            if increment {
                existing.2 = existing.2.saturating_add(value);
            } else {
                existing.2 = existing.2.max(value);
            }
            existing.2
        } else {
            bucket.push((rejected.to_string(), preferred.to_string(), value));
            value
        }
    }

    /// Records a positive commit (including custom user-composed phrases!) and persists to `SQLite`
    /// WAL.
    pub fn record_commit(
        &mut self,
        reading: &str,
        surface: &str,
        app_bundle_id: &str,
        now_secs: u64,
    ) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        let (new_weight, new_count) = if let Some(entry) =
            self.habits.get_mut(&(reading, surface) as &dyn PairKeyRef)
        {
            let decayed = Self::decay_weight(entry.weight, entry.last_used_epoch_secs, now_secs);
            entry.weight = decayed + 1.0;
            entry.last_used_epoch_secs = now_secs;
            entry.commit_count = entry.commit_count.saturating_add(1);
            (entry.weight, entry.commit_count)
        } else {
            self.habits.insert(
                PairKey(reading.to_string(), surface.to_string()),
                UserHabit {
                    weight: 1.0,
                    last_used_epoch_secs: now_secs,
                    commit_count: 1,
                },
            );
            (1.0, 1)
        };

        self.index_custom_phrase(reading, surface, new_weight);

        let app_count = if app_bundle_id.is_empty() {
            0
        } else if let Some(c) = self
            .app_affinity
            .get_mut(&(app_bundle_id, surface) as &dyn PairKeyRef)
        {
            *c = c.saturating_add(1);
            *c
        } else {
            self.app_affinity
                .insert(PairKey(app_bundle_id.to_string(), surface.to_string()), 1);
            1
        };

        if let Some(conn) = &self.conn {
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO user_habits (reading, surface, weight, last_used_secs, commit_count)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(reading, surface) DO UPDATE SET
                   weight = excluded.weight,
                   last_used_secs = excluded.last_used_secs,
                   commit_count = excluded.commit_count",
            ) {
                let _ = stmt.execute(params![
                    reading,
                    surface,
                    new_weight,
                    i64::try_from(now_secs).unwrap_or(0),
                    i64::try_from(new_count).unwrap_or(1)
                ]);
            }
            if app_count > 0
                && let Ok(mut stmt) = conn.prepare_cached(
                    "INSERT INTO app_affinity (app_bundle_id, surface, count)
                     VALUES (?1, ?2, ?3)
                     ON CONFLICT(app_bundle_id, surface) DO UPDATE SET count = excluded.count",
                )
            {
                let _ = stmt.execute(params![app_bundle_id, surface, app_count]);
            }
        }
    }

    /// Reverts an accidental auto-commit when the user immediately presses Backspace after Space,
    /// preventing mis-segmented Top-1 commits (`过成中`, `最和是`) from polluting `user_habits`!
    pub fn revert_commit(&mut self, reading: &str, surface: &str) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        let mut should_remove = false;
        let mut updated_weight = 0.0_f32;
        let mut updated_count = 0_u64;

        if let Some(entry) = self.habits.get_mut(&(reading, surface) as &dyn PairKeyRef) {
            entry.commit_count = entry.commit_count.saturating_sub(1);
            entry.weight = (entry.weight - 1.0).max(0.0);
            if entry.commit_count == 0 || entry.weight <= 0.05 {
                should_remove = true;
            } else {
                updated_weight = entry.weight;
                updated_count = entry.commit_count;
            }
        } else {
            return;
        }

        if should_remove {
            self.habits.remove(&(reading, surface) as &dyn PairKeyRef);
            if let Some(list) = self.custom_words.get_mut(reading) {
                list.retain(|(s, _)| s != surface);
            }
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn
                    .prepare_cached("DELETE FROM user_habits WHERE reading = ?1 AND surface = ?2")
            {
                let _ = stmt.execute(params![reading, surface]);
            }
        } else {
            self.index_custom_phrase(reading, surface, updated_weight);
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn.prepare_cached(
                    "UPDATE user_habits SET weight = ?3, commit_count = ?4
                     WHERE reading = ?1 AND surface = ?2",
                )
            {
                let _ = stmt.execute(params![
                    reading,
                    surface,
                    updated_weight,
                    i64::try_from(updated_count).unwrap_or(1)
                ]);
            }
        }
    }

    /// Demotes or purges a misrecognized surface from `user_habits` when the user explicitly
    /// corrects it (`old_span -> new_span`), preventing ASR hallucinations or typos from
    /// self-poisoning future Pinyin or Voice context biasing.
    pub fn demote_or_purge_misrecognition(&mut self, reading: &str, surface: &str) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        let should_purge = self
            .habits
            .get(&(reading, surface) as &dyn PairKeyRef)
            .is_some_and(|h| h.commit_count <= 3 || h.weight <= 3.5);
        if should_purge {
            self.habits.remove(&(reading, surface) as &dyn PairKeyRef);
            if let Some(list) = self.custom_words.get_mut(reading) {
                list.retain(|(s, _)| s != surface);
            }
            if let Some(conn) = &self.conn
                && let Ok(mut stmt) = conn
                    .prepare_cached("DELETE FROM user_habits WHERE reading = ?1 AND surface = ?2")
            {
                let _ = stmt.execute(params![reading, surface]);
            }
        } else {
            self.revert_commit(reading, surface);
        }
    }

    /// Returns the observed commit count for `surface` inside `app_bundle_id` (`L2` scene memory).
    #[must_use]
    pub fn app_affinity_count(&self, app_bundle_id: &str, surface: &str) -> u32 {
        if app_bundle_id.is_empty() || surface.is_empty() {
            return 0;
        }
        self.app_affinity
            .get(&(app_bundle_id, surface) as &dyn PairKeyRef)
            .copied()
            .unwrap_or(0)
    }

    /// Records that the user rejected `rejected` and chose `preferred` for `reading`.
    pub fn record_negative_feedback(&mut self, reading: &str, rejected: &str, preferred: &str) {
        if rejected == preferred || reading.is_empty() {
            return;
        }
        // Never permanently penalize single-character homophones (`写`/`些`, `的`/`地`, `是`/`时`,
        // `不`/`补`/`步`, `他`/`她`/`它`): choosing one over another is contextual, not a
        // lexicon error, and suppressing a common single char poisons future sentences.
        if rejected.chars().count() <= 1 && preferred.chars().count() <= 1 {
            return;
        }
        let updated = self.upsert_negative_override_ram(reading, rejected, preferred, 1, true);

        if let Some(conn) = &self.conn
            && let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO negative_feedback (reading, rejected_surface, preferred_surface, \
                 count)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(reading, rejected_surface, preferred_surface)
                 DO UPDATE SET count = excluded.count",
            )
        {
            let _ = stmt.execute(params![reading, rejected, preferred, updated]);
        }
    }

    /// Executes `f` inside a single `BEGIN IMMEDIATE ... COMMIT` SQLite transaction when a WAL
    /// connection is open, collapsing multi-statement commit persistence (`record_commit`,
    /// `record_bigram`, `record_typing_sample`, `record_timeline_event`, etc.) into ONE atomic
    /// WAL sync (`clade:RFC-64` M4.5).
    pub fn with_batch_transaction<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let begun = self
            .conn
            .as_ref()
            .is_some_and(|c| c.execute_batch("BEGIN IMMEDIATE").is_ok());
        let out = f(self);
        if begun
            && let Some(conn) = &self.conn
            && conn.execute_batch("COMMIT").is_err()
        {
            let _ = conn.execute_batch("ROLLBACK");
        }
        out
    }

    /// Appends an opt-in local typing sample (never called during `secure_input`) for Colab
    /// training.
    pub fn record_typing_sample(&self, sample: &TypingSample, now_secs: u64) {
        if let Some(conn) = &self.conn
            && let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO typing_samples (left_context, raw_keys, committed_surface, \
                 app_bundle_id, created_secs)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )
        {
            let _ = stmt.execute(params![
                sample.left_context,
                sample.raw_keys,
                sample.committed_surface,
                sample.app_bundle_id,
                i64::try_from(now_secs).unwrap_or(0)
            ]);
        }
    }

    /// Exports all locally stored typing samples for Colab `LoRA` training.
    ///
    /// # Errors
    ///
    /// Returns [`LexiconError::Sqlite`] if querying `typing_samples` fails.
    pub fn export_typing_samples(&self) -> Result<Vec<TypingSample>, LexiconError> {
        let Some(conn) = &self.conn else {
            return Ok(Vec::new());
        };
        let mut stmt = conn.prepare(
            "SELECT left_context, raw_keys, committed_surface, app_bundle_id
             FROM typing_samples ORDER BY id ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(TypingSample {
                left_context: row.get(0)?,
                raw_keys: row.get(1)?,
                committed_surface: row.get(2)?,
                app_bundle_id: row.get(3)?,
            });
        }
        Ok(out)
    }

    /// Reads chronological `(TypingSample, created_secs)` rows directly from a local `SQLite`
    /// database in strict read-only mode so live WAL writers are never disturbed.
    ///
    /// # Errors
    ///
    /// Returns [`LexiconError::Sqlite`] if opening or querying the database fails.
    pub fn export_typing_samples_readonly(
        db_path: &Path,
    ) -> Result<Vec<(TypingSample, u64)>, LexiconError> {
        let conn = Connection::open_with_flags(
            db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let mut stmt = conn.prepare(
            "SELECT left_context, raw_keys, committed_surface, app_bundle_id, created_secs
             FROM typing_samples ORDER BY created_secs ASC, id ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let created_raw: i64 = row.get(4)?;
            out.push((
                TypingSample {
                    left_context: row.get(0)?,
                    raw_keys: row.get(1)?,
                    committed_surface: row.get(2)?,
                    app_bundle_id: row.get(3)?,
                },
                u64::try_from(created_raw).unwrap_or(0),
            ));
        }
        Ok(out)
    }

    /// Looks up custom user-coined phrases matching exact `reading` via the `Cedar` trie.
    #[must_use]
    pub fn lookup_custom_phrases(&self, reading: &str) -> &[(String, f32)] {
        if self.reading_trie.exact_match_search(reading).is_some()
            && let Some(list) = self.custom_words.get(reading)
        {
            return list.as_slice();
        }
        &[]
    }

    /// Records an online user transition `(prev_surface -> next_surface)` into RAM and `SQLite`
    /// WAL so personal collocations boost future decoding AND trigger `Tab` ghost completions!
    pub fn record_bigram(&mut self, prev_surface: &str, next_surface: &str, now_secs: u64) {
        let prev = prev_surface.trim();
        let next = next_surface.trim();
        if prev.is_empty() || next.is_empty() || prev.chars().count() > 16 {
            return;
        }
        let list = self.user_bigrams.entry(prev.to_string()).or_default();
        let updated_count = if let Some(existing) = list.iter_mut().find(|(n, _, _)| n == next) {
            existing.1 = existing.1.saturating_add(1);
            existing.2 = now_secs;
            existing.1
        } else {
            list.push((next.to_string(), 1, now_secs));
            1
        };
        list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));

        if let Some(conn) = &self.conn
            && let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO user_bigrams (prev_surface, next_surface, count, last_used_secs)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(prev_surface, next_surface) DO UPDATE SET
                   count = excluded.count,
                   last_used_secs = excluded.last_used_secs",
            )
        {
            let _ = stmt.execute(params![
                prev,
                next,
                updated_count,
                i64::try_from(now_secs).unwrap_or(0)
            ]);
        }
    }

    /// Returns a contextual transition score boost learned from the user's own typing history.
    #[must_use]
    pub fn bigram_boost(&self, prev_surface: &str, next_surface: &str) -> f32 {
        let Some(list) = self.user_bigrams.get(prev_surface) else {
            return 0.0;
        };
        if let Some(&(_, count, _)) = list.iter().find(|(n, _, _)| n == next_surface) {
            #[allow(clippy::cast_precision_loss)]
            return 1.15 + (count as f32).ln() * 0.95;
        }
        0.0
    }

    /// Predicts a habitual next phrase for `Tab` ghost auto-completion once the user has typed
    /// `(prev -> next)` at least twice!
    #[must_use]
    pub fn predict_next_phrase(&self, left_context: &str) -> Option<String> {
        let trimmed = left_context.trim_end_matches(|c: char| {
            c.is_whitespace() || matches!(c, '，' | '。' | '！' | '？' | ',' | '.')
        });
        if trimmed.is_empty() {
            return None;
        }
        let mut tail_starts: SmallVec<[usize; 8]> = SmallVec::new();
        for (byte_idx, _) in trimmed.char_indices().rev().take(8) {
            tail_starts.push(byte_idx);
        }
        for &byte_idx in tail_starts.iter().skip(1).rev() {
            if let Some(list) = self.user_bigrams.get(&trimmed[byte_idx..])
                && let Some((next, count, _)) = list.first()
                && *count >= 2
                && next.chars().count() >= 2
            {
                return Some(next.clone());
            }
        }
        None
    }

    /// Computes the dynamic score delta for `(reading, surface)` in `app_bundle_id` at `now_secs`.
    #[must_use]
    pub fn score_boost(
        &self,
        reading: &str,
        surface: &str,
        app_bundle_id: &str,
        now_secs: u64,
    ) -> f32 {
        let mut delta = 0.0;
        if !self.habits.is_empty()
            && let Some(habit) = self.habits.get(&(reading, surface) as &dyn PairKeyRef)
        {
            let w = Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
            if w > 0.05 {
                // Strong immediate promotion so picking a word once lifts it straight to #1 next
                // time!
                delta += 1.75 + (1.0 + w).ln() * 1.35;
            }
        }

        if !app_bundle_id.is_empty()
            && !self.app_affinity.is_empty()
            && let Some(&app_cnt) = self
                .app_affinity
                .get(&(app_bundle_id, surface) as &dyn PairKeyRef)
        {
            #[allow(clippy::cast_precision_loss)]
            let app_bonus = ((1.0 + app_cnt as f32).ln() * 0.85).min(3.4);
            delta += app_bonus;
        }

        if let Some(entries) = self.negative_overrides.get(reading) {
            for (rej, pref, count) in entries {
                if !(rej.chars().count() <= 1 && pref.chars().count() <= 1) {
                    // L2 Scene Memory isolation: if the user strongly prefers `rej` inside the
                    // current app (e.g. `问题` 50x in Ghostty vs `文体` 0x in Ghostty), dampen
                    // cross-app negative feedback recorded in another app (e.g. Chrome) so domain
                    // vocabularies never fight across apps.
                    let scene_scale = if app_bundle_id.is_empty() {
                        1.0_f32
                    } else {
                        let rej_app = self.app_affinity_count(app_bundle_id, rej);
                        let pref_app = self.app_affinity_count(app_bundle_id, pref);
                        if rej_app >= 3 && rej_app >= pref_app.saturating_mul(3) {
                            0.25_f32
                        } else {
                            1.0_f32
                        }
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let pref_bonus = (1.45 + ((*count).min(6) as f32) * 0.75) * scene_scale;
                    // Keep the negative penalty bounded so a single rejection demotes the
                    // rejected word below the preferred choice without banishing it off every
                    // candidate page (GitHub #49).
                    #[allow(clippy::cast_precision_loss)]
                    let rej_penalty =
                        (0.75 + ((*count).min(4) as f32) * 0.35).min(2.15) * scene_scale;
                    if surface == pref {
                        delta += pref_bonus;
                    } else if surface == rej {
                        delta -= rej_penalty;
                    }
                }
            }
        }
        delta
    }

    /// Returns top recently used or user-coined personal entities `(compact_pinyin, surface,
    /// log_prob_boost)` suitable for direct injection into Route A neural beam search so rare
    /// names, internal project codenames, and repeated multi-character terms survive early
    /// beam pruning inside long sentences.
    #[must_use]
    pub fn active_personal_entities(
        &self,
        now_secs: u64,
        limit: usize,
    ) -> Vec<(String, String, f32)> {
        self.matching_personal_entities("", now_secs, limit)
    }

    /// Substring-filtered variant of [`Self::active_personal_entities`]: when `raw_clean` is
    /// non-empty, only evaluates habits whose compact Pinyin actually appears inside `raw_clean`,
    /// avoiding per-keystroke allocations and BPE tokenization of unrelated personal entities.
    #[must_use]
    pub fn matching_personal_entities(
        &self,
        raw_clean: &str,
        now_secs: u64,
        limit: usize,
    ) -> Vec<(String, String, f32)> {
        if limit == 0 || self.habits.is_empty() || (!raw_clean.is_empty() && raw_clean.len() < 4) {
            return Vec::new();
        }
        let mut ranked: Vec<(f32, String, String, f32)> = Vec::new();
        for (PairKey(reading, surface), habit) in &self.habits {
            let char_cnt = surface.chars().count();
            if !(2..=6).contains(&char_cnt)
                || reading.len() < 4
                || (!raw_clean.is_empty() && !raw_clean.contains(reading.as_str()))
                || !reading.bytes().all(|b| b.is_ascii_lowercase())
            {
                continue;
            }
            let all_cjk = surface
                .chars()
                .all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
            if !all_cjk {
                continue;
            }
            if surface.chars().any(|c| {
                matches!(
                    c,
                    '的' | '了'
                        | '是'
                        | '在'
                        | '我'
                        | '你'
                        | '他'
                        | '她'
                        | '它'
                        | '这'
                        | '那'
                        | '就'
                        | '都'
                        | '也'
                        | '很'
                        | '不'
                        | '有'
                        | '没'
                        | '和'
                        | '把'
                        | '被'
                        | '吗'
                        | '呢'
                        | '吧'
                        | '啊'
                )
            }) {
                continue;
            }
            let w = Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
            if w <= 0.15 {
                continue;
            }
            let boost = (2.10 + (1.0 + w).ln() * 0.90).min(4.20);
            ranked.push((w, reading.clone(), surface.clone(), boost));
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        ranked.truncate(limit);
        ranked
            .into_iter()
            .map(|(_, py, surf, boost)| (py, surf, boost))
            .collect()
    }

    /// Returns active personal entities (both CJK and ASCII/bilingual such as `基座`, `瘦金体`,
    /// `Fn`, `Chime`, `MLX`) aggregated by `surface` across all Pinyin readings and ranked by
    /// recency-decayed habit weight for voice ASR context biasing.
    #[must_use]
    pub fn active_voice_bias_entities_scored(
        &self,
        now_secs: u64,
        limit: usize,
    ) -> Vec<(String, f32)> {
        if limit == 0 || self.habits.is_empty() {
            return Vec::new();
        }
        let mut by_surface: HashMap<&str, f32> = HashMap::new();
        for (PairKey(_reading, surface), habit) in &self.habits {
            let char_cnt = surface.chars().count();
            if !(2..=24).contains(&char_cnt) {
                continue;
            }
            let w = Self::decay_weight(habit.weight, habit.last_used_epoch_secs, now_secs);
            if w <= 0.15 {
                continue;
            }
            *by_surface.entry(surface.as_str()).or_insert(0.0) += w;
        }
        let mut ranked: Vec<(f32, String)> = by_surface
            .into_iter()
            .map(|(surf, w)| (w, surf.to_string()))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(limit);
        ranked.into_iter().map(|(w, surf)| (surf, w)).collect()
    }

    /// Returns the top active personal entity surfaces ranked by aggregated recency-decayed weight.
    #[must_use]
    pub fn active_voice_bias_entities(&self, now_secs: u64, limit: usize) -> Vec<String> {
        self.active_voice_bias_entities_scored(now_secs, limit)
            .into_iter()
            .map(|(surf, _)| surf)
            .collect()
    }

    /// Returns lifetime personal entities across ALL stored typing habits and custom words (with
    /// NO recency decay cutoff) aggregated by `surface`, enabling long-distance phonetic recall
    /// (`受精体 -> 瘦金体`, `圣下门 -> 上下文`) even for terms typed or spoken months earlier.
    #[must_use]
    pub fn all_lifetime_personal_entities(&self, limit: usize) -> Vec<(String, f32)> {
        if limit == 0 {
            return Vec::new();
        }
        let mut by_surface: HashMap<&str, f32> = HashMap::new();
        for (PairKey(_reading, surface), habit) in &self.habits {
            let char_cnt = surface.chars().count();
            if !(2..=12).contains(&char_cnt) {
                continue;
            }
            // Combine historical weight and commit count so terms typed many times weeks/months
            // ago never vanish from phonetic recall.
            #[allow(clippy::cast_precision_loss)]
            let lifetime_score = habit.weight.max(habit.commit_count as f32);
            *by_surface.entry(surface.as_str()).or_insert(0.0) += lifetime_score;
        }
        for entries in self.custom_words.values() {
            for (surface, weight) in entries {
                let char_cnt = surface.chars().count();
                if !(2..=12).contains(&char_cnt) {
                    continue;
                }
                let entry = by_surface.entry(surface.as_str()).or_insert(0.0);
                if *entry < *weight {
                    *entry = *weight;
                }
            }
        }
        let mut ranked: Vec<(f32, String)> = by_surface
            .into_iter()
            .map(|(surf, w)| (w, surf.to_string()))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(limit);
        ranked.into_iter().map(|(w, surf)| (surf, w)).collect()
    }

    /// Persists a voice flight-recorder debug row into `voice_debug_log` (auto-pruned to latest
    /// `2,000` rows) and returns the inserted `row_id`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
    pub fn record_voice_debug_event(
        &self,
        created_ms: u64,
        app_bundle_id: &str,
        stop_reason: &str,
        audio_ms: u64,
        pass1_ms: u64,
        pass2_ms: u64,
        pass1_draft: &str,
        rag_terms: &str,
        prev_commit: &str,
        pass2_raw: &str,
        final_text: &str,
        noop_guarded: bool,
        wav_path: &str,
        app_version: &str,
        model_version: &str,
        stage_trace: &str,
    ) -> i64 {
        let Some(conn) = &self.conn else {
            return 0;
        };
        let res = conn.execute(
            "INSERT INTO voice_debug_log (
                 created_ms, app_bundle_id, stop_reason, audio_ms, pass1_ms, pass2_ms,
                 pass1_draft, rag_terms, prev_commit, pass2_raw, final_text, noop_guarded,
                 wav_path, app_version, model_version, stage_trace
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                created_ms as i64,
                app_bundle_id,
                stop_reason,
                audio_ms as i64,
                pass1_ms as i64,
                pass2_ms as i64,
                pass1_draft,
                rag_terms,
                prev_commit,
                pass2_raw,
                final_text,
                i64::from(noop_guarded),
                wav_path,
                app_version,
                model_version,
                stage_trace,
            ],
        );
        if res.is_err() {
            return 0;
        }
        let row_id = conn.last_insert_rowid();
        if row_id % 128 == 0 {
            let _ = conn.execute(
                "DELETE FROM voice_debug_log WHERE id <= (SELECT MAX(id) - 2000 FROM \
                 voice_debug_log)",
                [],
            );
        }
        row_id
    }

    /// Appends a unified millisecond-precision input timeline event (`keyboard`, `voice`,
    /// `keyboard_repair`, `voice_repair`) to `input_timeline` (auto-pruned to latest `10,000` rows)
    /// for offline quality scoring and cross-modal edit-feedback summarization.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
    pub fn record_timeline_event(
        &self,
        created_ms: u64,
        modality: &str,
        app_bundle_id: &str,
        text: &str,
        diff_old: &str,
        diff_new: &str,
        voice_log_id: i64,
    ) {
        let Some(conn) = &self.conn else {
            return;
        };
        if let Ok(mut stmt) = conn.prepare_cached(
            "INSERT INTO input_timeline (
                 created_ms, modality, app_bundle_id, text, diff_old, diff_new, voice_log_id
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        ) && stmt
            .execute(params![
                created_ms as i64,
                modality,
                app_bundle_id,
                text,
                diff_old,
                diff_new,
                voice_log_id,
            ])
            .is_ok()
            && conn.last_insert_rowid() % 128 == 0
        {
            let _ = conn.execute(
                "DELETE FROM input_timeline WHERE id <= (SELECT MAX(id) - 10000 FROM \
                 input_timeline)",
                [],
            );
        }
    }

    /// Returns the number of learned `(reading, surface)` habits in RAM.
    #[must_use]
    pub fn habit_count(&self) -> usize {
        self.habits.len()
    }

    /// Returns the tombstone watermark (Unix epoch seconds) before which cleared habits and
    /// bigrams are suppressed during cross-device `.chimesync` merges.
    #[must_use]
    pub const fn cleared_before_epoch(&self) -> u64 {
        self.cleared_before_epoch
    }

    /// Releases SQLite page cache and runs a passive WAL checkpoint to stay within iOS keyboard
    /// extension Jetsam memory limits.
    pub fn trim_memory(&self) {
        if let Some(conn) = &self.conn {
            let _ = conn.execute_batch(
                "PRAGMA cache_size = -1024;
                 PRAGMA shrink_memory;
                 PRAGMA wal_checkpoint(PASSIVE);",
            );
        }
    }

    /// Clears all learned personal word habits, negative feedback overrides, per-app affinities,
    /// and user bigrams from both RAM and `SQLite` WAL storage, stamping `cleared_before_epoch`
    /// with the current Unix epoch so older peer snapshots never resurrect cleared items.
    pub fn clear_all(&mut self) {
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.clear_all_at(now_secs);
    }

    /// Clears all learned personal word habits, negative feedback overrides, per-app affinities,
    /// and user bigrams while stamping `cleared_before_epoch` to at least `clear_epoch_secs`.
    pub fn clear_all_at(&mut self, clear_epoch_secs: u64) {
        self.habits.clear();
        self.custom_words.clear();
        self.reading_trie = Cedar::new();
        self.negative_overrides.clear();
        self.app_affinity.clear();
        self.user_bigrams.clear();
        self.cleared_before_epoch = self.cleared_before_epoch.max(clear_epoch_secs);
        if let Some(conn) = &self.conn {
            let _ = conn.execute_batch(
                "DELETE FROM user_habits;
                 DELETE FROM negative_feedback;
                 DELETE FROM app_affinity;
                 DELETE FROM user_bigrams;",
            );
            let _ = Self::persist_cleared_before(conn, self.cleared_before_epoch);
        }
    }

    fn persist_cleared_before(conn: &Connection, epoch_secs: u64) -> rusqlite::Result<()> {
        conn.prepare_cached(
            "INSERT INTO sync_meta (key, value) VALUES ('cleared_before_epoch', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        )?
        .execute(params![epoch_secs.to_string()])?;
        Ok(())
    }

    fn rebuild_custom_phrase_index(&mut self) {
        self.custom_words.clear();
        self.reading_trie = Cedar::new();
        let entries: Vec<(String, String, f32)> = self
            .habits
            .iter()
            .map(|(PairKey(r, s), h)| (r.clone(), s.clone(), h.weight))
            .collect();
        for (reading, surface, weight) in entries {
            self.index_custom_phrase(&reading, &surface, weight);
        }
    }

    /// Exports a portable, privacy-safe [`UserSyncSnapshot`] containing only learned language
    /// habits, bigrams, app affinities, and negative overrides (never raw logs or audio).
    #[must_use]
    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        let mut habits: Vec<UserSyncHabit> = self
            .habits
            .iter()
            .map(|(PairKey(reading, surface), h)| UserSyncHabit {
                reading: reading.clone(),
                surface: surface.clone(),
                weight: h.weight,
                last_used_secs: h.last_used_epoch_secs,
                commit_count: h.commit_count,
            })
            .collect();
        habits.sort_by(|a, b| {
            a.reading
                .cmp(&b.reading)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut user_bigrams: Vec<UserSyncBigram> = self
            .user_bigrams
            .iter()
            .flat_map(|(prev, nexts)| {
                nexts.iter().map(move |(next, count, ts)| UserSyncBigram {
                    prev_surface: prev.clone(),
                    next_surface: next.clone(),
                    count: *count,
                    last_used_secs: *ts,
                })
            })
            .collect();
        user_bigrams.sort_by(|a, b| {
            a.prev_surface
                .cmp(&b.prev_surface)
                .then_with(|| a.next_surface.cmp(&b.next_surface))
        });

        let mut app_affinity: Vec<UserSyncAppAffinity> = self
            .app_affinity
            .iter()
            .map(|(PairKey(app, surface), count)| UserSyncAppAffinity {
                app_bundle_id: app.clone(),
                surface: surface.clone(),
                count: *count,
            })
            .collect();
        app_affinity.sort_by(|a, b| {
            a.app_bundle_id
                .cmp(&b.app_bundle_id)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut negative_feedback: Vec<UserSyncNegativeFeedback> = self
            .negative_overrides
            .iter()
            .flat_map(|(r, list)| {
                list.iter()
                    .map(move |(rej, pref, count)| UserSyncNegativeFeedback {
                        reading: r.clone(),
                        rejected_surface: rej.clone(),
                        preferred_surface: pref.clone(),
                        count: *count,
                    })
            })
            .collect();
        negative_feedback.sort_by(|a, b| {
            a.reading
                .cmp(&b.reading)
                .then_with(|| a.rejected_surface.cmp(&b.rejected_surface))
                .then_with(|| a.preferred_surface.cmp(&b.preferred_surface))
        });

        let exported_at_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());

        UserSyncSnapshot {
            version: 1,
            exported_at_secs,
            cleared_before_epoch: self.cleared_before_epoch,
            habits,
            user_bigrams,
            app_affinity,
            negative_feedback,
        }
    }

    /// Performs an idempotent, lossless incremental merge of a `.chimesync` [`UserSyncSnapshot`]
    /// into both RAM indexes and `SQLite` WAL storage using element-wise `max` semantics so
    /// repeated `AirDrop` or iCloud syncs between Mac and iPhone never double-count frequencies
    /// and never resurrect habits cleared before `cleared_before_epoch`.
    ///
    /// # Errors
    ///
    /// Returns a [`rusqlite::Error`] if the backing `SQLite` transaction fails.
    #[allow(clippy::too_many_lines)]
    pub fn import_sync_snapshot(
        &mut self,
        snapshot: UserSyncSnapshot,
    ) -> rusqlite::Result<UserSyncImportReport> {
        let mut habits_merged = 0usize;
        let mut bigrams_merged = 0usize;
        let mut app_affinity_merged = 0usize;
        let mut negative_feedback_merged = 0usize;

        let local_cleared_before = self.cleared_before_epoch;
        let effective_clear = local_cleared_before.max(snapshot.cleared_before_epoch);

        if let Some(conn) = &self.conn {
            conn.execute_batch("BEGIN IMMEDIATE;")?;
        }

        let merge_result: rusqlite::Result<()> = (|| {
            if effective_clear > local_cleared_before {
                self.cleared_before_epoch = effective_clear;
                let before_len = self.habits.len();
                self.habits
                    .retain(|_, habit| habit.last_used_epoch_secs >= effective_clear);
                if self.habits.len() != before_len {
                    self.rebuild_custom_phrase_index();
                }
                self.user_bigrams.retain(|_, list| {
                    list.retain(|(_, _, ts)| *ts >= effective_clear);
                    !list.is_empty()
                });
                if let Some(conn) = &self.conn {
                    Self::persist_cleared_before(conn, effective_clear)?;
                    let cutoff = i64::try_from(effective_clear).unwrap_or(i64::MAX);
                    conn.prepare_cached("DELETE FROM user_habits WHERE last_used_secs < ?1")?
                        .execute(params![cutoff])?;
                    conn.prepare_cached("DELETE FROM user_bigrams WHERE last_used_secs < ?1")?
                        .execute(params![cutoff])?;
                }
            }

            for h in snapshot.habits {
                if h.reading.is_empty()
                    || h.surface.is_empty()
                    || !h.weight.is_finite()
                    || h.last_used_secs < effective_clear
                {
                    continue;
                }
                let weight = h.weight.clamp(0.0, 20.0);
                let count = h.commit_count.max(1);
                let key = PairKey(h.reading.clone(), h.surface.clone());
                let merged = match self.habits.get(&key) {
                    Some(existing) => UserHabit {
                        weight: existing.weight.max(weight),
                        last_used_epoch_secs: existing.last_used_epoch_secs.max(h.last_used_secs),
                        commit_count: existing.commit_count.max(count),
                    },
                    None => UserHabit {
                        weight,
                        last_used_epoch_secs: h.last_used_secs,
                        commit_count: count,
                    },
                };
                self.index_custom_phrase(&h.reading, &h.surface, merged.weight);
                self.habits.insert(key, merged.clone());
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO user_habits (reading, surface, weight, last_used_secs, \
                         commit_count)
                         VALUES (?1, ?2, ?3, ?4, ?5)
                         ON CONFLICT(reading, surface) DO UPDATE SET
                           weight = MAX(weight, excluded.weight),
                           last_used_secs = MAX(last_used_secs, excluded.last_used_secs),
                           commit_count = MAX(commit_count, excluded.commit_count)",
                    )?
                    .execute(params![
                        h.reading,
                        h.surface,
                        merged.weight,
                        merged.last_used_epoch_secs.cast_signed(),
                        merged.commit_count.cast_signed(),
                    ])?;
                }
                habits_merged += 1;
            }

            for b in snapshot.user_bigrams {
                if b.prev_surface.is_empty()
                    || b.next_surface.is_empty()
                    || b.count == 0
                    || b.last_used_secs < effective_clear
                {
                    continue;
                }
                let list = self.user_bigrams.entry(b.prev_surface.clone()).or_default();
                let (merged_count, merged_ts) = if let Some(existing) =
                    list.iter_mut().find(|(n, _, _)| *n == b.next_surface)
                {
                    existing.1 = existing.1.max(b.count);
                    existing.2 = existing.2.max(b.last_used_secs);
                    (existing.1, existing.2)
                } else {
                    list.push((b.next_surface.clone(), b.count, b.last_used_secs));
                    (b.count, b.last_used_secs)
                };
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO user_bigrams (prev_surface, next_surface, count, \
                         last_used_secs)
                         VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT(prev_surface, next_surface) DO UPDATE SET
                           count = MAX(count, excluded.count),
                           last_used_secs = MAX(last_used_secs, excluded.last_used_secs)",
                    )?
                    .execute(params![
                        b.prev_surface,
                        b.next_surface,
                        merged_count,
                        merged_ts.cast_signed()
                    ])?;
                }
                bigrams_merged += 1;
            }
            for list in self.user_bigrams.values_mut() {
                list.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| y.2.cmp(&x.2)));
            }

            for a in snapshot.app_affinity {
                if a.app_bundle_id.is_empty() || a.surface.is_empty() || a.count == 0 {
                    continue;
                }
                let key = PairKey(a.app_bundle_id.clone(), a.surface.clone());
                let entry = self.app_affinity.entry(key).or_insert(0);
                *entry = (*entry).max(a.count);
                let merged_count = *entry;
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO app_affinity (app_bundle_id, surface, count)
                         VALUES (?1, ?2, ?3)
                         ON CONFLICT(app_bundle_id, surface) DO UPDATE SET
                           count = MAX(count, excluded.count)",
                    )?
                    .execute(params![
                        a.app_bundle_id,
                        a.surface,
                        merged_count
                    ])?;
                }
                app_affinity_merged += 1;
            }

            for nf in snapshot.negative_feedback {
                if nf.reading.is_empty()
                    || nf.rejected_surface.is_empty()
                    || nf.preferred_surface.is_empty()
                    || nf.count == 0
                {
                    continue;
                }
                let merged_count = self.upsert_negative_override_ram(
                    &nf.reading,
                    &nf.rejected_surface,
                    &nf.preferred_surface,
                    nf.count,
                    false,
                );
                if let Some(conn) = &self.conn {
                    conn.prepare_cached(
                        "INSERT INTO negative_feedback (reading, rejected_surface, \
                         preferred_surface, count)
                         VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT(reading, rejected_surface, preferred_surface) DO UPDATE SET
                           count = MAX(count, excluded.count)",
                    )?
                    .execute(params![
                        nf.reading,
                        nf.rejected_surface,
                        nf.preferred_surface,
                        merged_count,
                    ])?;
                }
                negative_feedback_merged += 1;
            }

            Ok(())
        })();

        if let Some(conn) = &self.conn {
            if merge_result.is_ok() {
                conn.execute_batch("COMMIT;")?;
            } else {
                let _ = conn.execute_batch("ROLLBACK;");
                // Re-sync RAM from SQLite so partial failure never leaves RAM ahead of disk.
                let _ = self.reload_from_db();
            }
        }
        merge_result?;

        Ok(UserSyncImportReport {
            habits_merged,
            bigrams_merged,
            app_affinity_merged,
            negative_feedback_merged,
            total_habits: self.habits.len(),
        })
    }

    /// Reloads personal language habits, bigrams, app affinities, and negative overrides from
    /// the backing `SQLite` database into RAM (used when another process such as `Chime.app`
    /// completes a `.chimesync` import into the shared App Group DB).
    ///
    /// # Errors
    ///
    /// Returns a [`rusqlite::Error`] if querying the backing `SQLite` database fails.
    pub fn reload_from_db(&mut self) -> rusqlite::Result<()> {
        let Some(conn) = self.conn.take() else {
            return Ok(());
        };
        let reload_res = self.load_tables_from_conn(&conn);
        self.conn = Some(conn);
        reload_res
    }

    /// Returns whether `app_bundle_id` belongs to a developer / technical host application.
    #[must_use]
    pub fn is_developer_app(app_bundle_id: &str) -> bool {
        let lower = app_bundle_id.to_ascii_lowercase();
        [
            "vscode",
            "ghostty",
            "terminal",
            "iterm",
            "xcode",
            "jetbrains",
            "cursor",
            "zed",
            "warp",
            "alacritty",
            "kitty",
        ]
        .iter()
        .any(|pat| lower.contains(pat))
    }

    fn index_custom_phrase(&mut self, reading: &str, surface: &str, weight: f32) {
        let _ = self.reading_trie.update(reading, 1);
        let list = self.custom_words.entry(reading.to_string()).or_default();
        if let Some(existing) = list.iter_mut().find(|(s, _)| s == surface) {
            existing.1 = weight;
        } else {
            list.push((surface.to_string(), weight));
        }
        list.sort_by(|a, b| b.1.total_cmp(&a.1));
    }

    fn decay_weight(weight: f32, last_secs: u64, now_secs: u64) -> f32 {
        let elapsed_days =
            f64::from(u32::try_from(now_secs.saturating_sub(last_secs)).unwrap_or(u32::MAX))
                / 86_400.0;
        #[allow(clippy::cast_possible_truncation)]
        let factor = (-0.0495 * elapsed_days).exp() as f32;
        weight * factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_persist_habits_and_negative_feedback_in_sqlite_wal() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let db_path = dir.path().join("user_store.db");

        {
            let mut store =
                UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
            store.record_commit("wsm", "为什么呢", "com.tencent.xinWeChat", 1_000);
            store.record_negative_feedback("shishi", "事实", "试试");
            store.record_negative_feedback("shishi", "事实", "试试");
        }

        let reloaded = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        assert_eq!(reloaded.habit_count(), 1);
        assert_eq!(reloaded.lookup_custom_phrases("wsm")[0].0, "为什么呢");

        let preferred_boost =
            reloaded.score_boost("shishi", "试试", "com.tencent.xinWeChat", 1_050);
        let rejected_boost = reloaded.score_boost("shishi", "事实", "com.tencent.xinWeChat", 1_050);
        assert!(preferred_boost - rejected_boost > 3.0);
    }

    #[test]
    fn test_should_export_and_idempotently_merge_user_sync_snapshot() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let mac_db = dir.path().join("mac.db");
        let ios_db = dir.path().join("ios.db");

        let snapshot = {
            let mut mac = UserStore::open_sqlite(&mac_db).unwrap_or_else(|_| std::process::abort());
            mac.record_commit("shoujinti", "瘦金体", "com.tencent.xinWeChat", 2_000);
            mac.record_bigram("宋徽宗", "瘦金体", 2_000);
            mac.record_negative_feedback("yuankai", "圆凯", "颜楷");
            mac.export_sync_snapshot()
        };
        assert_eq!(snapshot.version, 1);
        assert_eq!(snapshot.habits.len(), 1);
        assert_eq!(snapshot.user_bigrams.len(), 1);
        assert_eq!(snapshot.negative_feedback.len(), 1);

        let mut ios = UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        ios.record_commit("lanling", "兰亭行楷", "ios.keyboard", 1_500);

        let report1 = ios
            .import_sync_snapshot(snapshot.clone())
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(report1.habits_merged, 1);
        assert_eq!(report1.bigrams_merged, 1);
        assert_eq!(report1.total_habits, 2);

        // Idempotent re-import must not inflate counts or duplicate rows.
        let report2 = ios
            .import_sync_snapshot(snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(report2.total_habits, 2);

        // Second handle simulating live keyboard extension picks up synced habits via
        // reload_from_db.
        let mut live_kbd =
            UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        live_kbd
            .reload_from_db()
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(live_kbd.habit_count(), 2);
        assert_eq!(live_kbd.lookup_custom_phrases("shoujinti")[0].0, "瘦金体");
    }

    #[test]
    fn test_should_suppress_cleared_habits_and_bigrams_across_sync() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let mac_db = dir.path().join("mac_tombstone.db");
        let ios_db = dir.path().join("ios_tombstone.db");

        // 1. Both devices start with old habits/bigrams from t = 1_000.
        let mut mac = UserStore::open_sqlite(&mac_db).unwrap_or_else(|_| std::process::abort());
        mac.record_commit("jiuci", "旧词", "com.apple.Notes", 1_000);
        mac.record_bigram("昨天", "旧词", 1_000);
        let stale_mac_snapshot = mac.export_sync_snapshot();

        let mut ios = UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        ios.record_commit("jiuci", "旧词", "ios.keyboard", 1_000);
        ios.record_bigram("昨天", "旧词", 1_000);
        ios.record_commit("xinci", "新词", "ios.keyboard", 3_000);
        ios.record_bigram("明天", "新词", 3_000);

        // 2. Mac clears all habits at t = 2_000, then learns a post-clear habit at t = 2_500.
        mac.clear_all_at(2_000);
        assert_eq!(mac.cleared_before_epoch(), 2_000);
        assert_eq!(mac.habit_count(), 0);
        mac.record_commit("houxu", "后续词", "com.apple.Notes", 2_500);
        let cleared_mac_snapshot = mac.export_sync_snapshot();
        assert_eq!(cleared_mac_snapshot.cleared_before_epoch, 2_000);

        // 3. Re-importing stale snapshot into Mac must NOT resurrect pre-clear items.
        let stale_res = mac
            .import_sync_snapshot(stale_mac_snapshot.clone())
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(stale_res.habits_merged, 0);
        assert_eq!(stale_res.bigrams_merged, 0);
        assert_eq!(mac.habit_count(), 1);
        assert_eq!(mac.lookup_custom_phrases("jiuci"), []);
        assert_eq!(mac.bigram_boost("昨天", "旧词"), 0.0);

        // 4. iPhone imports Mac's post-clear snapshot: local items < 2_000 are pruned, items >=
        //    2_000 survive, and Mac's new item at 2_500 merges cleanly.
        let ios_res = ios
            .import_sync_snapshot(cleared_mac_snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(ios_res.habits_merged, 1);
        assert_eq!(ios.cleared_before_epoch(), 2_000);
        assert_eq!(ios.habit_count(), 2);
        assert_eq!(ios.lookup_custom_phrases("jiuci"), []);
        assert_eq!(ios.lookup_custom_phrases("xinci")[0].0, "新词");
        assert_eq!(ios.lookup_custom_phrases("houxu")[0].0, "后续词");
        assert_eq!(ios.bigram_boost("昨天", "旧词"), 0.0);
        assert!(ios.bigram_boost("明天", "新词") > 0.0);

        // 5. Reopening SQLite preserves `cleared_before_epoch` and pruned rows durably.
        drop(ios);
        let mut reopened_ios =
            UserStore::open_sqlite(&ios_db).unwrap_or_else(|_| std::process::abort());
        assert_eq!(reopened_ios.cleared_before_epoch(), 2_000);
        assert_eq!(reopened_ios.habit_count(), 2);
        let after_reopen = reopened_ios
            .import_sync_snapshot(stale_mac_snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(after_reopen.habits_merged, 0);
        assert_eq!(after_reopen.bigrams_merged, 0);
        assert_eq!(reopened_ios.lookup_custom_phrases("jiuci"), []);
    }

    #[test]
    fn test_should_deserialize_v1_sync_payload_without_cleared_before_epoch() {
        use serde::{
            Deserialize as _,
            de::{
                DeserializeSeed, MapAccess,
                value::{Error as DeError, MapAccessDeserializer},
            },
        };

        struct LegacyV1Map {
            step: u8,
        }

        impl<'de> MapAccess<'de> for LegacyV1Map {
            type Error = DeError;

            fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
            where
                K: DeserializeSeed<'de>,
            {
                let key = match self.step {
                    0 => "version",
                    1 => "exported_at_secs",
                    _ => return Ok(None),
                };
                self.step += 1;
                seed.deserialize(serde::de::value::StrDeserializer::new(key))
                    .map(Some)
            }

            fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
            where
                V: DeserializeSeed<'de>,
            {
                match self.step {
                    1 => seed.deserialize(serde::de::value::U32Deserializer::new(1)),
                    2 => seed.deserialize(serde::de::value::U64Deserializer::new(1_700_000_000)),
                    _ => Err(serde::de::Error::custom("unexpected step")),
                }
            }
        }

        let mut snapshot =
            UserSyncSnapshot::deserialize(MapAccessDeserializer::new(LegacyV1Map { step: 0 }))
                .unwrap_or_else(|_| std::process::abort());
        assert_eq!(snapshot.version, 1);
        assert_eq!(snapshot.exported_at_secs, 1_700_000_000);
        assert_eq!(snapshot.cleared_before_epoch, 0);
        assert_eq!(snapshot.habits.len(), 0);

        snapshot.habits.push(UserSyncHabit {
            reading: "chime".to_string(),
            surface: "清鸣".to_string(),
            weight: 2.5,
            last_used_secs: 1_699_999_900,
            commit_count: 3,
        });

        let mut store = UserStore::new();
        let report = store
            .import_sync_snapshot(snapshot)
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(report.habits_merged, 1);
        assert_eq!(store.lookup_custom_phrases("chime")[0].0, "清鸣");

        // `clear_all()` stamps a non-zero current epoch watermark.
        store.clear_all();
        assert!(store.cleared_before_epoch() > 0);
        assert_eq!(store.habit_count(), 0);
    }
}
