//! Offline date & time shortcut expansion (`rq`/`riqi`/`date`, `sj`/`shijian`/`time`,
//! `xq`/`xingqi`/`week`) injected as non-intrusive candidates without displacing slot `#1`
//! (GitHub #41). Uses 100% safe Rust (`#![forbid(unsafe_code)]`) with a minimal `TZif` v2/v3
//! `/etc/localtime` parser for DST-accurate local wall-clock time on macOS and iOS.

use chime_decoder::{Candidate, MatchKind};

/// Calendar components in local wall-clock time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalDateTime {
    /// Four-digit Gregorian year (e.g. `2026`).
    pub year: i32,
    /// Month `1..=12`.
    pub month: u32,
    /// Day of month `1..=31`.
    pub day: u32,
    /// Day of week `0` = Sunday .. `6` = Saturday.
    pub weekday: u32,
    /// Hour `0..=23`.
    pub hour: u32,
    /// Minute `0..=59`.
    pub minute: u32,
    /// Second `0..=59`.
    pub second: u32,
}

impl LocalDateTime {
    /// Resolves local wall-clock calendar components for a Unix timestamp (`epoch_secs`).
    #[must_use]
    pub fn from_epoch_secs(epoch_secs: u64) -> Self {
        let offset_secs = local_utc_offset_secs(epoch_secs);
        let shifted = i64::try_from(epoch_secs)
            .unwrap_or(0)
            .saturating_add(i64::from(offset_secs));
        civil_from_signed_epoch_secs(shifted)
    }
}

/// Reads `/etc/localtime` (`TZif` v2/v3) in pure safe Rust and returns the local UTC offset in
/// seconds at `epoch_secs` (falling back to `0` UTC if unavailable).
fn local_utc_offset_secs(epoch_secs: u64) -> i32 {
    let Ok(data) = std::fs::read("/etc/localtime") else {
        return 0;
    };
    parse_tzif_offset_secs(&data, i64::try_from(epoch_secs).unwrap_or(0)).unwrap_or(0)
}

/// Parses a `TZif` v2/v3 binary buffer and returns the UTC offset (in seconds) active at
/// `epoch_secs`.
#[must_use]
pub fn parse_tzif_offset_secs(data: &[u8], epoch_secs: i64) -> Option<i32> {
    if data.len() < 44 || &data[..4] != b"TZif" {
        return None;
    }
    // Locate the 64-bit v2/v3 payload header (immediately after the v1 block).
    let v2_pos = data
        .windows(4)
        .enumerate()
        .skip(4)
        .find_map(|(idx, w)| (w == b"TZif").then_some(idx))?;
    let hdr = data.get(v2_pos..v2_pos + 44)?;
    let read_u32 = |off: usize| -> Option<usize> {
        let bytes: [u8; 4] = hdr.get(off..off + 4)?.try_into().ok()?;
        usize::try_from(u32::from_be_bytes(bytes)).ok()
    };
    let timecnt = read_u32(32)?;
    let typecnt = read_u32(36)?;
    if typecnt == 0 {
        return None;
    }
    let times_start = v2_pos + 44;
    let idxs_start = times_start.checked_add(timecnt.checked_mul(8)?)?;
    let types_start = idxs_start.checked_add(timecnt)?;
    let types_end = types_start.checked_add(typecnt.checked_mul(6)?)?;
    if types_end > data.len() {
        return None;
    }

    let mut chosen_type = 0usize;
    for i in 0..timecnt {
        let t_off = times_start + i * 8;
        let t_bytes: [u8; 8] = data[t_off..t_off + 8].try_into().ok()?;
        let t = i64::from_be_bytes(t_bytes);
        if t <= epoch_secs {
            chosen_type = usize::from(data[idxs_start + i]);
        } else {
            break;
        }
    }
    if chosen_type >= typecnt {
        chosen_type = 0;
    }
    let tt_off = types_start + chosen_type * 6;
    let ut_bytes: [u8; 4] = data[tt_off..tt_off + 4].try_into().ok()?;
    Some(i32::from_be_bytes(ut_bytes))
}

/// Howard Hinnant's civil-from-days calendar conversion from a UTC (or locally shifted) timestamp.
#[must_use]
pub fn utc_from_epoch_secs(epoch_secs: u64) -> LocalDateTime {
    civil_from_signed_epoch_secs(i64::try_from(epoch_secs).unwrap_or(0))
}

fn civil_from_signed_epoch_secs(shifted_secs: i64) -> LocalDateTime {
    let secs_per_day = 86_400_i64;
    let days_since_epoch = shifted_secs.div_euclid(secs_per_day);
    let secs_of_day = u32::try_from(shifted_secs.rem_euclid(secs_per_day)).unwrap_or(0);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    // 1970-01-01 was Thursday (4).
    let weekday = u32::try_from((days_since_epoch + 4).rem_euclid(7)).unwrap_or(0);

    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = i32::try_from(if m <= 2 { y + 1 } else { y }).unwrap_or(1970);

    LocalDateTime {
        year,
        month: u32::try_from(m).unwrap_or(1),
        day: u32::try_from(d).unwrap_or(1),
        weekday,
        hour,
        minute,
        second,
    }
}

/// Returns dynamic date/time strings for shortcut inputs (`rq`/`riqi`/`date`, `sj`/`shijian`/`time`,
/// `xq`/`xingqi`/`week`). Returns an empty `Vec` for all other inputs.
#[must_use]
pub fn date_time_expansions(raw_input: &str, dt: LocalDateTime) -> Vec<String> {
    let key = raw_input.trim().to_ascii_lowercase();
    let (zh_wday, short_wday, en_wday) = match dt.weekday {
        0 => ("星期日", "周日", "Sunday"),
        1 => ("星期一", "周一", "Monday"),
        2 => ("星期二", "周二", "Tuesday"),
        3 => ("星期三", "周三", "Wednesday"),
        4 => ("星期四", "周四", "Thursday"),
        5 => ("星期五", "周五", "Friday"),
        _ => ("星期六", "周六", "Saturday"),
    };
    match key.as_str() {
        "rq" | "riqi" | "date" => vec![
            format!("{:04}-{:02}-{:02}", dt.year, dt.month, dt.day),
            format!("{}年{}月{}日", dt.year, dt.month, dt.day),
            format!("{:04}/{:02}/{:02}", dt.year, dt.month, dt.day),
        ],
        "sj" | "shijian" | "time" => vec![
            format!("{:02}:{:02}", dt.hour, dt.minute),
            format!("{:02}:{:02}:{:02}", dt.hour, dt.minute, dt.second),
            format!(
                "{:04}-{:02}-{:02} {:02}:{:02}",
                dt.year, dt.month, dt.day, dt.hour, dt.minute
            ),
        ],
        "xq" | "xingqi" | "week" => vec![
            zh_wday.to_string(),
            short_wday.to_string(),
            format!("{:04}-{:02}-{:02} {zh_wday}", dt.year, dt.month, dt.day),
            en_wday.to_string(),
        ],
        _ => Vec::new(),
    }
}

/// Returns `true` when `(reading, text)` is a dynamic date/time shortcut expansion that must NOT
/// be persisted into long-term `user_habits` or `negative_feedback` (so picking today's date never
/// demotes `日期` or resurfaces stale dates tomorrow).
#[must_use]
pub fn is_ephemeral_date_time_expansion(reading: &str, text: &str) -> bool {
    let key = reading.trim().to_ascii_lowercase();
    match key.as_str() {
        "rq" | "riqi" | "date" => {
            text.chars().any(|c| c.is_ascii_digit())
                && (text.contains('-') || text.contains('/') || text.contains('年'))
        }
        "sj" | "shijian" | "time" => {
            text.chars().any(|c| c.is_ascii_digit()) && text.contains(':')
        }
        "xq" | "xingqi" | "week" => {
            text.starts_with("星期")
                || text.starts_with('周')
                || text.contains("星期")
                || matches!(
                    text,
                    "Sunday"
                        | "Monday"
                        | "Tuesday"
                        | "Wednesday"
                        | "Thursday"
                        | "Friday"
                        | "Saturday"
                )
        }
        _ => false,
    }
}

/// Injects offline date/time candidates into `candidates` starting at slot `#2` (never stealing
/// slot `#1` from primary Chinese words) when `enabled == true`.
pub fn inject_date_time_candidates(
    candidates: &mut Vec<Candidate>,
    raw_input: &str,
    epoch_secs: u64,
    enabled: bool,
) {
    if !enabled || raw_input.is_empty() {
        return;
    }
    let dt = LocalDateTime::from_epoch_secs(epoch_secs);
    inject_date_time_candidates_with_dt(candidates, raw_input, dt);
}

fn inject_date_time_candidates_with_dt(
    candidates: &mut Vec<Candidate>,
    raw_input: &str,
    dt: LocalDateTime,
) {
    let items = date_time_expansions(raw_input, dt);
    if items.is_empty() {
        return;
    }
    let consumed_bytes = raw_input.len();
    let base_score = candidates.first().map_or(-1.0, |c| c.score) - 0.05;
    let insert_at = candidates.len().min(1);
    let mut offset = 0usize;
    for (i, text) in items.into_iter().enumerate() {
        if candidates.iter().any(|c| c.text == text) {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let score = base_score - (i as f32) * 0.01;
        candidates.insert(
            insert_at + offset,
            Candidate {
                text,
                score,
                kind: MatchKind::Exact,
                consumed_bytes,
            },
        );
        offset += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_date_time_shortcuts_expand_without_stealing_slot_one() {
        let dt = LocalDateTime {
            year: 2026,
            month: 12,
            day: 5,
            weekday: 6,
            hour: 14,
            minute: 48,
            second: 9,
        };
        let mut cands = vec![Candidate {
            text: "日期".to_string(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        }];
        inject_date_time_candidates_with_dt(&mut cands, "rq", dt);
        assert_eq!(cands[0].text, "日期");
        assert_eq!(cands[1].text, "2026-12-05");
        assert_eq!(cands[2].text, "2026年12月5日");
        assert_eq!(cands[3].text, "2026/12/05");

        let mut time_cands = vec![Candidate {
            text: "时间".to_string(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        }];
        inject_date_time_candidates_with_dt(&mut time_cands, "sj", dt);
        assert_eq!(time_cands[0].text, "时间");
        assert_eq!(time_cands[1].text, "14:48");
        assert_eq!(time_cands[2].text, "14:48:09");
        assert_eq!(time_cands[3].text, "2026-12-05 14:48");

        let mut wday_cands = vec![Candidate {
            text: "星期".to_string(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 2,
        }];
        inject_date_time_candidates_with_dt(&mut wday_cands, "xq", dt);
        assert_eq!(wday_cands[0].text, "星期");
        assert_eq!(wday_cands[1].text, "星期六");
        assert_eq!(wday_cands[2].text, "周六");

        // Unrelated queries must stay completely untouched.
        let mut other = vec![Candidate {
            text: "你好".to_string(),
            score: -2.0,
            kind: MatchKind::Exact,
            consumed_bytes: 5,
        }];
        inject_date_time_candidates_with_dt(&mut other, "nihao", dt);
        assert_eq!(other.len(), 1);
    }

    #[test]
    fn test_utc_civil_date_math_matches_known_epoch() {
        // 2026-12-05 14:48:09 UTC = Saturday (6)
        let dt = utc_from_epoch_secs(1_796_482_089);
        assert_eq!((dt.year, dt.month, dt.day, dt.weekday), (2026, 12, 5, 6));
        assert_eq!((dt.hour, dt.minute, dt.second), (14, 48, 9));
    }
}
