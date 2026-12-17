"""Shared session ledger with OS locking and atomic updates on a UTC+8 game day."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import time
from uuid import uuid4

from tidekit.core.clock import server_day_key
from tidekit.core.file_io import read_json, write_json
from tidekit.core.fish_rarity import RARE_TIERS, resolve_fish_rarity

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1
MAX_DAYS = 400
MAX_SESSIONS_PER_DAY = 200
BEACH_MODES = ("自动赶海", "beachcombing")
VALID_MODES = ("coastal", "river", *BEACH_MODES)


def stats_dir(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else ROOT
    return base / "config" / "fishing_stats"


def stats_path(root: Path | None = None, account_key: str = "default") -> Path:
    base = stats_dir(root)
    if account_key.startswith("CN:") and account_key[3:].isdigit():
        return base / "CN" / f"{account_key[3:]}.json"
    return base / "default.json"


@contextmanager
def _stats_lock(root: Path | None = None):
    lock_path = stats_dir(root) / "store.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _blank_ledger(account_key: str = "default") -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "fishing_stats",
        "account_key": account_key,
        "updated_at": None,
        "totals": _empty_totals(),
        "days": {},
    }


def _empty_mode_bucket() -> dict:
    return {
        "sessions": 0,
        "completed": 0,
        "casts": 0,
        "catches": 0,
        "gold_catches": 0,
        "purple_catches": 0,
        "gold_rarity_catches": 0,
        "radiant_catches": 0,
        "new_catches": 0,
        "unidentified_catches": 0,
        "eats": 0,
        "escaped": 0,
        "timeouts": 0,
        "duration_secs": 0,
        "last_run_at": None,
    }


def _empty_totals() -> dict:
    return {
        "first_recorded_at": None,
        "active_days": 0,
        "total_sessions": 0,
        "completed_sessions": 0,
        "total_casts": 0,
        "total_catches": 0,
        "total_gold_catches": 0,
        "total_purple_catches": 0,
        "total_gold_rarity_catches": 0,
        "total_radiant_catches": 0,
        "total_new_catches": 0,
        "total_unidentified_catches": 0,
        "total_eats": 0,
        "total_escaped": 0,
        "total_timeouts": 0,
        "total_duration_secs": 0,
        "best_catches_per_hour": 0.0,
        "fish": {},
        "by_mode": {},
    }


def _sanitize_fish_map(fish: dict[str, int] | Counter[str] | None) -> dict[str, int]:
    cleaned: dict[str, int] = {}
    if not isinstance(fish, dict):
        return cleaned
    for raw_name, raw_qty in fish.items():
        name = str(raw_name or "").strip()
        if not name or len(name) > 24:
            continue
        try:
            qty = int(raw_qty)
        except (TypeError, ValueError):
            continue
        if qty > 0:
            cleaned[name] = cleaned.get(name, 0) + qty
    return cleaned


def _catch_rarity(mode, name, observed=None):
    # Beach products have their own rank table, even for names shared with fish.
    if mode in BEACH_MODES:
        rank = str(observed or "").strip().lower()
        return rank if rank in RARE_TIERS else "normal"
    return resolve_fish_rarity(name, observed)


def _sanitize_fish_rarity(fish_rarity: dict[str, str] | None, mode: str = "") -> dict[str, str]:
    cleaned: dict[str, str] = {}
    if not isinstance(fish_rarity, dict):
        return cleaned
    for raw_name, raw_rarity in fish_rarity.items():
        name = str(raw_name or "").strip()
        if not name or len(name) > 24:
            continue
        resolved = _catch_rarity(mode, name, str(raw_rarity or ""))
        if resolved in RARE_TIERS or mode in BEACH_MODES:
            cleaned[name] = resolved
    return cleaned


def _merge_rare_fish_map(
    fish_map: dict[str, int],
    recorded_rarity: dict[str, str] | None = None,
    mode: str = "",
) -> tuple[dict[str, str], int, int]:
    """Build per-species rare map and `(purple_count, gold_count)` from `fish_map` + runtime hints."""
    rarity_map = _sanitize_fish_rarity(recorded_rarity, mode)
    purple_named = 0
    gold_named = 0
    for fname, qty in fish_map.items():
        resolved = _catch_rarity(mode, fname, rarity_map.get(fname))
        if resolved == "gold":
            rarity_map[fname] = "gold"
            gold_named += qty
        elif resolved == "purple":
            rarity_map[fname] = "purple"
            purple_named += qty
        elif mode in BEACH_MODES:
            rarity_map[fname] = "normal"
        else:
            rarity_map.pop(fname, None)
    return rarity_map, purple_named, gold_named


def _sanitize_meta(meta: dict | None) -> dict:
    if not isinstance(meta, dict):
        return {}
    cleaned: dict = {}
    for k, v in list(meta.items())[:24]:
        ks = str(k or "").strip()[:40]
        if not ks or v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            cleaned[ks] = v
    return cleaned


def _recompute_day(day_doc: dict) -> dict:
    sessions = day_doc.get("sessions")
    if not isinstance(sessions, list):
        sessions = []
    if len(sessions) > MAX_SESSIONS_PER_DAY:
        sessions = sessions[-MAX_SESSIONS_PER_DAY:]

    merged_fish: dict[str, int] = {}
    merged_fish_rarity: dict[str, str] = {}
    merged_radiant_fish: dict[str, int] = {}
    by_mode: dict[str, dict] = {}
    total_casts = 0
    total_catches = 0
    total_gold = 0
    total_purple = 0
    total_gold_rarity = 0
    total_radiant = 0
    total_new = 0
    total_unid = 0
    total_eats = 0
    total_escaped = 0
    total_timeouts = 0
    total_duration = 0
    completed_sessions = 0

    for entry in sessions:
        if not isinstance(entry, dict):
            continue
        mode = str(entry.get("mode") or "unknown")
        casts = max(0, int(entry.get("casts") or 0))
        catches = max(0, int(entry.get("catches") or 0))
        gold = max(0, int(entry.get("gold_catches") or 0))
        new_c = max(0, int(entry.get("new_catches") or 0))
        eats = max(0, int(entry.get("eats") or 0))
        escaped = max(0, int(entry.get("escaped") or 0))
        timeouts = max(0, int(entry.get("timeouts") or 0))
        duration = max(0, int(entry.get("duration_secs") or 0))
        status = str(entry.get("status") or "completed")

        fish_map = _sanitize_fish_map(entry.get("fish"))
        radiant_fish_map = _sanitize_fish_map(entry.get("radiant_fish"))
        fish_rarity, named_purple, named_gold_rarity = _merge_rare_fish_map(
            fish_map,
            entry.get("fish_rarity"),
            mode,
        )
        purple = max(named_purple, max(0, int(entry.get("purple_catches") or 0)))
        gold_rarity = max(named_gold_rarity, max(0, int(entry.get("gold_rarity_catches") or 0)))
        radiant = max(sum(radiant_fish_map.values()), max(0, int(entry.get("radiant_catches") or 0)))
        named_total = sum(fish_map.values())
        unid = max(0, catches - named_total)
        entry["fish"] = fish_map
        entry["purple_catches"] = purple
        entry["gold_rarity_catches"] = gold_rarity
        entry["radiant_catches"] = radiant
        if radiant_fish_map:
            entry["radiant_fish"] = radiant_fish_map
        else:
            entry.pop("radiant_fish", None)
        if fish_rarity:
            entry["fish_rarity"] = fish_rarity
        else:
            entry.pop("fish_rarity", None)
        entry["unidentified_catches"] = unid

        for fname, qty in fish_map.items():
            merged_fish[fname] = merged_fish.get(fname, 0) + qty
        for fname, qty in radiant_fish_map.items():
            merged_radiant_fish[fname] = merged_radiant_fish.get(fname, 0) + qty
        for fname, rarity in fish_rarity.items():
            if rarity == "gold" or merged_fish_rarity.get(fname) in (None, "normal"):
                merged_fish_rarity[fname] = rarity

        total_casts += casts
        total_catches += catches
        total_gold += gold
        total_purple += purple
        total_gold_rarity += gold_rarity
        total_radiant += radiant
        total_new += new_c
        total_unid += unid
        total_eats += eats
        total_escaped += escaped
        total_timeouts += timeouts
        total_duration += duration
        if status == "completed":
            completed_sessions += 1

        bucket = by_mode.setdefault(mode, _empty_mode_bucket())
        bucket["sessions"] += 1
        if status == "completed":
            bucket["completed"] += 1
        bucket["casts"] += casts
        bucket["catches"] += catches
        bucket["gold_catches"] += gold
        bucket["purple_catches"] += purple
        bucket["gold_rarity_catches"] += gold_rarity
        bucket["radiant_catches"] += radiant
        bucket["new_catches"] += new_c
        bucket["unidentified_catches"] += unid
        bucket["eats"] += eats
        bucket["escaped"] += escaped
        bucket["timeouts"] += timeouts
        bucket["duration_secs"] += duration
        stamp = entry.get("ended_at") or entry.get("updated_at") or entry.get("started_at")
        if isinstance(stamp, str) and (bucket["last_run_at"] is None or stamp > bucket["last_run_at"]):
            bucket["last_run_at"] = stamp

    summary = {
        "sessions": len(sessions),
        "completed_sessions": completed_sessions,
        "casts": total_casts,
        "catches": total_catches,
        "gold_catches": total_gold,
        "purple_catches": total_purple,
        "gold_rarity_catches": total_gold_rarity,
        "radiant_catches": total_radiant,
        "new_catches": total_new,
        "unidentified_catches": total_unid,
        "eats": total_eats,
        "escaped": total_escaped,
        "timeouts": total_timeouts,
        "duration_secs": total_duration,
        "by_mode": by_mode,
    }
    res = {
        "summary": summary,
        "fish": merged_fish,
        "sessions": sessions,
    }
    if merged_fish_rarity:
        res["fish_rarity"] = merged_fish_rarity
    if merged_radiant_fish:
        res["radiant_fish"] = merged_radiant_fish
    return res


def _recompute_totals(days: dict[str, dict]) -> dict:
    totals = _empty_totals()
    fish_stats: dict[str, dict] = {}
    by_mode: dict[str, dict] = {}
    active_days = 0
    first_at: str | None = None
    best_cph = 0.0

    for day_key in sorted(days.keys()):
        day_doc = days.get(day_key)
        if not isinstance(day_doc, dict):
            continue
        sessions = day_doc.get("sessions") or []
        if not sessions:
            continue
        active_days += 1
        for entry in sessions:
            if not isinstance(entry, dict):
                continue
            started = entry.get("started_at")
            if isinstance(started, str) and (first_at is None or started < first_at):
                first_at = started

            mode = str(entry.get("mode") or "unknown")
            casts = max(0, int(entry.get("casts") or 0))
            catches = max(0, int(entry.get("catches") or 0))
            gold = max(0, int(entry.get("gold_catches") or 0))
            entry_fish = entry.get("fish") or {}
            entry_rarity, named_purple, named_gold_rarity = _merge_rare_fish_map(
                entry_fish if isinstance(entry_fish, dict) else {},
                entry.get("fish_rarity"),
                mode,
            )
            purple = max(named_purple, max(0, int(entry.get("purple_catches") or 0)))
            gold_rarity = max(named_gold_rarity, max(0, int(entry.get("gold_rarity_catches") or 0)))
            entry_radiant_fish = _sanitize_fish_map(entry.get("radiant_fish"))
            radiant = max(sum(entry_radiant_fish.values()), max(0, int(entry.get("radiant_catches") or 0)))
            new_c = max(0, int(entry.get("new_catches") or 0))
            unid = max(0, int(entry.get("unidentified_catches") or 0))
            eats = max(0, int(entry.get("eats") or 0))
            escaped = max(0, int(entry.get("escaped") or 0))
            timeouts = max(0, int(entry.get("timeouts") or 0))
            duration = max(0, int(entry.get("duration_secs") or 0))
            status = str(entry.get("status") or "completed")

            totals["total_sessions"] += 1
            if status == "completed":
                totals["completed_sessions"] += 1
            totals["total_casts"] += casts
            totals["total_catches"] += catches
            totals["total_gold_catches"] += gold
            totals["total_purple_catches"] += purple
            totals["total_gold_rarity_catches"] += gold_rarity
            totals["total_radiant_catches"] += radiant
            totals["total_new_catches"] += new_c
            totals["total_unidentified_catches"] += unid
            totals["total_eats"] += eats
            totals["total_escaped"] += escaped
            totals["total_timeouts"] += timeouts
            totals["total_duration_secs"] += duration

            if duration >= 180 and catches >= 3:
                cph = round(catches / (duration / 3600.0), 1)
                if cph > best_cph:
                    best_cph = cph

            stamp = entry.get("ended_at") or entry.get("updated_at") or started
            bucket = by_mode.setdefault(mode, _empty_mode_bucket())
            bucket["sessions"] += 1
            if status == "completed":
                bucket["completed"] += 1
            bucket["casts"] += casts
            bucket["catches"] += catches
            bucket["gold_catches"] += gold
            bucket["purple_catches"] += purple
            bucket["gold_rarity_catches"] += gold_rarity
            bucket["radiant_catches"] += radiant
            bucket["new_catches"] += new_c
            bucket["unidentified_catches"] += unid
            bucket["eats"] += eats
            bucket["escaped"] += escaped
            bucket["timeouts"] += timeouts
            bucket["duration_secs"] += duration
            if isinstance(stamp, str) and (bucket["last_run_at"] is None or stamp > bucket["last_run_at"]):
                bucket["last_run_at"] = stamp

            for fname, qty in entry_fish.items():
                if not isinstance(qty, int) or qty <= 0:
                    continue
                frec = fish_stats.setdefault(fname, {"count": 0, "last_caught_at": None})
                frec["count"] += qty
                resolved_rarity = entry_rarity.get(fname) or _catch_rarity(mode, fname)
                if resolved_rarity == "gold" or (resolved_rarity == "purple" and frec.get("rarity") != "gold"):
                    frec["rarity"] = resolved_rarity
                if isinstance(stamp, str) and (frec["last_caught_at"] is None or stamp > frec["last_caught_at"]):
                    frec["last_caught_at"] = stamp
            for fname, rqty in entry_radiant_fish.items():
                if rqty <= 0:
                    continue
                frec = fish_stats.setdefault(fname, {"count": 0, "last_caught_at": None})
                frec["radiant_count"] = int(frec.get("radiant_count") or 0) + rqty
                resolved_rarity = entry_rarity.get(fname) or _catch_rarity(mode, fname)
                if resolved_rarity == "gold" or (resolved_rarity == "purple" and frec.get("rarity") != "gold"):
                    frec["rarity"] = resolved_rarity
                if isinstance(stamp, str) and (frec["last_caught_at"] is None or stamp > frec["last_caught_at"]):
                    frec["last_caught_at"] = stamp

    totals["first_recorded_at"] = first_at
    totals["active_days"] = active_days
    totals["best_catches_per_hour"] = best_cph
    totals["fish"] = fish_stats
    totals["by_mode"] = by_mode
    return totals


def upsert_fishing_session(
    *,
    session_id: str,
    mode: str,
    started_at: str,
    day_key: str,
    casts: int = 0,
    catches: int = 0,
    gold_catches: int = 0,
    purple_catches: int = 0,
    gold_rarity_catches: int = 0,
    radiant_catches: int = 0,
    new_catches: int = 0,
    eats: int = 0,
    escaped: int = 0,
    timeouts: int = 0,
    red_pauses: int = 0,
    duration_secs: int = 0,
    status: str = "running",
    stop_reason: str = "",
    record_harvest: bool = True,
    fish: dict[str, int] | Counter[str] | None = None,
    fish_rarity: dict[str, str] | None = None,
    radiant_fish: dict[str, int] | Counter[str] | None = None,
    meta: dict | None = None,
    ended_at: str | None = None,
    root: Path | None = None,
    account_key: str = "default",
) -> bool:
    """Atomically upsert one fishing session entry and recompute day & lifetime summaries."""
    if os.environ.get("TIDEKIT_FISHING_STATS") == "0":
        return False

    path = stats_path(root, account_key)
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    fish_map = _sanitize_fish_map(fish)
    radiant_fish_map = _sanitize_fish_map(radiant_fish)
    merged_rarity, named_purple, named_gold_rarity = _merge_rare_fish_map(fish_map, fish_rarity, mode)
    safe_catches = max(0, int(catches or 0))
    entry: dict = {
        "id": f"{day_key}-{session_id}",
        "session_id": str(session_id),
        "mode": str(mode if mode in VALID_MODES else "unknown"),
        "started_at": str(started_at),
        "updated_at": now_iso,
        "ended_at": str(ended_at) if ended_at else None,
        "duration_secs": max(0, int(duration_secs or 0)),
        "status": str(status or "running"),
        "stop_reason": str(stop_reason or ""),
        "casts": max(0, int(casts or 0)),
        "catches": safe_catches,
        "gold_catches": max(0, int(gold_catches or 0)),
        "purple_catches": max(named_purple, max(0, int(purple_catches or 0))),
        "gold_rarity_catches": max(named_gold_rarity, max(0, int(gold_rarity_catches or 0))),
        "radiant_catches": max(sum(radiant_fish_map.values()), max(0, int(radiant_catches or 0))),
        "new_catches": max(0, int(new_catches or 0)),
        "unidentified_catches": max(0, safe_catches - sum(fish_map.values())),
        "eats": max(0, int(eats or 0)),
        "escaped": max(0, int(escaped or 0)),
        "timeouts": max(0, int(timeouts or 0)),
        "red_pauses": max(0, int(red_pauses or 0)),
        "record_harvest": bool(record_harvest),
        "fish": fish_map,
    }
    if merged_rarity:
        entry["fish_rarity"] = merged_rarity
    if radiant_fish_map:
        entry["radiant_fish"] = radiant_fish_map
    clean_meta = _sanitize_meta(meta)
    if clean_meta:
        entry["meta"] = clean_meta

    with _stats_lock(root):
        doc = read_json(path, default=None)
        if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
            doc = _blank_ledger(account_key)
        days = doc.get("days")
        if not isinstance(days, dict):
            days = {}
            doc["days"] = days
        day_doc = days.get(day_key)
        if not isinstance(day_doc, dict):
            day_doc = {"summary": {}, "fish": {}, "sessions": []}
        sessions = list(day_doc.get("sessions") or [])
        replaced = False
        for idx, existing in enumerate(sessions):
            if isinstance(existing, dict) and existing.get("session_id") == session_id:
                entry["id"] = existing.get("id") or entry["id"]
                sessions[idx] = entry
                replaced = True
                break
        if not replaced:
            sessions.append(entry)
        day_doc["sessions"] = sessions
        days[day_key] = _recompute_day(day_doc)
        if len(days) > MAX_DAYS:
            for old_day in sorted(days.keys())[:-MAX_DAYS]:
                del days[old_day]
        doc["totals"] = _recompute_totals(days)
        doc["updated_at"] = now_iso
        write_json(path, doc)
    return True


def try_upsert_fishing_session(**kwargs) -> bool:
    """Best-effort wrapper that never interrupts active fishing."""
    try:
        return upsert_fishing_session(**kwargs)
    except Exception:
        return False


class FishingSessionTracker:
    """Incremental live tracker for a single fishing session."""

    def __init__(
        self,
        mode: str,
        *,
        record_harvest: bool = True,
        meta: dict | None = None,
        root: Path | None = None,
        min_flush_interval_s: float = 2.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.mode = mode if mode in VALID_MODES else "unknown"
        self.record_harvest = bool(record_harvest)
        self.meta: dict = dict(meta or {})
        self.root = root
        self.min_flush_interval_s = max(0.0, float(min_flush_interval_s))
        # Active running-time clock: callers inside a task session pass
        # `task_control.active_clock()` so pauses are excluded from duration.
        # The resident assist and ad-hoc callers keep the plain monotonic clock.
        self._clock = clock if clock is not None else time.monotonic

        now_dt = datetime.now().astimezone()
        self.day_key = server_day_key(now_dt)
        self.started_at = now_dt.isoformat(timespec="seconds")
        prefix = "beach" if self.mode in BEACH_MODES else self.mode
        self.session_id = f"{prefix}-{uuid4().hex[:10]}"
        self._start_clock = self._clock()
        self._last_flush_mono = 0.0
        self._flushed_once = False
        self._finished = False

        self.casts = 0
        self.catches = 0
        self.gold_catches = 0
        self.purple_catches = 0
        self.gold_rarity_catches = 0
        self.radiant_catches = 0
        self.new_catches = 0
        self.eats = 0
        self.escaped = 0
        self.timeouts = 0
        self.red_pauses = 0
        self.fish: Counter[str] = Counter()
        self.fish_rarity: dict[str, str] = {}
        self.radiant_fish: Counter[str] = Counter()

    def _elapsed_secs(self) -> int:
        return max(1, int(round(self._clock() - self._start_clock)))

    def note_catch_radiant(self, fish_name: str | None = None) -> None:
        """Record one radiant (`焕彩`) catch, optionally attributed to `fish_name`."""
        self.radiant_catches += 1
        if fish_name:
            self.radiant_fish[fish_name] += 1

    def note_catch_rarity(
        self,
        fish_name: str | None = None,
        observed_rarity: str | None = None,
    ) -> str | None:
        """Record rarity for one caught fish (supports both known species and future unseen species)."""
        resolved = _catch_rarity(self.mode, fish_name, observed_rarity)
        if resolved == "gold":
            self.gold_rarity_catches += 1
            if fish_name:
                self.fish_rarity[fish_name] = "gold"
        elif resolved == "purple":
            self.purple_catches += 1
            if fish_name and self.fish_rarity.get(fish_name) != "gold":
                self.fish_rarity[fish_name] = "purple"
        elif self.mode in BEACH_MODES and fish_name:
            self.fish_rarity.setdefault(fish_name, "normal")
        return resolved

    def sync(
        self,
        *,
        casts: int | None = None,
        catches: int | None = None,
        gold_catches: int | None = None,
        purple_catches: int | None = None,
        gold_rarity_catches: int | None = None,
        radiant_catches: int | None = None,
        new_catches: int | None = None,
        eats: int | None = None,
        escaped: int | None = None,
        timeouts: int | None = None,
        red_pauses: int | None = None,
        fish: Counter[str] | dict[str, int] | None = None,
        fish_rarity: dict[str, str] | None = None,
        radiant_fish: Counter[str] | dict[str, int] | None = None,
        meta: dict | None = None,
    ) -> None:
        if casts is not None:
            self.casts = max(0, int(casts))
        if catches is not None:
            self.catches = max(0, int(catches))
        if gold_catches is not None:
            self.gold_catches = max(0, int(gold_catches))
        if purple_catches is not None:
            self.purple_catches = max(0, int(purple_catches))
        if gold_rarity_catches is not None:
            self.gold_rarity_catches = max(0, int(gold_rarity_catches))
        if radiant_catches is not None:
            self.radiant_catches = max(0, int(radiant_catches))
        if new_catches is not None:
            self.new_catches = max(0, int(new_catches))
        if eats is not None:
            self.eats = max(0, int(eats))
        if escaped is not None:
            self.escaped = max(0, int(escaped))
        if timeouts is not None:
            self.timeouts = max(0, int(timeouts))
        if red_pauses is not None:
            self.red_pauses = max(0, int(red_pauses))
        if fish is not None:
            self.fish = Counter({str(k): int(v) for k, v in fish.items() if int(v) > 0})
        if fish_rarity:
            for k, v in _sanitize_fish_rarity(fish_rarity, self.mode).items():
                if v == "gold" or self.fish_rarity.get(k) in (None, "normal"):
                    self.fish_rarity[k] = v
        if radiant_fish is not None:
            self.radiant_fish = Counter({str(k): int(v) for k, v in radiant_fish.items() if int(v) > 0})
        if meta:
            self.meta.update(meta)

    def record_catch(
        self,
        fish_name: str | None = None,
        *,
        is_gold: bool = False,
        rarity: str | None = None,
        is_radiant: bool = False,
        is_new: bool = False,
        red_pauses: int = 0,
        casts: int | None = None,
        eats: int | None = None,
        escaped: int | None = None,
        timeouts: int | None = None,
        meta: dict | None = None,
    ) -> None:
        self.catches += 1
        if is_gold:
            self.gold_catches += 1
        if is_new:
            self.new_catches += 1
        if is_radiant:
            self.note_catch_radiant(fish_name)
        if red_pauses > 0:
            self.red_pauses += int(red_pauses)
        if fish_name:
            self.fish[fish_name] += 1
        self.note_catch_rarity(fish_name, rarity)
        self.sync(casts=casts, eats=eats, escaped=escaped, timeouts=timeouts, meta=meta)
        self.flush(force=True)

    def flush(self, *, force: bool = False, status: str = "running", stop_reason: str = "", ended_at: str | None = None) -> bool:
        if not self.record_harvest:
            return False
        if (self.casts <= 0 and self.catches <= 0 and not self._flushed_once
                and self.mode not in BEACH_MODES):
            return False
        now_m = time.monotonic()
        if not force and (now_m - self._last_flush_mono) < self.min_flush_interval_s:
            return False
        ok = try_upsert_fishing_session(
            session_id=self.session_id,
            mode=self.mode,
            started_at=self.started_at,
            day_key=self.day_key,
            casts=self.casts,
            catches=self.catches,
            gold_catches=self.gold_catches,
            purple_catches=self.purple_catches,
            gold_rarity_catches=self.gold_rarity_catches,
            radiant_catches=self.radiant_catches,
            new_catches=self.new_catches,
            eats=self.eats,
            escaped=self.escaped,
            timeouts=self.timeouts,
            red_pauses=self.red_pauses,
            duration_secs=self._elapsed_secs(),
            status=status,
            stop_reason=stop_reason,
            record_harvest=self.record_harvest,
            fish=self.fish,
            fish_rarity=self.fish_rarity,
            radiant_fish=self.radiant_fish,
            meta=self.meta,
            ended_at=ended_at,
            root=self.root,
        )
        if ok:
            self._last_flush_mono = now_m
            self._flushed_once = True
        return ok

    def finish(
        self,
        *,
        status: str = "completed",
        stop_reason: str = "",
        casts: int | None = None,
        catches: int | None = None,
        gold_catches: int | None = None,
        purple_catches: int | None = None,
        gold_rarity_catches: int | None = None,
        radiant_catches: int | None = None,
        eats: int | None = None,
        escaped: int | None = None,
        timeouts: int | None = None,
        fish: Counter[str] | dict[str, int] | None = None,
        fish_rarity: dict[str, str] | None = None,
        radiant_fish: Counter[str] | dict[str, int] | None = None,
        meta: dict | None = None,
    ) -> bool:
        if self._finished:
            return False
        self._finished = True
        self.sync(
            casts=casts,
            catches=catches,
            gold_catches=gold_catches,
            purple_catches=purple_catches,
            gold_rarity_catches=gold_rarity_catches,
            radiant_catches=radiant_catches,
            eats=eats,
            escaped=escaped,
            timeouts=timeouts,
            fish=fish,
            fish_rarity=fish_rarity,
            radiant_fish=radiant_fish,
            meta=meta,
        )
        ended_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        return self.flush(force=True, status=status, stop_reason=stop_reason, ended_at=ended_iso)
