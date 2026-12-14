"""Teacher cost estimates using the locally configured peak token rates."""

import json
import sqlite3
import time
from decimal import Decimal, ROUND_CEILING

from common import ROOT, configuration


class BudgetExhausted(RuntimeError):
    pass


def connection():
    result = sqlite3.connect(ROOT / "data/official_budget.sqlite", timeout=30, isolation_level=None)
    result.execute("""CREATE TABLE IF NOT EXISTS reservations (
        request_id TEXT PRIMARY KEY, request_hash TEXT, reserved_microunits INTEGER,
        settled_microunits INTEGER, status TEXT, created_unix REAL, usage TEXT)""")
    return result


def reserve(request_id, request_hash, messages, maximum_output):
    settings = configuration()["teacher"]
    input_upper_bound = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 1024
    amount = input_upper_bound * settings["official_input_peak_microunits_per_token"] + maximum_output * settings["official_output_peak_microunits_per_token"]
    limit = settings["official_budget_cny"]
    budget = None if limit is None else round(limit * 1000000)
    database = connection()
    try:
        database.execute("BEGIN IMMEDIATE")
        used = database.execute("SELECT coalesce(sum(CASE WHEN status='settled' THEN settled_microunits ELSE reserved_microunits END),0) FROM reservations").fetchone()[0]
        if budget is not None and used + amount > budget:
            database.rollback()
            raise BudgetExhausted("Cumulative official API reservation would exceed the configured authorization")
        database.execute("INSERT INTO reservations VALUES (?,?,?,NULL,'pending',?,NULL)", (request_id, request_hash, amount, time.time()))
        database.commit()
    finally:
        database.close()
    return amount


def rate_multiplier(started, finished):
    # Do not assume a provider-specific discount for quiet hours or holidays.
    return Decimal("1")


def settle(request_id, usage, finished_unix=None):
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return
    settings = configuration()["teacher"]
    database = connection()
    try:
        database.execute("BEGIN IMMEDIATE")
        reserved, started = database.execute("SELECT reserved_microunits,created_unix FROM reservations WHERE request_id=?", (request_id,)).fetchone()
        finished = time.time() if finished_unix is None else finished_unix
        multiplier = rate_multiplier(started, finished)
        prompt_tokens = int(usage["prompt_tokens"])
        cache_hit = int(usage.get("prompt_cache_hit_tokens", 0))
        cache_miss = int(usage.get("prompt_cache_miss_tokens", prompt_tokens))
        if cache_hit < 0 or cache_miss < 0 or cache_hit + cache_miss != prompt_tokens:
            cache_hit, cache_miss = 0, prompt_tokens
        peak_input = cache_miss * settings["official_input_peak_microunits_per_token"] + settings["official_input_peak_microunits_per_token"] * cache_hit
        peak_output = int(usage["completion_tokens"]) * settings["official_output_peak_microunits_per_token"]
        amount = int(((peak_input + peak_output) * multiplier).to_integral_value(rounding=ROUND_CEILING))
        usage = {**usage, "_budget_accounting": {"finished_unix": finished, "rate_multiplier": str(multiplier), "cache_hit_tokens_billed": cache_hit, "cache_miss_tokens_billed": cache_miss, "weekday_holidays_conservatively_treated_as_peak": True}}
        if amount > reserved:
            database.execute("UPDATE reservations SET settled_microunits=?,status='settled',usage=? WHERE request_id=?", (amount, json.dumps(usage), request_id))
            database.commit()
            raise RuntimeError("Observed official usage exceeded its conservative request reservation")
        database.execute("UPDATE reservations SET settled_microunits=?,status='settled',usage=? WHERE request_id=?", (amount, json.dumps(usage), request_id))
        database.commit()
    finally:
        database.close()


def reconcile_known_usage():
    database = connection()
    try:
        prior = database.execute("SELECT request_id,usage FROM reservations WHERE status='settled'").fetchall()
    finally:
        database.close()
    events = sqlite3.connect(ROOT / "data/audits.sqlite")
    try:
        for request_id, serialized in prior:
            usage = json.loads(serialized)
            if "_budget_accounting" in usage:
                continue
            row = events.execute("SELECT event FROM requests WHERE request_id=?", (request_id,)).fetchone()
            event = json.loads(row[0]) if row else {}
            finished = event.get("started_unix", time.time()) + event.get("elapsed_seconds", 0)
            settle(request_id, usage, finished_unix=finished)
    finally:
        events.close()


def summary():
    database = connection()
    try:
        used, settled, pending, count = database.execute("""SELECT
            coalesce(sum(CASE WHEN status='settled' THEN settled_microunits ELSE reserved_microunits END),0),
            coalesce(sum(CASE WHEN status='settled' THEN settled_microunits ELSE 0 END),0),
            coalesce(sum(CASE WHEN status!='settled' THEN reserved_microunits ELSE 0 END),0),count(*)
            FROM reservations""").fetchone()
    finally:
        database.close()
    return {"budget_cny": configuration()["teacher"]["official_budget_cny"], "accounted_ceiling_cny": used / 1000000, "settled_usage_cost_ceiling_cny": settled / 1000000, "unresolved_reservations_cny": pending / 1000000, "reserved_requests": count, "reservations_assume_cache_miss_and_peak": True, "settlement_uses_observed_usage_cache_counts_and_request_interval": True}
