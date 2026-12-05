#!/usr/bin/env python3
"""Bounded course-TPU capacity checks. Requires the authenticated ece661 CLI env.

This monitor allocates capacity, never trains or renews a reservation. Its local
state contains session IDs but never credentials. STOP cancels its own hosts.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.error
import urllib.request

ZONES = ["us-east5-a", "us-east5-b", "us-central1-b", "europe-west4-a", "southamerica-west1-a"]
TERMINAL = {"failed", "ended", "done", "stopped", "expired", "deleted", "cancelled", "canceled"}
CAP_USD = 21.60
HOURS = 4
CUTOFF = 300


def utc(timestamp=None):
    return dt.datetime.fromtimestamp(time.time() if timestamp is None else timestamp, dt.timezone.utc).isoformat()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def schedule(start, retry_hours):
    return [start + 3600 * i for i in range(retry_hours + 1)]


def admission(rows, attempts, prior_ids, quote, shape="v6e-1", hours=HOURS, max_open=2):
    """Count unknown in-flight requests, external hosts, and full liabilities."""
    by_id = {r["id"]: r for r in rows}
    open_ids = {r["id"] for r in rows if r["state"] not in TERMINAL}
    unknown = sum(1 for a in attempts if a.get("id") not in by_id and not a.get("rejected"))
    if len(open_ids) + unknown >= max_open:
        return False, "two_open_requests"
    if not quote.get("ok"):
        return False, "quote_rejected"
    if quote.get("provisioning") != "FLEX_START" or quote.get("shape") != shape:
        return False, "unexpected_quote"
    if float(quote.get("hours", 0)) != hours:
        return False, "unexpected_duration"
    ids = set(prior_ids) | {a["id"] for a in attempts if a.get("id")}
    spent = sum(float(by_id[i].get("est_cost_usd") or 0) for i in ids if i in by_id and by_id[i]["state"] in TERMINAL)
    liability = sum(a["reserved_usd"] for a in attempts if not a.get("rejected") and
                    (not a.get("id") or a["id"] not in by_id or by_id[a["id"]]["state"] not in TERMINAL))
    reservation = float(quote.get("reserved_usd", float("inf")))
    if reservation <= 0 or spent + liability + reservation > CAP_USD + 1e-8:
        return False, "budget_limit"
    return True, "ok"


def needs_cancel(attempt, row, now):
    return (row["state"] not in TERMINAL and not attempt.get("ready") and
            now - attempt["requested_timestamp"] >= CUTOFF)


class Broker:
    def __init__(self, shape="v6e-1", hours=HOURS):
        import ece661
        self.cli = ece661
        self.base = ece661.DEFAULT_BROKER
        self.key = ece661.saved_key(self.base)
        self.shape, self.hours = shape, hours
        if not self.key:
            raise RuntimeError("Course CLI is not logged in")

    def call(self, method, path, body=None):
        req = urllib.request.Request(self.base.rstrip("/") + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20 if method == "GET" else 90) as resp:
                return resp.status, json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as exc:
            return exc.code, {}  # Do not echo authentication or provider response details.
        except (urllib.error.URLError, TimeoutError, OSError):
            return 503, {}

    def rows(self):
        code, rows = self.call("GET", "/v1/sessions")
        if code != 200 or not isinstance(rows, list):
            raise RuntimeError("Session read failed; no new allocations will be made")
        return rows

    def quote(self, zone):
        args = self.cli.build_parser().parse_args(["compute", "start", "--shape", self.shape, "--hours", str(self.hours),
                                                  "--purpose", "project", "--zone", zone, "--yes"])
        code, quote = self.call("GET", self.cli.quote_path(args))
        if code != 200:
            raise RuntimeError("Quote read failed; no allocation submitted")
        return quote

    def start(self, zone):
        return self.call("POST", "/v1/sessions", {"shape": self.shape, "hours": self.hours,
            "purpose": "project", "on_demand": False, "zone": zone, "workspace_run": "default"})

    def stop(self, sid):
        return self.call("POST", f"/v1/sessions/{sid}/stop")

    def verify_ssh(self, row):
        alias = self.cli.remember(row)
        if not alias:
            return False, None
        try:
            check = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", alias,
                                    "printf 'ece661-capacity-ok\\n'"], capture_output=True, text=True, timeout=20)
            return check.returncode == 0 and "ece661-capacity-ok" in check.stdout, alias
        except (OSError, subprocess.TimeoutExpired):
            return False, alias


class Watch:
    def __init__(self, args):
        self.out = args.output.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = (self.out.parent / "tpu-capacity-watch.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (self.out / "status.json").exists():
            raise RuntimeError("Existing monitor state: inspect it; do not restart blindly")
        self.shape = getattr(args, "shape", "v6e-1")
        self.hours = getattr(args, "hours", HOURS)
        self.max_open = getattr(args, "max_concurrent", 2)
        self.zones = getattr(args, "zones", ZONES)
        if self.hours <= 0 or len(set(self.zones)) != len(self.zones):
            raise ValueError("Hours must be positive and zones must not repeat")
        self.broker = Broker(self.shape, self.hours)
        rows = self.broker.rows()
        self.initial_ids = {r["id"] for r in rows}
        self.prior_ids = {r["id"] for r in json.loads(args.prior_attempts.read_text())}
        if not self.prior_ids <= self.initial_ids:
            raise RuntimeError("Prior cost records missing from broker; accounting needs review")
        self.attempts = []
        self.pool = cf.ThreadPoolExecutor(max_workers=6)
        self.jobs = {}
        self.stop_requested = False
        self.failure = None
        self.rows = rows
        self.state = {"pid": os.getpid(), "started_at_utc": utc(), "state": "starting", "ready_action": args.ready_action,
            "scheduled_rounds_utc": [utc(t) for t in schedule(time.time(), args.retry_hours)],
            "zones": self.zones, "maximum_concurrency": self.max_open, "pending_cutoff_seconds": CUTOFF,
            "shape": self.shape, "provisioning": "FLEX_START", "hours_per_host": self.hours,
            "total_task_cap_usd": CAP_USD, "training_started": False, "rounds_completed": 0}
        self.times = [dt.datetime.fromisoformat(x).timestamp() for x in self.state["scheduled_rounds_utc"]]
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: setattr(self, "stop_requested", True))

    def emit(self, event, **fields):
        rec = {"at": utc(), "event": event, **fields}
        with (self.out / "events.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    def save(self):
        ids = self.prior_ids | {a["id"] for a in self.attempts if a.get("id")}
        self.state.update(updated_at_utc=utc(), attempts=self.attempts,
            reported_total_cost_usd=round(sum(float(r.get("est_cost_usd") or 0) for r in self.rows if r["id"] in ids), 4),
            active_session_ids=[r["id"] for r in self.rows if r["id"] in ids and r["state"] not in TERMINAL])
        atomic_json(self.out / "status.json", self.state)

    def notify(self, message):
        # A local desktop notification, not a message to anyone else.
        try:
            subprocess.run(["osascript", "-e", 'on run argv\ndisplay notification (item 1 of argv) with title "ECE 661 TPU monitor"\nend run', message],
                           capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def refresh(self):
        self.rows = self.broker.rows()
        if any(a.get("id") and not any(r["id"] == a["id"] for r in self.rows) for a in self.attempts):
            raise RuntimeError("Known session missing from broker; stopping new allocations")
        claimed = self.initial_ids | {a["id"] for a in self.attempts if a.get("id")}
        for a in self.attempts:
            if not a.get("id") and not a.get("rejected"):
                matches = [r for r in self.rows if r["id"] not in claimed and r["zone"] == a["zone"]
                           and r["shape"] == {"v6e-1": "ct6e-standard-1t", "v6e-4": "ct6e-standard-4t"}[getattr(self, "shape", "v6e-1")]
                           and r.get("provisioning") == "FLEX_START"]
                if len(matches) > 1:
                    raise RuntimeError("Ambiguous new allocation; stopping new requests")
                if matches:
                    a["id"] = matches[0]["id"]
                    claimed.add(a["id"])
            row = next((r for r in self.rows if r["id"] == a.get("id")), None)
            if row:
                a.update(state=row["state"], reported_cost_usd=row.get("est_cost_usd", 0), ended_at=row.get("ended_at"))
            jobs = self.jobs[id(a)]
            for kind, future in list(jobs.items()):
                if not future.done():
                    continue
                result = future.result()
                del jobs[kind]
                if kind == "start":
                    code, payload = result
                    if isinstance(payload, dict) and payload.get("id"):
                        if a.get("id") and a["id"] != payload["id"]:
                            raise RuntimeError("Start response conflicts with session lookup")
                        a["id"] = payload["id"]
                    self.emit("start_response", zone=a["zone"], http_status=code, session=a.get("id"))
                    if code >= 500 and not a.get("id"):
                        raise RuntimeError("Allocation response uncertain; refusing automatic resubmission")
                    if code >= 400 and not a.get("id"):
                        a.update(rejected=True, state="rejected")
                    if code < 400 and not a.get("id"):
                        raise RuntimeError("Successful start without session ID; needs reconciliation")
                elif kind == "ssh":
                    ok, alias = result
                    a["ssh_alias"] = alias
                    if ok and row and row["state"] not in TERMINAL and not a.get("cancel_requested_at"):
                        a["ready"] = True
                        self.emit("ssh_verified", session=a["id"], zone=a["zone"], alias=alias)
                        self.notify(f"Flex TPU available in {a['zone']}. See the local TPU monitor status.")
                elif kind == "stop":
                    self.emit("stop_response", session=a["id"], http_status=result[0])
                    if result[0] >= 400:
                        a["last_stop_failure"] = time.time()
            if not row or row["state"] in TERMINAL:
                continue
            cancel = self.stop_requested or self.failure or needs_cancel(a, row, time.time())
            cancel = cancel or (a.get("ready") and self.state["ready_action"] == "release")
            if cancel and "stop" not in jobs and time.time() - a.get("last_stop_attempt", 0) >= 60:
                a.setdefault("cancel_requested_at", utc())
                a["last_stop_attempt"] = time.time()
                jobs["stop"] = self.pool.submit(self.broker.stop, a["id"])
                self.emit("cancel_requested", zone=a["zone"], session=a["id"])
            elif not cancel and row.get("ssh") and not a.get("ready") and "ssh" not in jobs and time.time() - a.get("last_ssh_attempt", 0) >= 30:
                a["last_ssh_attempt"] = time.time()
                jobs["ssh"] = self.pool.submit(self.broker.verify_ssh, row)
        self.save()

    def finished(self, a):
        return a.get("rejected") or a.get("state") in TERMINAL or (a.get("ready") and self.state["ready_action"] == "keep" and not self.stop_requested and not self.failure)

    def run_round(self, index):
        self.state.update(state="checking", current_round=index + 1)
        self.emit("round_started", round=index + 1)
        todo = list(getattr(self, "zones", ZONES))
        max_open = getattr(self, "max_open", 2)
        current = []
        round_limit = max(25 * 60, math.ceil(len(todo) / max_open) * (CUTOFF + 90) + 60)
        round_deadline = time.time() + round_limit
        heartbeat = 0
        cleanup_started = None
        while True:
            self.stop_requested |= (self.out / "STOP").exists()
            try:
                self.refresh()
            except RuntimeError as exc:
                self.failure = str(exc)
                self.emit("monitor_error", reason=self.failure)
            if time.time() > round_deadline and not self.failure:
                self.failure = "Round exceeded its bounded allocation window; cancelling unresolved requests"
            if self.stop_requested or self.failure:
                todo.clear()
                cleanup_started = cleanup_started or time.time()
                if time.time() - cleanup_started > 600:
                    self.failure = "Cleanup unconfirmed after ten minutes; inspect broker before any restart"
                    self.save()
                    break
            if sum(bool(a.get("ready")) and a.get("state") not in TERMINAL for a in current) >= max_open:
                todo.clear()
            if not todo and all(self.finished(a) for a in current) and all(not j for j in self.jobs.values()):
                break
            if self.failure or self.stop_requested:
                # Keep reconciling/cancelling known requests; never allocate on an uncertain read.
                self.save()
                time.sleep(5)
                continue
            occupied = sum(r["state"] not in TERMINAL for r in self.rows)
            occupied += sum(not a.get("id") and not a.get("rejected") for a in self.attempts)
            if todo and occupied < max_open:
                zone = todo[0]
                try:
                    quote = self.broker.quote(zone)
                except RuntimeError as exc:
                    self.failure = str(exc)
                    continue
                allowed, why = admission(self.rows, self.attempts, self.prior_ids, quote,
                                         getattr(self, "shape", "v6e-1"), getattr(self, "hours", HOURS), max_open)
                if allowed:
                    todo.pop(0)
                    a = {"round": index + 1, "zone": zone, "requested_timestamp": time.time(),
                         "requested_at_utc": utc(), "reserved_usd": float(quote["reserved_usd"]), "state": "submitting"}
                    self.attempts.append(a)
                    current.append(a)
                    self.save()  # Record intent before the potentially uncertain POST.
                    self.jobs[id(a)] = {"start": self.pool.submit(self.broker.start, zone)}
                    self.emit("requesting", round=index + 1, zone=zone, reserved_usd=a["reserved_usd"])
                elif why not in {"two_open_requests", "quote_rejected"}:
                    self.failure = "Admission stopped: " + why
                elif why == "quote_rejected" and not any("open sessions" in x for x in quote.get("reasons", [])):
                    self.failure = "Broker denied quote; needs review"
            if time.time() - heartbeat >= 60:
                self.emit("round_status", round=index + 1,
                          requests=[{k: a.get(k) for k in ("zone", "state", "ready")} for a in current])
                heartbeat = time.time()
            time.sleep(5)
        self.state["rounds_completed"] += 1
        self.emit("round_finished", round=index + 1, usable_hosts=sum(bool(a.get("ready")) for a in current))

    def run(self):
        self.emit("schedule_started", rounds=self.state["scheduled_rounds_utc"], ready_action=self.state["ready_action"])
        self.save()
        try:
            for index, due in enumerate(self.times):
                self.state.update(state="waiting", next_round_at_utc=utc(due))
                self.save()
                while time.time() < due and not self.stop_requested:
                    self.stop_requested |= (self.out / "STOP").exists()
                    time.sleep(min(30, max(0, due - time.time())))
                if self.stop_requested:
                    break
                if time.time() - due > 300:
                    self.emit("round_missed", round=index + 1, reason="host resumed more than five minutes late")
                    continue
                self.run_round(index)
                if self.failure or self.stop_requested or any(a.get("ready") for a in self.attempts):
                    break
            self.state["state"] = ("error" if self.failure else "stopped" if self.stop_requested else
                                   "capacity_found" if any(a.get("ready") for a in self.attempts) else "completed_no_capacity")
            self.state["error"] = self.failure
            self.state["next_round_at_utc"] = None
            try:
                self.refresh()
            except RuntimeError as exc:
                self.state.update(state="error", error=str(exc))
                self.save()
            self.emit("schedule_finished", state=self.state["state"], active_sessions=self.state["active_session_ids"])
            self.notify("Capacity checks finished: " + self.state["state"].replace("_", " "))
        finally:
            self.pool.shutdown(wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-attempts", type=Path, required=True)
    parser.add_argument("--retry-hours", type=int, choices=range(0, 6), default=5)
    parser.add_argument("--ready-action", choices=["keep", "release"], default="keep")
    parser.add_argument("--shape", choices=["v6e-1", "v6e-4"], default="v6e-1")
    parser.add_argument("--hours", type=float, default=HOURS)
    parser.add_argument("--max-concurrent", type=int, choices=[1, 2], default=2)
    parser.add_argument("--zones", nargs="+", choices=ZONES, default=ZONES)
    Watch(parser.parse_args()).run()


if __name__ == "__main__":
    main()
