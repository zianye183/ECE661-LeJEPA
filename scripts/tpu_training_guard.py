#!/usr/bin/env python3
"""Release owned TPU hosts after a missing or failed training handoff.

This guard never allocates or renews hosts and never sends credentials remotely.
The active assistant writes atomic training-handoff-SESSION.json files containing
phase, setup_started_timestamp and (once launched) remote_pid. The allocator's
status.json identifies exactly which sessions this guard owns.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

TERMINAL = {'failed', 'ended', 'done', 'stopped', 'expired', 'deleted', 'cancelled', 'canceled'}
FINISHED = {'capacity_found', 'completed_no_capacity', 'error', 'stopped'}


def release_reason(marker, ready_since, now, process_alive=None):
    if marker is None:
        return 'no_training_handoff' if now - ready_since > 180 else None
    if marker.get('stop_by_timestamp') is not None and now >= float(marker['stop_by_timestamp']):
        return 'reservation_time_limit'
    phase = marker.get('phase')
    if phase in {'failed', 'done'}:
        return 'training_' + phase
    if phase in {'setup', 'smoke', 'pilot'}:
        if now - float(marker['setup_started_timestamp']) > 1200:
            return 'setup_deadline_exceeded'
        return None
    if phase == 'training':
        if int(marker['remote_pid']) <= 1:
            return 'invalid_training_pid'
        return 'training_process_ended' if process_alive is False else None
    return 'invalid_handoff_phase'


def main(argv=None):
    import ece661
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monitor-dir', type=Path, required=True)
    out = parser.parse_args(argv).monitor_dir.resolve()
    key = ece661.saved_key(ece661.DEFAULT_BROKER)
    seen, stopping = {}, {}
    started = time.time()

    def event(name, **kw):
        record = {'at': dt.datetime.now(dt.timezone.utc).isoformat(), 'event': name, **kw}
        with (out / 'training-guard-events.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)

    event('guard_started', pid=os.getpid(), ready_handoff_seconds=180, setup_timeout_seconds=1200)
    awake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())])
    try:
        # Covers the five-hour allocation window and a final four-hour reservation.
        while time.time() - started < 10 * 3600:
            try:
                status = json.loads((out / 'status.json').read_text())
                owned = {a['id']: a for a in status['attempts'] if a.get('id') and a.get('ready')}
                if not owned:
                    if status['state'] in FINISHED:
                        event('guard_finished')
                        break
                    time.sleep(20)
                    continue
                code, rows = ece661.call(ece661.DEFAULT_BROKER, key, 'GET', '/v1/sessions', None)
                if code != 200:
                    time.sleep(20)
                    continue
                live = [r for r in rows if r['id'] in owned and r['state'] not in TERMINAL]
                for row in live:
                    sid = row['id']
                    seen.setdefault(sid, time.time())
                    path = out / ('training-handoff-' + sid + '.json')
                    marker = json.loads(path.read_text()) if path.exists() else None
                    alive = None
                    if marker and marker.get('phase') == 'training':
                        pid = int(marker['remote_pid'])
                        alias = owned[sid].get('ssh_alias')
                        if alias and pid > 1:
                            try:
                                result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                                    alias, f'kill -0 {pid}'], capture_output=True, timeout=15)
                                # 255 is a transport failure, not evidence that training ended.
                                if result.returncode in (0, 1):
                                    alive = result.returncode == 0
                            except subprocess.TimeoutExpired:
                                pass
                    reason = release_reason(marker, seen[sid], time.time(), alive)
                    if reason and time.time() - stopping.get(sid, 0) > 60:
                        stopping[sid] = time.time()
                        event('release_requested', session=sid, reason=reason)
                        code, _ = ece661.call(ece661.DEFAULT_BROKER, key, 'POST', f'/v1/sessions/{sid}/stop', None)
                        event('release_response', session=sid, status=code)
                if status['state'] in FINISHED and not live:
                    event('guard_finished')
                    break
            except (OSError, ValueError, KeyError) as exc:
                event('guard_read_error', type=type(exc).__name__)
            time.sleep(20)
    finally:
        awake.terminate()


if __name__ == '__main__':
    main()
