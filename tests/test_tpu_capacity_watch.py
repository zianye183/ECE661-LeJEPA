"""No-network tests for reservation bounds and the all-zone monitor."""
import concurrent.futures as cf
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("capacity_watch", Path(__file__).parents[1] / "scripts/tpu_capacity_watch.py")
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


def quote(**kw):
    return dict(ok=True, provisioning="FLEX_START", shape="v6e-1", hours=4, reserved_usd=5.4, **kw)


class Clock:
    now = 1000
    def time(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


class Pool:
    def submit(self, fn, *args):
        f = cf.Future()
        f.set_result(fn(*args))
        return f


class FakeBroker:
    def __init__(self, clock, ready=False, shape="v6e-1", hours=4):
        self.clock, self.ready = clock, ready
        self.shape, self.hours = shape, hours
        self.records, self.start_times, self.stop_times = [], {}, {}
        self.max_open = 0
    def rows(self):
        return [dict(r) for r in self.records]
    def quote(self, zone):
        q = quote()
        q.update(shape=self.shape, hours=self.hours, reserved_usd=(5.4 if self.shape == 'v6e-4' else 1.35) * self.hours)
        return q
    def start(self, zone):
        sid = str(len(self.records))
        r = dict(id=sid, zone=zone, state="running" if self.ready else "pending", shape="ct6e-standard-4t" if self.shape == 'v6e-4' else "ct6e-standard-1t",
                 provisioning="FLEX_START", est_cost_usd=0, ssh="host" if self.ready else None)
        self.records.append(r)
        self.start_times[sid] = self.clock.time()
        self.max_open = max(self.max_open, sum(r['state'] not in watch.TERMINAL for r in self.records))
        return 200, dict(r)
    def stop(self, sid):
        self.stop_times[sid] = self.clock.time()
        self.records[int(sid)]["state"] = "ended"
        return 200, {}
    def verify_ssh(self, row):
        return True, "fake-host"


class CapacityTests(unittest.TestCase):
    def test_schedule_is_now_plus_five_hourly_retries(self):
        self.assertEqual(watch.schedule(10, 5), [10, 3610, 7210, 10810, 14410, 18010])

    def test_open_external_sessions_and_unresolved_posts_count(self):
        row = dict(id="external", state="pending")
        a = dict(reserved_usd=5.4)
        self.assertEqual(watch.admission([row], [a], [], quote()), (False, "two_open_requests"))

    def test_cumulative_cost_plus_active_liability_enforces_cap(self):
        rows = [dict(id="prior", state="ended", est_cost_usd=11), dict(id="current", state="running")]
        a = dict(id="current", reserved_usd=5.4)
        self.assertEqual(watch.admission(rows, [a], ["prior"], quote()), (False, "budget_limit"))

    def test_on_demand_quote_cannot_be_admitted(self):
        q = quote()
        q["provisioning"] = "ON_DEMAND"
        self.assertEqual(watch.admission([], [], [], q), (False, "unexpected_quote"))

    def test_cutoff_only_cancels_unready_live_requests(self):
        a = dict(requested_timestamp=0)
        self.assertFalse(watch.needs_cancel(a, dict(state="pending"), 299))
        self.assertTrue(watch.needs_cancel(a, dict(state="running"), 300))
        self.assertFalse(watch.needs_cancel(dict(a, ready=True), dict(state="running"), 400))
        self.assertFalse(watch.needs_cancel(a, dict(state="ended"), 400))

    def round(self, ready=False, action="keep", shape="v6e-1", hours=4, max_open=2):
        clock = Clock()
        broker = FakeBroker(clock, ready, shape, hours)
        obj = watch.Watch.__new__(watch.Watch)
        obj.shape, obj.hours, obj.max_open = shape, hours, max_open
        with tempfile.TemporaryDirectory() as folder:
            obj.out = Path(folder)
            obj.broker, obj.initial_ids, obj.prior_ids = broker, set(), set()
            obj.attempts, obj.jobs, obj.rows = [], {}, []
            obj.stop_requested, obj.failure = False, None
            obj.pool = Pool()
            obj.state = dict(ready_action=action, rounds_completed=0)
            obj.emit = lambda *a, **kw: None
            obj.notify = lambda *a: None
            with patch.object(watch.time, "time", clock.time), patch.object(watch.time, "sleep", clock.sleep):
                obj.run_round(0)
        return obj, broker

    def test_exhausted_round_checks_all_five_and_closes_them(self):
        obj, broker = self.round()
        self.assertEqual([a['zone'] for a in obj.attempts], watch.ZONES)
        self.assertEqual(broker.max_open, 2)
        self.assertTrue(all(r['state'] == 'ended' for r in broker.records))
        self.assertTrue(all(300 <= broker.stop_times[i] - t <= 305 for i, t in broker.start_times.items()))

    def test_two_ssh_verified_hosts_stop_extra_allocations(self):
        obj, broker = self.round(ready=True)
        self.assertEqual(len(obj.attempts), 2)
        self.assertTrue(all(a.get('ready') for a in obj.attempts))
        self.assertEqual(broker.stop_times, {})

    def test_release_mode_closes_verified_hosts(self):
        obj, broker = self.round(ready=True, action='release')
        self.assertEqual(broker.max_open, 2)
        self.assertTrue(all(r['state'] == 'ended' for r in broker.records))

    def test_four_chip_duration_accounts_for_prior_spending(self):
        rows = [dict(id='prior', state='ended', est_cost_usd=1.4346)]
        q = quote()
        q.update(shape='v6e-4', hours=3.7, reserved_usd=19.98)
        self.assertEqual(watch.admission(rows, [], ['prior'], q, 'v6e-4', 3.7, 1), (True, 'ok'))
        q.update(hours=4, reserved_usd=21.6)
        self.assertEqual(watch.admission(rows, [], ['prior'], q, 'v6e-4', 4, 1), (False, 'budget_limit'))

    def test_four_chip_search_is_sequential_and_reconciles_all_five(self):
        obj, broker = self.round(shape='v6e-4', hours=3.7, max_open=1)
        self.assertEqual([a['zone'] for a in obj.attempts], watch.ZONES)
        self.assertEqual(broker.max_open, 1)
        self.assertTrue(all(r['state'] == 'ended' for r in broker.records))

    def test_first_ready_four_chip_host_stops_search(self):
        obj, broker = self.round(ready=True, shape='v6e-4', hours=3.7, max_open=1)
        self.assertEqual(len(obj.attempts), 1)
        self.assertTrue(obj.attempts[0]['ready'])
        self.assertEqual(broker.stop_times, {})


if __name__ == '__main__':
    unittest.main()
