import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('guard', Path(__file__).parents[1] / 'scripts/tpu_training_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_missing_handoff_has_three_minute_grace():
    assert guard.release_reason(None, 0, 180) is None
    assert guard.release_reason(None, 0, 181) == 'no_training_handoff'


def test_setup_limit_applies_to_smoke_and_pilot_too():
    for phase in ('setup', 'smoke', 'pilot'):
        marker = dict(phase=phase, setup_started_timestamp=100)
        assert guard.release_reason(marker, 0, 1300) is None
        assert guard.release_reason(marker, 0, 1301) == 'setup_deadline_exceeded'


def test_completed_or_failed_work_releases_host():
    for phase in ('failed', 'done'):
        assert guard.release_reason(dict(phase=phase), 0, 1) == 'training_' + phase


def test_training_requires_verified_process_exit_not_transport_failure():
    marker = dict(phase='training', remote_pid=321)
    assert guard.release_reason(marker, 0, 5000, True) is None
    assert guard.release_reason(marker, 0, 5000, None) is None
    assert guard.release_reason(marker, 0, 5000, False) == 'training_process_ended'


def test_invalid_handoff_does_not_keep_host_idle():
    assert guard.release_reason(dict(phase='training', remote_pid=0), 0, 1) == 'invalid_training_pid'
    assert guard.release_reason(dict(phase='unknown'), 0, 1) == 'invalid_handoff_phase'


def test_reservation_deadline_stops_even_a_live_training_process():
    marker = dict(phase='training', remote_pid=321, stop_by_timestamp=1000)
    assert guard.release_reason(marker, 0, 999, True) is None
    assert guard.release_reason(marker, 0, 1000, True) == 'reservation_time_limit'
