from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNPOD_SCRIPTS_DIR = ROOT / "docs" / "superpowers" / "scripts" / "runpod"
if str(RUNPOD_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNPOD_SCRIPTS_DIR))


class FakePodClient:
    def __init__(self, initial_pod: dict | None, post_stop_status: str = "EXITED") -> None:
        self.pod = dict(initial_pod) if initial_pod is not None else None
        self.post_stop_status = post_stop_status
        self.stop_calls: list[str] = []
        self.get_calls: list[str] = []

    def get_pod(self, pod_id: str) -> dict | None:
        self.get_calls.append(pod_id)
        return dict(self.pod) if self.pod is not None else None

    def stop_pod(self, pod_id: str) -> dict | None:
        self.stop_calls.append(pod_id)
        if self.pod is not None:
            self.pod["desiredStatus"] = self.post_stop_status
            self.pod["status"] = self.post_stop_status
            self.pod["cost"] = 0
        return dict(self.pod) if self.pod is not None else None


def test_watchdog_continues_when_heartbeat_fresh(tmp_path: Path) -> None:
    import pod_watchdog

    now = 1_700_000_600.0
    started = now - 600.0  # 10 min elapsed
    pod_watchdog.touch_heartbeat(
        "pod-abc",
        source="pod_runner:status",
        step="p2-bench",
        live_dir=tmp_path,
        now_epoch=now - 30.0,
    )
    client = FakePodClient({"id": "pod-abc", "desiredStatus": "RUNNING", "cost": 4.39})

    res = pod_watchdog.evaluate_once(
        "pod-abc",
        client=client,
        started_epoch=started,
        now_epoch=now,
        idle_minutes=20.0,
        max_hours=3.0,
        max_usd=15.0,
        hourly_rate=0.0,
        live_dir=tmp_path,
    )

    assert res["action"] == "CONTINUE"
    assert client.stop_calls == []
    assert res["idle_seconds"] == 30.0
    assert res["hourly_rate_usd"] == 4.39


def test_watchdog_stops_on_idle_timeout(tmp_path: Path) -> None:
    import pod_watchdog

    now = 1_700_002_000.0
    started = now - 3_600.0
    pod_watchdog.touch_heartbeat(
        "pod-abc",
        source="pod_runner:status",
        step="p6",
        live_dir=tmp_path,
        now_epoch=now - 1_260.0,  # 21 min idle
    )
    client = FakePodClient({"id": "pod-abc", "desiredStatus": "RUNNING", "cost": 4.39})

    res = pod_watchdog.evaluate_once(
        "pod-abc",
        client=client,
        started_epoch=started,
        now_epoch=now,
        idle_minutes=20.0,
        max_hours=5.0,
        max_usd=30.0,
        hourly_rate=0.0,
        live_dir=tmp_path,
    )

    assert res["action"] == "STOPPED:idle_timeout"
    assert client.stop_calls == ["pod-abc"]
    assert len(client.get_calls) == 2
    assert res["post_stop_status"] == "EXITED"


def test_watchdog_stops_on_hard_ttl(tmp_path: Path) -> None:
    import pod_watchdog

    now = 1_700_020_000.0
    started = now - 3.1 * 3600.0
    pod_watchdog.touch_heartbeat(
        "pod-ttl",
        source="pod_runner:status",
        live_dir=tmp_path,
        now_epoch=now - 5.0,
    )
    client = FakePodClient({"id": "pod-ttl", "desiredStatus": "RUNNING", "cost": 4.39})

    res = pod_watchdog.evaluate_once(
        "pod-ttl",
        client=client,
        started_epoch=started,
        now_epoch=now,
        idle_minutes=20.0,
        max_hours=3.0,
        max_usd=50.0,
        hourly_rate=0.0,
        live_dir=tmp_path,
    )

    assert res["action"] == "STOPPED:hard_ttl"
    assert client.stop_calls == ["pod-ttl"]


def test_watchdog_stops_on_budget_cap(tmp_path: Path) -> None:
    import pod_watchdog

    now = 1_700_030_000.0
    started = now - 3.5 * 3600.0  # 3.5 * 4.39 = 15.365 >= 15.0
    pod_watchdog.touch_heartbeat(
        "pod-usd",
        source="pod_runner:status",
        live_dir=tmp_path,
        now_epoch=now - 5.0,
    )
    client = FakePodClient({"id": "pod-usd", "desiredStatus": "RUNNING", "cost": 4.39})

    res = pod_watchdog.evaluate_once(
        "pod-usd",
        client=client,
        started_epoch=started,
        now_epoch=now,
        idle_minutes=20.0,
        max_hours=10.0,
        max_usd=15.0,
        hourly_rate=0.0,
        live_dir=tmp_path,
    )

    assert res["action"] == "STOPPED:budget_cap"
    assert client.stop_calls == ["pod-usd"]
    assert res["estimated_usd"] >= 15.0


def test_watchdog_exits_cleanly_when_already_stopped_or_404(tmp_path: Path) -> None:
    import pod_watchdog

    now = 1_700_040_000.0
    for initial in ({"id": "pod-done", "desiredStatus": "EXITED", "cost": 0}, None):
        client = FakePodClient(initial)
        res = pod_watchdog.evaluate_once(
            "pod-done",
            client=client,
            started_epoch=now - 100.0,
            now_epoch=now,
            idle_minutes=20.0,
            max_hours=3.0,
            max_usd=15.0,
            hourly_rate=4.39,
            live_dir=tmp_path,
        )
        assert res["action"] == "ALREADY_STOPPED"
        assert client.stop_calls == []


def test_watchdog_ignores_other_pod_heartbeat_and_status(tmp_path: Path) -> None:
    import pod_watchdog

    now = 1_700_050_000.0
    started = now - 1_500.0  # 25 min ago
    pod_watchdog.touch_heartbeat(
        "other-pod",
        source="pod_runner:status",
        live_dir=tmp_path,
        now_epoch=now - 5.0,
    )
    (tmp_path / "status.json").write_text(
        json.dumps(
            {
                "pod_id": "other-pod",
                "updated_at": datetime.fromtimestamp(now - 5.0, tz=timezone.utc).isoformat(),
            }
        ),
        encoding="utf-8",
    )

    last_hb, src = pod_watchdog.read_last_heartbeat_epoch("watched-pod", started, live_dir=tmp_path)
    assert last_hb == started
    assert src == "started_epoch"


def test_pod_runner_write_status_updates_heartbeat(tmp_path: Path, monkeypatch) -> None:
    import pod_runner

    monkeypatch.setattr(pod_runner, "LIVE_LOG_DIR", tmp_path)
    pod_runner.write_status(
        pod_id="pod-sync",
        step="phase-1",
        state="RUNNING",
        step_elapsed=12.3,
        total_elapsed=45.6,
        hourly_rate=4.39,
        log_file=tmp_path / "phase-1.log",
        exit_code=None,
    )

    hb = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))
    assert "pods" in hb and "pod-sync" in hb["pods"]
    entry = hb["pods"]["pod-sync"]
    assert entry["step"] == "phase-1"
    assert entry["source"] == "pod_runner:status"
    assert isinstance(entry["epoch"], float)


def test_watchdog_never_leaks_api_key(tmp_path: Path) -> None:
    import pod_watchdog

    secret = "rpa_SUPER_SECRET_TEST_TOKEN_12345"
    now = 1_700_060_000.0
    client = FakePodClient({"id": "pod-sec", "desiredStatus": "RUNNING", "cost": 4.39})
    res = pod_watchdog.evaluate_once(
        "pod-sec",
        client=client,
        started_epoch=now - 1_500.0,
        now_epoch=now,
        idle_minutes=20.0,
        max_hours=3.0,
        max_usd=15.0,
        hourly_rate=0.0,
        live_dir=tmp_path,
    )
    status_path = pod_watchdog.write_watchdog_status("pod-sec", res, live_dir=tmp_path)
    cmds = pod_watchdog.format_emergency_stop_commands("pod-sec")

    assert secret not in status_path.read_text(encoding="utf-8")
    assert secret not in "\n".join(cmds)
    assert "$RUNPOD_API_KEY" in "\n".join(cmds)


def test_watchdog_cli_defaults() -> None:
    import pod_watchdog

    args = pod_watchdog.build_parser().parse_args(["start", "--pod-id", "p1"])
    assert args.idle_minutes == 20.0
    assert args.max_hours == 30.0
    assert args.max_usd == 150.0
