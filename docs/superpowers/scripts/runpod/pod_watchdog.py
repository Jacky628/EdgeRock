#!/usr/bin/env python3
"""Host-side Runpod Pod watchdog independent of any AI conversation.

Monitors a Runpod Pod via REST v2 (`RUNPOD_API_KEY` from environment) and local
heartbeats written by `pod_runner.py` (`outputs/runpod-live-logs/heartbeat.json`
and `status.json`). Automatically triggers `POST /v2/pods/{id}/action`
`{"action": "stop"}` when idle timeout, hard TTL, or budget cap is reached.

All state stays local on the host; `RUNPOD_API_KEY` is never logged, written to
disk, or printed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[4]
LIVE_LOG_DIR = ROOT / "outputs" / "runpod-live-logs"
RUNPOD_API_V2 = "https://api.runpod.io/v2"
STOPPED_STATUSES = frozenset({"EXITED", "TERMINATED", "DEAD"})


class RunpodRestV2Client:
    """Minimal stdlib Runpod REST v2 client for Pod status and stop actions."""

    def __init__(self, api_key: str, base_url: str = RUNPOD_API_V2, timeout: float = 20.0) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("RUNPOD_API_KEY is required and must be non-empty.")
        self._api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any] | None:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "edgerock-runpod-watchdog/1.0",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = Request(url, data=body, headers=headers, method=method)
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                return json.loads(raw) if raw else {}
        except HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 409 and method == "POST":
                raw = exc.read().decode("utf-8", errors="replace").strip()
                try:
                    return json.loads(raw) if raw else {"conflict": True}
                except json.JSONDecodeError:
                    return {"conflict": True, "detail": raw}
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Runpod API {method} {path} failed with HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Runpod API {method} {path} network error: {exc.reason}") from exc

    def get_pod(self, pod_id: str) -> dict[str, Any] | None:
        return self._request("GET", f"/pods/{pod_id}")

    def stop_pod(self, pod_id: str) -> dict[str, Any] | None:
        return self._request("POST", f"/pods/{pod_id}/action", payload={"action": "stop"})


def _atomic_write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _extract_pod_status(pod: dict[str, Any] | None) -> str:
    if pod is None:
        return "NOT_FOUND"
    for key in ("desiredStatus", "status", "runtimeStatus"):
        val = pod.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().upper()
    return "UNKNOWN"


def _resolve_hourly_rate(explicit_rate: float, pod: dict[str, Any] | None) -> float:
    if explicit_rate and explicit_rate > 0:
        return float(explicit_rate)
    if pod is not None:
        for key in ("cost", "costPerHr", "pricePerHr"):
            val = pod.get(key)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
    return 0.0


def touch_heartbeat(
    pod_id: str,
    source: str,
    step: str | None = None,
    *,
    live_dir: Path = LIVE_LOG_DIR,
    now_epoch: float | None = None,
) -> Path:
    """Atomically record a heartbeat for `pod_id` without overwriting other pods."""
    live_dir.mkdir(parents=True, exist_ok=True)
    hb_path = live_dir / "heartbeat.json"
    epoch = float(time.time() if now_epoch is None else now_epoch)
    iso = datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()

    existing: dict[str, Any] = {}
    if hb_path.is_file():
        try:
            loaded = json.loads(hb_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    pods = existing.get("pods")
    if not isinstance(pods, dict):
        pods = {}
    pods[pod_id] = {
        "pod_id": pod_id,
        "source": source,
        "step": step,
        "epoch": epoch,
        "updated_at": iso,
    }
    return _atomic_write_json(hb_path, {"pods": pods, "last_pod_id": pod_id, "updated_at": iso})


def read_last_heartbeat_epoch(
    pod_id: str,
    started_epoch: float,
    *,
    live_dir: Path = LIVE_LOG_DIR,
) -> tuple[float, str]:
    """Return `(latest_epoch, source_label)` across `started_epoch`, `heartbeat.json`, and `status.json`."""
    best_epoch = float(started_epoch)
    best_source = "started_epoch"

    hb_path = live_dir / "heartbeat.json"
    if hb_path.is_file():
        try:
            hb_data = json.loads(hb_path.read_text(encoding="utf-8"))
            entry = (hb_data.get("pods") or {}).get(pod_id) if isinstance(hb_data, dict) else None
            if isinstance(entry, dict):
                ep = entry.get("epoch")
                if not isinstance(ep, (int, float)):
                    ep = _parse_iso_epoch(entry.get("updated_at"))
                if isinstance(ep, (int, float)) and float(ep) > best_epoch:
                    best_epoch = float(ep)
                    best_source = str(entry.get("source") or "heartbeat.json")
        except (OSError, json.JSONDecodeError):
            pass

    status_path = live_dir / "status.json"
    if status_path.is_file():
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(st, dict) and st.get("pod_id") == pod_id:
                ep = _parse_iso_epoch(st.get("updated_at"))
                if ep is not None and ep > best_epoch:
                    best_epoch = ep
                    best_source = "status.json"
        except (OSError, json.JSONDecodeError):
            pass

    return best_epoch, best_source


def watchdog_pid_path(pod_id: str, live_dir: Path = LIVE_LOG_DIR) -> Path:
    return live_dir / f"watchdog-{pod_id}.pid"


def watchdog_log_path(pod_id: str, live_dir: Path = LIVE_LOG_DIR) -> Path:
    return live_dir / f"watchdog-{pod_id}.log"


def watchdog_status_path(pod_id: str, live_dir: Path = LIVE_LOG_DIR) -> Path:
    return live_dir / f"watchdog-{pod_id}.status.json"


def write_watchdog_status(pod_id: str, result: dict[str, Any], *, live_dir: Path = LIVE_LOG_DIR) -> Path:
    return _atomic_write_json(watchdog_status_path(pod_id, live_dir), result)


def format_emergency_stop_commands(pod_id: str) -> list[str]:
    """Return copy-pasteable manual stop commands referencing `$RUNPOD_API_KEY` literally."""
    script_rel = "docs/superpowers/scripts/runpod/pod_watchdog.py"
    return [
        f"python3 {script_rel} stop-now --pod-id {pod_id}",
        f'curl -sS -X POST "https://api.runpod.io/v2/pods/{pod_id}/action" '
        '-H "Authorization: Bearer $RUNPOD_API_KEY" '
        '-H "Content-Type: application/json" '
        '-d \'{"action":"stop"}\'',
    ]


def evaluate_once(
    pod_id: str,
    *,
    client: RunpodRestV2Client | Any,
    started_epoch: float,
    now_epoch: float | None = None,
    idle_minutes: float = 20.0,
    max_hours: float = 30.0,
    max_usd: float = 150.0,
    hourly_rate: float = 0.0,
    live_dir: Path = LIVE_LOG_DIR,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate watchdog rules once against live Runpod status and local heartbeats."""
    now = float(time.time() if now_epoch is None else now_epoch)
    pod = client.get_pod(pod_id)
    pod_status = _extract_pod_status(pod)
    effective_rate = _resolve_hourly_rate(hourly_rate, pod)

    elapsed_seconds = max(0.0, now - float(started_epoch))
    elapsed_hours = elapsed_seconds / 3600.0
    estimated_usd = elapsed_hours * effective_rate

    last_hb, hb_source = read_last_heartbeat_epoch(pod_id, started_epoch, live_dir=live_dir)
    idle_seconds = max(0.0, now - last_hb)

    base = {
        "pod_id": pod_id,
        "checked_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        "pod_status": pod_status,
        "hourly_rate_usd": round(effective_rate, 4),
        "elapsed_seconds": round(elapsed_seconds, 1),
        "elapsed_hours": round(elapsed_hours, 4),
        "estimated_usd": round(estimated_usd, 4),
        "idle_seconds": round(idle_seconds, 1),
        "heartbeat_source": hb_source,
        "dry_run": bool(dry_run),
    }

    if pod is None or pod_status in STOPPED_STATUSES:
        return {**base, "action": "ALREADY_STOPPED", "reason": pod_status}

    trigger_reason: str | None = None
    if max_hours > 0 and elapsed_hours >= max_hours:
        trigger_reason = "hard_ttl"
    elif max_usd > 0 and effective_rate > 0 and estimated_usd >= max_usd:
        trigger_reason = "budget_cap"
    elif idle_minutes > 0 and idle_seconds >= idle_minutes * 60.0:
        trigger_reason = "idle_timeout"

    if trigger_reason is None:
        return {**base, "action": "CONTINUE", "reason": None}

    if dry_run:
        return {**base, "action": f"WOULD_STOP:{trigger_reason}", "reason": trigger_reason}

    client.stop_pod(pod_id)
    after_pod = client.get_pod(pod_id)
    post_status = _extract_pod_status(after_pod)
    return {
        **base,
        "action": f"STOPPED:{trigger_reason}",
        "reason": trigger_reason,
        "post_stop_status": post_status,
    }


def _require_api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("RUNPOD_API_KEY environment variable is not set or empty.")
    return key


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _disarm_pid_file(pod_id: str, live_dir: Path = LIVE_LOG_DIR) -> bool:
    pid_file = watchdog_pid_path(pod_id, live_dir)
    if not pid_file.is_file():
        return False
    stopped_proc = False
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        if _is_pid_alive(pid):
            os.kill(pid, signal.SIGTERM)
            stopped_proc = True
    except (OSError, ValueError):
        pass
    try:
        pid_file.unlink()
    except FileNotFoundError:
        pass
    return stopped_proc


def cmd_start(args: argparse.Namespace) -> int:
    _require_api_key()
    live_dir = args.live_dir
    live_dir.mkdir(parents=True, exist_ok=True)
    _disarm_pid_file(args.pod_id, live_dir)

    started_epoch = float(args.started_epoch if args.started_epoch is not None else time.time())
    touch_heartbeat(args.pod_id, source="watchdog:start", step="init", live_dir=live_dir, now_epoch=started_epoch)

    log_path = watchdog_log_path(args.pod_id, live_dir)
    pid_path = watchdog_pid_path(args.pod_id, live_dir)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "watch",
        "--pod-id",
        args.pod_id,
        "--idle-minutes",
        str(args.idle_minutes),
        "--max-hours",
        str(args.max_hours),
        "--max-usd",
        str(args.max_usd),
        "--hourly-rate",
        str(args.hourly_rate),
        "--poll-seconds",
        str(args.poll_seconds),
        "--started-epoch",
        str(started_epoch),
        "--live-dir",
        str(live_dir),
    ]
    if args.dry_run:
        cmd.append("--dry-run")

    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")

    summary = {
        "pod_id": args.pod_id,
        "watchdog_pid": proc.pid,
        "idle_minutes": args.idle_minutes,
        "max_hours": args.max_hours,
        "max_usd": args.max_usd,
        "poll_seconds": args.poll_seconds,
        "log_file": str(log_path),
        "pid_file": str(pid_path),
        "emergency_stop_commands": format_emergency_stop_commands(args.pod_id),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    key = _require_api_key()
    client = RunpodRestV2Client(key)
    live_dir = args.live_dir
    started_epoch = float(args.started_epoch if args.started_epoch is not None else time.time())
    pid_path = watchdog_pid_path(args.pod_id, live_dir)

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        while not stop_requested:
            try:
                res = evaluate_once(
                    args.pod_id,
                    client=client,
                    started_epoch=started_epoch,
                    idle_minutes=args.idle_minutes,
                    max_hours=args.max_hours,
                    max_usd=args.max_usd,
                    hourly_rate=args.hourly_rate,
                    live_dir=live_dir,
                    dry_run=args.dry_run,
                )
            except Exception as exc:  # noqa: BLE001 — keep daemon alive across transient network glitches
                res = {
                    "pod_id": args.pod_id,
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                    "action": "ERROR",
                    "error": str(exc),
                }
            write_watchdog_status(args.pod_id, res, live_dir=live_dir)
            print(json.dumps(res, ensure_ascii=False), flush=True)

            action = str(res.get("action", ""))
            if args.once or action == "ALREADY_STOPPED" or action.startswith("STOPPED:"):
                return 0
            for _ in range(max(1, int(args.poll_seconds))):
                if stop_requested:
                    break
                time.sleep(1.0)
        return 0
    finally:
        if pid_path.is_file():
            try:
                if int(pid_path.read_text(encoding="utf-8").strip()) == os.getpid():
                    pid_path.unlink()
            except (OSError, ValueError):
                pass


def cmd_heartbeat(args: argparse.Namespace) -> int:
    path = touch_heartbeat(
        args.pod_id,
        source=args.source,
        step=args.step,
        live_dir=args.live_dir,
    )
    print(json.dumps({"pod_id": args.pod_id, "heartbeat_file": str(path)}, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    live_dir = args.live_dir
    pid_file = watchdog_pid_path(args.pod_id, live_dir)
    pid = None
    alive = False
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            alive = _is_pid_alive(pid)
        except (OSError, ValueError):
            pid = None
    st_file = watchdog_status_path(args.pod_id, live_dir)
    last_status = None
    if st_file.is_file():
        try:
            last_status = json.loads(st_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            last_status = None
    print(
        json.dumps(
            {
                "pod_id": args.pod_id,
                "watchdog_pid": pid,
                "alive": alive,
                "last_status": last_status,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_disarm(args: argparse.Namespace) -> int:
    killed = _disarm_pid_file(args.pod_id, args.live_dir)
    print(json.dumps({"pod_id": args.pod_id, "disarmed": True, "stopped_process": killed}))
    return 0


def cmd_stop_now(args: argparse.Namespace) -> int:
    key = _require_api_key()
    client = RunpodRestV2Client(key)
    before = _extract_pod_status(client.get_pod(args.pod_id))
    if before not in STOPPED_STATUSES and before != "NOT_FOUND":
        client.stop_pod(args.pod_id)
    after = _extract_pod_status(client.get_pod(args.pod_id))
    disarmed = _disarm_pid_file(args.pod_id, args.live_dir)
    print(
        json.dumps(
            {
                "pod_id": args.pod_id,
                "before_status": before,
                "after_status": after,
                "disarmed_watchdog": disarmed,
            },
            indent=2,
        )
    )
    return 0


def _add_policy_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--idle-minutes", type=float, default=20.0)
    parser.add_argument("--max-hours", type=float, default=30.0)
    parser.add_argument("--max-usd", type=float, default=150.0)
    parser.add_argument("--hourly-rate", type=float, default=0.0)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--started-epoch", type=float, default=None)
    parser.add_argument("--live-dir", type=Path, default=LIVE_LOG_DIR)
    parser.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Host-side Runpod Pod watchdog (idle timeout, hard TTL, and budget cap)."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_start = sub.add_parser("start", help="Launch detached watchdog process for a Pod.")
    _add_policy_args(p_start)
    p_start.set_defaults(func=cmd_start)

    p_watch = sub.add_parser("watch", help="Run watchdog loop in foreground (used by start).")
    _add_policy_args(p_watch)
    p_watch.add_argument("--once", action="store_true")
    p_watch.set_defaults(func=cmd_watch)

    p_hb = sub.add_parser("heartbeat", help="Refresh local heartbeat for a Pod.")
    p_hb.add_argument("--pod-id", required=True)
    p_hb.add_argument("--source", default="manual")
    p_hb.add_argument("--step", default=None)
    p_hb.add_argument("--live-dir", type=Path, default=LIVE_LOG_DIR)
    p_hb.set_defaults(func=cmd_heartbeat)

    p_st = sub.add_parser("status", help="Inspect watchdog liveness and last check status.")
    p_st.add_argument("--pod-id", required=True)
    p_st.add_argument("--live-dir", type=Path, default=LIVE_LOG_DIR)
    p_st.set_defaults(func=cmd_status)

    p_disarm = sub.add_parser("disarm", help="Stop local watchdog process after Pod termination.")
    p_disarm.add_argument("--pod-id", required=True)
    p_disarm.add_argument("--live-dir", type=Path, default=LIVE_LOG_DIR)
    p_disarm.set_defaults(func=cmd_disarm)

    p_stop = sub.add_parser("stop-now", help="Immediately stop the Pod via Runpod REST v2 and verify.")
    p_stop.add_argument("--pod-id", required=True)
    p_stop.add_argument("--live-dir", type=Path, default=LIVE_LOG_DIR)
    p_stop.set_defaults(func=cmd_stop_now)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
