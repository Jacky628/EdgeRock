#!/usr/bin/env python3
"""Runpod Pod execution, file transfer, and live log mirroring helper over SSH.

Streams archives directly over SSH stdin/stdout (no sftp-server dependency) and
runs long phases detached on the Pod while mirroring incremental logs every 10s
into /root/EdgeRock/outputs/runpod-live-logs/current.log and status.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[4]
LIVE_LOG_DIR = ROOT / "outputs" / "runpod-live-logs"
REMOTE_LOG_DIR = "/workspace/accept-logs"
DEFAULT_SSH_KEY = ROOT / "outputs" / "runpod-staging" / "id_ed25519"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ssh_argv(
    host: str,
    port: int,
    user: str,
    key: Path,
    remote_cmd: str,
) -> list[str]:
    return [
        "ssh",
        "-T",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=6",
        "-i",
        str(key),
        "-p",
        str(port),
        f"{user}@{host}",
        remote_cmd,
    ]


def run_ssh(
    args: argparse.Namespace,
    remote_cmd: str,
    *,
    input_bytes: bytes | None = None,
    timeout: int = 60,
    retries: int = 12,
) -> subprocess.CompletedProcess[bytes]:
    argv = build_ssh_argv(args.ssh_host, args.ssh_port, args.ssh_user, args.ssh_key, remote_cmd)
    last_proc: subprocess.CompletedProcess[bytes] | None = None
    for attempt in range(retries):
        try:
            proc = subprocess.run(
                argv,
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
            # SSH itself returns 255 on transport/connection failure; retry transient transport errors
            # (but fail fast on local sandbox "Network is unreachable" / "Operation not permitted").
            if proc.returncode == 255 and attempt + 1 < retries:
                err_txt = proc.stderr.decode("utf-8", errors="replace")
                if "Network is unreachable" in err_txt or "Operation not permitted" in err_txt:
                    return proc
                last_proc = proc
                time.sleep(min(15, 3 + attempt * 2))
                continue
            return proc
        except subprocess.TimeoutExpired as exc:
            if attempt + 1 < retries:
                time.sleep(min(15, 3 + attempt * 2))
                continue
            raise RuntimeError(f"SSH timed out after {timeout}s") from exc
    assert last_proc is not None
    return last_proc


def _record_heartbeat(pod_id: str, source: str, step: str | None = None, live_dir: Path = LIVE_LOG_DIR) -> None:
    if not pod_id:
        return
    try:
        from pod_watchdog import touch_heartbeat
        touch_heartbeat(pod_id, source=source, step=step, live_dir=live_dir)
    except Exception:
        hb_path = live_dir / "heartbeat.json"
        now_epoch = time.time()
        iso = datetime.now(timezone.utc).isoformat()
        existing: dict = {}
        if hb_path.is_file():
            try:
                loaded = json.loads(hb_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                existing = {}
        pods = existing.get("pods") if isinstance(existing.get("pods"), dict) else {}
        pods[pod_id] = {"pod_id": pod_id, "source": source, "step": step, "epoch": now_epoch, "updated_at": iso}
        tmp = live_dir / "heartbeat.json.tmp"
        tmp.write_text(json.dumps({"pods": pods, "last_pod_id": pod_id, "updated_at": iso}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(hb_path)


def write_status(
    *,
    pod_id: str,
    step: str,
    state: str,
    step_elapsed: float,
    total_elapsed: float,
    hourly_rate: float,
    log_file: Path,
    exit_code: int | None = None,
) -> None:
    LIVE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    status = {
        "pod_id": pod_id,
        "step": step,
        "state": state,
        "exit_code": exit_code,
        "step_elapsed_seconds": round(step_elapsed, 1),
        "total_elapsed_seconds": round(total_elapsed, 1),
        "estimated_compute_usd": round((total_elapsed / 3600.0) * hourly_rate, 3),
        "hourly_rate_usd": hourly_rate,
        "log_file": str(log_file),
        "current_log": str(LIVE_LOG_DIR / "current.log"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = LIVE_LOG_DIR / "status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(LIVE_LOG_DIR / "status.json")
    _record_heartbeat(pod_id, source="pod_runner:status", step=step, live_dir=LIVE_LOG_DIR)


def cmd_push_tar(args: argparse.Namespace) -> int:
    tar_path = args.tar.resolve()
    if not tar_path.is_file():
        raise FileNotFoundError(f"Archive not found: {tar_path}")
    _record_heartbeat(getattr(args, "pod_id", ""), source="pod_runner:push-tar", step="push-tar", live_dir=LIVE_LOG_DIR)
    local_sha = sha256_file(tar_path)
    total_bytes = tar_path.stat().st_size
    remote_tmp = "/tmp/edgerock-workspace.tar.gz"

    print(f"[push-tar] streaming {total_bytes} bytes to {args.ssh_user}@{args.ssh_host}:{args.ssh_port} ...", flush=True)
    stream_cmd = f"rm -f {remote_tmp} && mkdir -p {args.dest} && cat > {remote_tmp}"
    argv = build_ssh_argv(args.ssh_host, args.ssh_port, args.ssh_user, args.ssh_key, stream_cmd)
    for attempt in range(4):
        with tar_path.open("rb") as fh:
            proc = subprocess.run(argv, stdin=fh, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        if proc.returncode == 0:
            break
        if attempt + 1 == 4:
            raise RuntimeError(f"SSH stream upload failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')}")
        time.sleep(5)

    verify_cmd = (
        f"set -e; "
        f"got=$(sha256sum {remote_tmp} | awk '{{print $1}}'); "
        f"test \"$got\" = \"{local_sha}\"; "
        f"tar -xzf {remote_tmp} -C {args.dest}; "
        f"rm -f {remote_tmp}; "
        f"if [ -d {args.dest}/checkpoints/EdgeRock-4B ]; then "
        f"cp {args.dest}/config.json {args.dest}/configuration_edgerock.py {args.dest}/modeling_edgerock.py {args.dest}/checkpoints/EdgeRock-4B/ && "
        f"cmp -s {args.dest}/config.json {args.dest}/checkpoints/EdgeRock-4B/config.json && "
        f"cmp -s {args.dest}/configuration_edgerock.py {args.dest}/checkpoints/EdgeRock-4B/configuration_edgerock.py && "
        f"cmp -s {args.dest}/modeling_edgerock.py {args.dest}/checkpoints/EdgeRock-4B/modeling_edgerock.py && "
        f"echo CHECKPOINT_SYNC_OK; "
        f"fi; "
        f"echo PUSH_OK"
    )
    vr = run_ssh(args, verify_cmd, timeout=120)
    out_text = vr.stdout.decode("utf-8", errors="replace").strip()
    if vr.returncode != 0 or "PUSH_OK" not in out_text:
        raise RuntimeError(f"Remote extract/verify failed (rc={vr.returncode}): {out_text}\n{vr.stderr.decode(errors='replace')}")
    print(f"[push-tar] verified sha256={local_sha} ({out_text})", flush=True)
    _record_heartbeat(getattr(args, "pod_id", ""), source="pod_runner:push-tar", step="push-tar:done", live_dir=LIVE_LOG_DIR)
    return 0


def cmd_run_step(args: argparse.Namespace) -> int:
    step = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.step)
    LIVE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    local_step_log = LIVE_LOG_DIR / f"{step}.log"
    local_current_log = LIVE_LOG_DIR / "current.log"

    remote_sh = f"{REMOTE_LOG_DIR}/{step}.sh"
    remote_log = f"{REMOTE_LOG_DIR}/{step}.log"
    remote_exit = f"{REMOTE_LOG_DIR}/{step}.exit"
    remote_pid = f"{REMOTE_LOG_DIR}/{step}.pid"

    # 1. Write remote script over stdin
    cmd_text = args.cmd_file.read_text(encoding="utf-8") if args.cmd_file is not None else args.cmd
    write_cmd = f"mkdir -p {REMOTE_LOG_DIR} && rm -f {remote_log} {remote_exit} {remote_pid} && cat > {remote_sh} && chmod +x {remote_sh}"
    wr = run_ssh(args, write_cmd, input_bytes=(cmd_text + "\n").encode("utf-8"), timeout=60)
    if wr.returncode != 0:
        raise RuntimeError(f"Failed writing remote step script {step}: {wr.stderr.decode(errors='replace')}")

    # 2. Launch detached background process on Pod via stdin (no shell quoting or $? expansion)
    inner_runner = (
        "import pathlib, subprocess\n"
        f"with open({remote_log!r}, 'ab') as f:\n"
        f"    rc = subprocess.call(['bash', {remote_sh!r}], stdout=f, stderr=subprocess.STDOUT)\n"
        f"pathlib.Path({remote_exit!r}).write_text(f'{{rc}}\\n')\n"
    )
    launch_py = (
        "import pathlib, subprocess, sys\n"
        f"pathlib.Path({remote_log!r}).touch()\n"
        f"runner = {inner_runner!r}\n"
        "proc = subprocess.Popen([sys.executable, '-c', runner], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
        f"pathlib.Path({remote_pid!r}).write_text(f'{{proc.pid}}\\n')\n"
        "print(proc.pid)\n"
    )
    lr = run_ssh(args, "python3 -", input_bytes=launch_py.encode("utf-8"), timeout=60)
    if lr.returncode != 0:
        raise RuntimeError(f"Failed launching detached step {step}: {lr.stderr.decode(errors='replace')}")

    step_start = time.time()
    total_start = args.started_epoch if args.started_epoch is not None else step_start
    header = f"\n===== [{datetime.now(timezone.utc).isoformat()}] STEP {step} (pod={args.pod_id}) =====\n"
    local_step_log.write_text(header, encoding="utf-8")
    with local_current_log.open("a", encoding="utf-8") as cf:
        cf.write(header)
    print(header, end="", flush=True)

    offset = 0
    while True:
        now = time.time()
        poll_py = (
            "import json, pathlib; "
            f"lp=pathlib.Path({remote_log!r}); ep=pathlib.Path({remote_exit!r}); "
            f"off={offset}; "
            "chunk=b''; size=lp.stat().st_size if lp.exists() else 0; "
            "f=lp.open('rb') if lp.exists() else None; "
            "(f.seek(off), chunk := f.read(262144), f.close()) if f else None; "
            "ec=int(ep.read_text().strip()) if ep.exists() and ep.read_text().strip() else None; "
            "print(json.dumps({'next_offset': off + len(chunk), 'size': size, 'text': chunk.decode('utf-8', errors='replace'), 'exit_code': ec}))"
        )
        pr = run_ssh(args, f"python3 -c {json.dumps(poll_py)}", timeout=60)
        if pr.returncode != 0:
            raise RuntimeError(f"Poll failed for step {step} (rc={pr.returncode}): {pr.stderr.decode(errors='replace')}")
        data = json.loads(pr.stdout.decode("utf-8", errors="replace"))
        text = data.get("text", "")
        offset = int(data.get("next_offset", offset))
        exit_code = data.get("exit_code")
        size = int(data.get("size", offset))

        if text:
            with local_step_log.open("a", encoding="utf-8") as sf:
                sf.write(text)
            with local_current_log.open("a", encoding="utf-8") as cf:
                cf.write(text)
            sys.stdout.write(text)
            sys.stdout.flush()

        write_status(
            pod_id=args.pod_id,
            step=step,
            state="DONE" if (exit_code is not None and offset >= size) else "RUNNING",
            step_elapsed=now - step_start,
            total_elapsed=now - total_start,
            hourly_rate=args.hourly_rate,
            log_file=local_step_log,
            exit_code=exit_code if offset >= size else None,
        )

        if exit_code is not None and offset >= size:
            footer = f"\n===== STEP {step} FINISHED exit_code={exit_code} elapsed={now - step_start:.1f}s =====\n"
            with local_step_log.open("a", encoding="utf-8") as sf:
                sf.write(footer)
            with local_current_log.open("a", encoding="utf-8") as cf:
                cf.write(footer)
            print(footer, end="", flush=True)
            return int(exit_code)

        if offset < size:
            continue
        time.sleep(max(2.0, float(args.poll_seconds)))


def cmd_pull_dir(args: argparse.Namespace) -> int:
    local_dir = args.local_dir.resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    local_tar = local_dir.parent / f"{local_dir.name}.tar.gz"
    _record_heartbeat(getattr(args, "pod_id", ""), source="pod_runner:pull-dir", step="pull-dir", live_dir=LIVE_LOG_DIR)

    stream_cmd = f"tar -czf - -C {args.remote_dir} ."
    argv = build_ssh_argv(args.ssh_host, args.ssh_port, args.ssh_user, args.ssh_key, stream_cmd)
    for attempt in range(4):
        with local_tar.open("wb") as out:
            proc = subprocess.run(argv, stdout=out, stderr=subprocess.PIPE, timeout=600)
        if proc.returncode == 0 and local_tar.stat().st_size > 0:
            break
        if attempt + 1 == 4:
            raise RuntimeError(f"SSH pull-dir failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')}")
        time.sleep(5)

    with tarfile.open(local_tar, "r:gz") as tf:
        members = tf.getmembers()
        tf.extractall(local_dir)
    digest = sha256_file(local_tar)
    print(
        json.dumps(
            {
                "local_dir": str(local_dir),
                "archive": str(local_tar),
                "bytes": local_tar.stat().st_size,
                "members": len(members),
                "sha256": digest,
            },
            indent=2,
        ),
        flush=True,
    )
    _record_heartbeat(getattr(args, "pod_id", ""), source="pod_runner:pull-dir", step="pull-dir:done", live_dir=LIVE_LOG_DIR)
    return 0


def add_ssh_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ssh-host", required=True)
    parser.add_argument("--ssh-port", type=int, required=True)
    parser.add_argument("--ssh-user", default="root")
    parser.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run commands on a Runpod Pod over SSH with live local log mirroring."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_push = sub.add_parser("push-tar", help="Stream and extract workspace archive into a Pod.")
    add_ssh_args(p_push)
    p_push.add_argument("--pod-id", default="", help="Optional Pod ID for watchdog heartbeat updates.")
    p_push.add_argument(
        "--tar",
        type=Path,
        default=ROOT / "outputs" / "runpod-staging" / "edgerock-workspace.tar.gz",
    )
    p_push.add_argument("--dest", default="/workspace/EdgeRock")
    p_push.set_defaults(func=cmd_push_tar)

    p_run = sub.add_parser("run-step", help="Run a step detached on Pod and stream/mirror logs locally.")
    add_ssh_args(p_run)
    p_run.add_argument("--pod-id", required=True)
    p_run.add_argument("--step", required=True)
    cmd_group = p_run.add_mutually_exclusive_group(required=True)
    cmd_group.add_argument("--cmd")
    cmd_group.add_argument("--cmd-file", type=Path)
    p_run.add_argument("--poll-seconds", type=float, default=15.0)
    p_run.add_argument("--hourly-rate", type=float, default=4.39)
    p_run.add_argument("--started-epoch", type=float, default=None)
    p_run.set_defaults(func=cmd_run_step)

    p_pull = sub.add_parser("pull-dir", help="Archive and stream an output directory from a Pod.")
    add_ssh_args(p_pull)
    p_pull.add_argument("--pod-id", default="", help="Optional Pod ID for watchdog heartbeat updates.")
    p_pull.add_argument("--remote-dir", required=True)
    p_pull.add_argument("--local-dir", type=Path, required=True)
    p_pull.set_defaults(func=cmd_pull_dir)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
