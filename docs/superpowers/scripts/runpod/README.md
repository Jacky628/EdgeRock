# Runpod Safe-Execution Runbook

To prevent idle GPU charges if an AI session hits a quota limit or disconnects mid-run, decouple Pod lifecycle safety from the chat session using the host-side watchdog (`pod_watchdog.py`).

## 1. Arm the Watchdog Immediately After `create-pod`

Run on the local host (requires `RUNPOD_API_KEY` in the local environment; never placed inside the Pod):

```bash
python3 docs/superpowers/scripts/runpod/pod_watchdog.py start \
  --pod-id <POD_ID> \
  --idle-minutes 20 \
  --max-hours 30.0 \
  --max-usd 150.0
```

- **Idle timeout (`--idle-minutes 20`)**: Automatically sends `POST /v2/pods/<POD_ID>/action` `{"action":"stop"}` if no heartbeat arrives in `outputs/runpod-live-logs/heartbeat.json` or `status.json` within 20 minutes.
- **Hard TTL (`--max-hours 30.0`) & Budget cap (`--max-usd 150.0`)**: Stops the Pod regardless of activity once elapsed wall time or estimated compute spend reaches the cap.
- `stop` halts GPU billing (`$0/hr`) while preserving Network Volume data and downloaded weights.

## 2. Automatic Heartbeats from `pod_runner.py`

`pod_runner.py run-step` refreshes `heartbeat.json` on every 15s poll tick inside `write_status()`. Pass `--pod-id <POD_ID>` to `push-tar` and `pull-dir` so transfers refresh the heartbeat as well. For long non-`pod_runner` manual steps, refresh manually:

```bash
python3 docs/superpowers/scripts/runpod/pod_watchdog.py heartbeat --pod-id <POD_ID> --step manual-check
```

## 3. Pause During Debugging & Disarm After Cleanup

- **Long debugging pause** (reading logs, diagnosing upstream regressions): stop the GPU immediately and keep Network Volume state intact:

```bash
python3 docs/superpowers/scripts/runpod/pod_watchdog.py stop-now --pod-id <POD_ID>
```

- **Check watchdog status**:

```bash
python3 docs/superpowers/scripts/runpod/pod_watchdog.py status --pod-id <POD_ID>
```

- **After `delete-pod`**:

```bash
python3 docs/superpowers/scripts/runpod/pod_watchdog.py disarm --pod-id <POD_ID>
```

## 4. Direct Emergency Stop (Zero Script Dependency)

```bash
curl -sS -X POST "https://api.runpod.io/v2/pods/<POD_ID>/action" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"action":"stop"}'
```
