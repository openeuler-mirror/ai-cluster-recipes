# aidc-ai-infra-tui

A terminal-UI (TUI) toolkit for **openEuler / AI Infra** inference clusters, built around **MindIE-Motor** (Coordinator + Prefill/Decode engines). It provides an operations console, an autoscaling walkthrough, and three targeted verification tools.

Each tool is a single-file script that depends only on the Python 3 standard library; no pip installation is required.

## Components

| File | Purpose | Description |
| --- | --- | --- |
| `config.toml` | Environment configuration | Every deployment-specific value lives here; each tool parses it directly at startup with the standard library (`tomllib`), and missing keys are rejected loudly; edit this file to move the tools to another cluster |
| `main.py` | Operations console | Logo → environment checks (six items) → node inventory (per-card AI core, HBM, temperature, power, occupied instances) → feature selection → status bar; the other tools can be embedded in the same screen |
| `autoscale.py` | Autoscaling walkthrough | Environment self-check → steady baseline → load injection and scale-out → full-load observation → load stop and scale-in → summary; load is generated inside the container by `vllm bench serve` |
| `benchmark.py` | Benchmark | Sweeps the cartesian product of input length × concurrency; the output length is fixed at 128, and the results table shows TTFT / TPOT / end-to-end time |
| `kv_affinity.py` | KV-cache affinity verification | Session 1 warms up over several turns to build KV ownership, then session 2 is generated and both are sent concurrently; session 1 must return to its holder via `kv_cache_affinity` while session 2 is balanced elsewhere via `load_balance` |
| `mooncake_pool.py` | KV-store pooling verification | Warms up the Mooncake KV store, then runs sequential rounds at concurrency 1, each appending 4096 tokens to the previous prompt; reports store capacity and usage plus per-request hit rates, split into prefix cache and external prefix cache |

## Usage

```bash
python3 main.py            # interactive: arrows to select, Enter to open, q to quit

python3 autoscale.py       # standalone; Ctrl-C to exit
python3 benchmark.py
python3 kv_affinity.py
python3 mooncake_pool.py
```

## Requirements

- Python 3.11+ with a POSIX terminal (Python 3.8–3.10 also works when the `tomli` backport is installed)
- `kubectl` on the host, with RBAC in the target namespace; `npu-smi`, `docker` and `hostname -I` feed the status panels
- Access to the inference cluster:
  - the Coordinator NodePort (default `http://<node-ip>:31015`, OpenAI-compatible `/v1/completions`)
  - the observability metrics endpoint (a local port-forward by default, `http://127.0.0.1:31017/metrics`)
- Some tools generate load inside the container and depend on `vllm bench serve` and the in-container tokenizer path

## Notes

- The verification tools mutate cluster state (scale-out and scale-in); `kv_affinity.py` restores `minReplicas=1` on exit. Run them in a test namespace only.
- Run artifacts are written under `log/` next to the scripts (per-tool reports, the autoscale benchmark log, benchmark group logs and cached results); the directory is created automatically and ignored by git.
