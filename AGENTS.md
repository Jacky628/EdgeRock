# Repository Guidelines

## Project Structure & Module Organization

EdgeRock provides Python inference and evaluation for EdgeRock-4B. `run.py` is the CLI entry point; `configuration_edgerock.py` and `modeling_edgerock.py` implement model integration. `runtime/model/` contains memory and inference kernels, `runtime/optimizations/` contains CUDA optimizations, and `runtime/evaluation/` and `runtime/scoring/` implement benchmark verification. Serving adapters live in `vllm_edgerock.py` and `sglang_models/`. Documentation lives in `USAGE.md` and `docs/`, report sources in `docs/report/latex/`, and figures in `assets/`. Preserve licenses and attribution in `runtime/third_party/`.

## Build, Test, and Development Commands

Run commands from the repository root. Use Python 3.10+ and platform-appropriate PyTorch. Prepare the checkpoint and copy the matching model/configuration files as described in `USAGE.md` before inference.

- `python -m venv .venv` followed by `source .venv/bin/activate`: create and activate a local environment.
- `python -m pip install ./wheels/transformers-5.7.0.dev0-py3-none-any.whl -e .`: install the bundled Transformers version and editable runtime.
- `python -I run.py demo --model checkpoints/EdgeRock-4B --backend torch --device cpu --prompt 'Compute 17 × 23.' --max-new-tokens 512`: run a portable inference smoke check.
- `docker build -t edgerock-runtime .`: build the pinned Hopper CUDA environment.
- `python -m pip install -e '.[evaluation]'`: install evaluation dependencies.
- `python -I run.py evaluate --model checkpoints/EdgeRock-4B --suite text --gpus 0 --batch 1 --limit-per-source 1 --output outputs/smoke-text`: run a limited evaluation after downloading evaluation inputs.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` functions/modules, `PascalCase` classes, and `UPPER_SNAKE_CASE` constants. Match nearby code and retain useful type annotations. No formatter or linter is configured; avoid unrelated formatting changes. Keep portable behavior and CUDA-specific optimizations clearly separated.

## Testing Guidelines

No dedicated first-party test suite or coverage threshold is configured. Validate inference changes with the demo and relevant text, memory, or vision evaluations. Use fresh output directories. For CUDA changes, compare `fast` and `reference` profiles and record hardware, precision, batch size, token lengths, and memory/throughput metrics. If adding automated tests, use `tests/test_<module>.py` and document the runner.

## Commit & Pull Request Guidelines

History favors short imperative subjects, such as “Use BF16 state at every CUDA batch”; occasional `docs:` prefixes appear. Keep commits focused. PRs should explain the change, link relevant issues, list validation commands and results, and identify checkpoint or hardware requirements. Include before/after measurements for performance changes and screenshots for visual documentation changes. Keep checkpoints, generated outputs, and virtual environments untracked.
