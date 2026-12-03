# Research Compute MCP — HW3 MVP

A read-only, deterministic compute planner for FlashMap/BlockGen/other ML experiments. One actual MCP tool (`recommend_compute`), three resource sources, and the course's generator/critic scenario. No neural model is used *inside* the MCP server. The LLM only interprets a request and uses the tool.

## What works in the MVP

- Local: a CUDA-enabled PyTorch interpreter on **this host** probes each visible device by a tiny allocation and `mem_get_info`. No assumptions about remote home PC access. If absent/unavailable, omit it. Set `COMPUTE_LOCAL_PYTHON` if the AI4Science venv has no GPU PyTorch. No benchmark and no multi-GPU planning.
- Vast.ai: read-only POST to official `/api/v0/bundles/`, authenticated via `VAST_API_KEY`, one GPU, verified/rentable, reliability >=0.95, enough available duration, budget filter, specified disk. Up to 100 cheapest matching API offers, then local ranking. `dph_total` estimates rental and allocated disk; transfer and other costs not included. Availability may change. Launch hints are not executed.
- DataSphere Jobs: execute authenticated `datasphere project job list -p ...` to verify read access, then use a **manually confirmed** allowlist of single-GPU configurations and a public Russian tariff snapshot (RUB incl. VAT). Actual capacity/queue, job submission permissions, credit balance and final account rates are not verified; recommendations are conditional. T4i VRAM is listed but its comparable peak is unknown by default. Override with a sourced value if available. Requires `COMPUTE_USD_RUB` supplied by the user; no assumed exchange rate. No grant is treated as free.

## Scoring and limitations

Hard constraints: VRAM available to a *single* GPU, requested rental hours, total rental budget, optional minimum peak performance. Ranking: `3600 * peak_tflops / usd_hour` = theoretical tera-FLOPs per USD, with a special priority rule for zero-rental-cost local GPUs that satisfy all constraints. Local cost can be configured to include electricity. Comparable precision: **dense FP16 tensor with FP32 accumulation**, nominal peak. No estimate of actual task throughput or model FLOP requirements, no guarantee of meeting a training deadline. Unknown GPU peak is left unranked, rather than combining incompatible FLOPS/TOPS. Add verified normalized model names using `COMPUTE_GPU_PEAKS_JSON`. Quotes and FX may change; verify before booking. `snapshot_name` is optional and saves all candidates in the project's `bus/` for the scenario, never secrets.

MVP deliberately omits automatic provisioning, SSH, job upload/download, cancellation and benchmarking. It produces launch hints. This is safe for the assignment's real read-only demo; do not claim a live paid run.

## Install and configure

Python 3.10+ and the existing AI4Science agent. First run without any cloud credentials:

```bash
python tool/compute_tools_mcp.py --selftest
python tool/compute_tools_mcp.py --recommend --min-vram 16 --hours 4 --budget 8 --min-peak 60
```

The offline selftest uses explicitly synthetic fixtures and mocked API/CLI responses, not live offers. Normal recommendation never silently switches to mock data. A missing backend is reported.

Install DataSphere CLI where the MCP process can find it (`pip install datasphere` in the agent environment, or ensure its separate environment's CLI is on PATH). Install/configure Yandex Cloud CLI `yc`, authenticate as the authorized account, and test `datasphere project job list -p <project-id>` manually. Check allowed configurations in the actual project/community. Vast API key: https://console.vast.ai/manage-keys/ — set `VAST_API_KEY` locally, do not paste into chats, source code, arguments, or report. Use a least-privilege key that can search offers if available.

Set the variables described in `.env.example` in the environment where the agent runs, or in the agent's own ignored `.env`. The standalone CLI reads environment variables, not the `.env.example` file. No real keys in Git. For DataSphere set `DATASPHERE_PROJECT_ID`, `DATASPHERE_ALLOWED_CONFIGS` (comma-separated, e.g. `g2.1,gt4i.1` *only if authorized*), `COMPUTE_USD_RUB` (current RUB/USD or conservative account conversion). Optional `COMPUTE_LOCAL_PYTHON` and `COMPUTE_LOCAL_USD_HOUR`. For WSL2, use the CUDA-enabled interpreter inside WSL and configure credentials there. On a headless remote server DataSphere may need an authorized service account instead of interactive user authentication; follow official authentication documentation.

### AI4Science MCP connection

Copy `tool/compute_tools_mcp.py` to `AI4Science-Agent/src/`, `tool/compute-tools-mcp` and `tool/compute-tools-mcp.bat` to `AI4Science-Agent/bin/`. Make the shell launcher executable on Linux/WSL. In `AI4Science-Agent/recipes/ai4science.yaml`, append under the existing `extensions:` (do not duplicate the top-level key):

```yaml
  - type: stdio
    name: research-compute
    cmd: bin/compute-tools-mcp
    args: []
    timeout: 120
    description: "Select research GPU resources on local CUDA, Vast.ai and DataSphere by budget, VRAM and FLOPs per dollar."
```

On Windows use the actual launcher mapping of the installed AI4Science version; if it does not automatically resolve `bin/compute-tools-mcp` to `.bat`, explicitly use `cmd: bin/compute-tools-mcp.bat` following the course agent's existing MCP example. Keep the existing patched BotHub provider. The MCP package is already part of the course environment; if not, install a compatible `mcp` version there. Run `ai4science doctor` and verify the extension actually loads in the session; doctor implementations may only probe the built-in module.

From the **HW3 project root**, launch `ai4science` with your configured BotHub model. Prompt WITHOUT naming the tool:

> Подбери одну видеокарту для пилотного обучения драфтера: минимум 16 GiB VRAM, четыре часа аренды, бюджет $8, диск 40 GB, не менее 60 dense FP16 tensor TFLOP/s с FP32 accumulation. Сравни доступные мне локальные и облачные ресурсы. Ничего не арендуй.

Save the actual tool call and answer in `evidence/`, redacting secrets/private IDs. If it does not call the MCP, fix documentation or extension loading and record the real fix. A CLI-only result is not sufficient for K2.

## Generator/critic scenario

`scenario/task.md` defines the demonstration (pilot AR drafter, **planning assumptions** not measured requirements); `scenario/roles/` defines the two independent agents; the original course `run_scenario.sh` executes them sequentially using `ai4science run -m "$MODEL"`. Make sure the actual BotHub-patched wrapper supports this invocation and model identifier; adjust only as necessary. Use a model with real tool calling. Start from the root (Linux/WSL, not ordinary PowerShell):

```bash
export MODEL='<actual working model identifier>'
# Record real token/usage counter before starting (BotHub dashboard if Yandex proxy bypassed).
tmux new-session -d -s hw3 'bash scenario/run_scenario.sh; exec bash'
tmux ls
tmux attach -t hw3
# Detach Ctrl+B then D. Close the SSH connection/terminal; reconnect, run:
tmux ls
tail scenario/journal.log
```

`exec bash` keeps the session available for reconnect evidence even if the script finishes quickly. Record **actual** evidence before/after reconnection; the course permits local tmux if course server access is absent, state that in the report. Record final usage; if token counts are unavailable for BotHub, give the actual available counter/cost and disclose missing token data (never invent). Preserve `bus/draft_N.md`, `bus/review_N.md`, `bus/offers_N.json`, `bus/INDEX.md`, journal and redacted relevant run logs. Critic checks ranking using `--verify-plan` and reviews constraints, caveats and claimed numbers, never modifies the draft. Accept or reject honestly. A fresh query may produce different offers; reproducibility means repeated procedure and deterministic replay of saved snapshot, not identical live prices. Re-run a completed scenario only in a separate clean copy, or archive old outputs and remove state deliberately; never overwrite actual evidence unintentionally.

## Finish and submit

Create a separate local Git repo if desired. Fill `REPORT.md` from `REPORT_TEMPLATE.md` with actual observations and provenance. The tool concept and chosen scope came from the user; code/role drafts are AI-generated, course template/script are sourced. Mark edits accurately. Keep the official checker unchanged. Before final submission, review the entire staged diff, especially raw logs, for secrets and private information. Then commit the real report and evidence, tag `hw3`, and run `python check_hw3.py` from the root. The official checker expects 14/14 for a single tool. Do not invent missing evidence or make a fake tag. Share/push only after user permission; if private, invite instructor as required. Form: https://forms.yandex.ru/cloud/6afb809595add548b97525d0 . Original due date Nov 30 before week 12 lecture; late work half credit; see `course/ASSIGNMENT.md` and `course/RUBRIC.md`.

## Sources / code provenance

- [Course assignment and rubric](course/ASSIGNMENT.md); `check_hw3.py`, original `scenario/run_scenario.sh` and report template are copied from the supplied course starter `[источник]`. Custom planner, role drafts, setup instructions `[порождено]` (ChatGPT GPT-6.2); verified locally with `--selftest`, not yet live authenticated.
- Vast REST schema: https://github.com/vast-ai/docs/blob/main/api-reference/openapi/yaml/search_offers.yaml and https://vast.ai/developers/api ; CLI https://github.com/vast-ai/vast-cli .
- DataSphere CLI/auth: https://yandex.cloud/ru/docs/datasphere/concepts/jobs/cli and https://yandex.cloud/ru/docs/datasphere/operations/projects/authentication . Configuration list: https://yandex.cloud/ru/docs/datasphere/concepts/configurations ; pricing: https://yandex.cloud/ru/docs/datasphere/pricing (Russian public list price; static snapshot prepared Dec 3 2026; check current rate). T4i 50 units/s × 0.0013 RUB/unit × 3600 = 234 RUB/h.
- Nominal GPU mixed precision estimates: https://docs.cloud.google.com/compute/docs/gpus ; https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/ ; https://forgather.readthedocs.io/en/latest/trainers/training-performance-metrics/ . Approximate catalogue, not benchmark; variants may differ.

## Status at handoff

The contained implementation is a starter MVP, not a completed HW3 submission. No provider credentials, access to the user's local computer, MCP package or live Goose run in the build environment. The local selftest and CLI execution were checked; live API, MCP handshake, actual project permissions, and tmux run remain to be tested on the user's machine. No rental or submission occurred, no Git remote was created.
