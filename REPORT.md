# HW3 | MCP and quality versus inference cost

`[написано]`

I proposed the joint TV vs inference FLOPs tradeoff and the loop where agents are playing with model parameter counts, levels and factorizations. Agent implemented the MCP integration, experiment, role prompts and orchestration.

## Resource selection

`[написано]`

min_vram_gib: float, hours: float, budget_usd: float, min_peak_tflops: float=0.0, disk_gb: int=40, snapshot_name: str=''

Find and rank suitable GPUs for a machine learning experiment by estimated FLOPs per dollar.
Use when deciding between this machine's CUDA GPU, live Vast.ai offers and DataSphere Jobs.
Supply required VRAM in GiB, maximum rental duration in hours, total USD budget, optional
minimum dense FP16 Tensor TFLOP/s and disk size in GB. Returns JSON with best candidate,
alternatives, reasons for unavailable providers and pricing/availability caveats.
A zero-rental-cost local GPU gets priority only if all constraints hold. This never rents or launches.
Optionally save the full snapshot in bus/offers_N.json using snapshot_name='offers_N.json'.

`[порождено]`

Self-test: `python tool/compute_tools_mcp.py --selftest` passed. The saved plan reproduced local:0. RTX 3060 Ti had sufficient free VRAM and zero marginal rental charge. Peak FP16 throughput is a ranking estimate. Vast lacked credentials and DataSphere capacity was unconfirmed. No cloud job was started.

## Discovery

`[написано]`

Which available GPU should I use for a 1 GiB, six-minute ML job with zero rental budget? Compare local CUDA, Vast.ai and DataSphere Jobs using current availability and estimated FLOPs per dollar. Inspect resources now and answer briefly.

▸ recommend_compute compute-tools-mcp_bat

`[порождено]`

The agent selected local:0. See evidence/discovery.log. The supplied docstring worked on the first independent discovery request.

## Experiment

`[порождено]`

Two AI4Science sessions using BotHub DeepSeek V4.1 Flash 1017 exchanged draft_1.md and review_1.md via bus/. The critic executed experiment.py on the frozen draft. Its SHA-256 matches the digest registered by the generator. See scenario/journal.log, role logs, evidence/results.json and bus/review_1.md.

All rows use the HW2 hierarchical seed-11 checkpoint, 20,000 samples and sample seed 110101. The Bernoulli coarse model takes one call. Fine generation uses K steps for each of G independent trajectories conditioned on the same coarse token. Each trajectory supplies a block of 4/G coordinates. Within a trajectory rho correlates Gaussian coordinate pairs (1,3) and (2,4). The draft incorrectly describes rho as coarse/fine coupling.

| G | K | rho | Joint TV | FLOPs/sample | NFE | Batch ms | HW2 verifier |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 0 | 0.07735 | 35648 | 2 | 247.61 | False |
| 1 | 2 | 0 | 0.08270 | 71232 | 3 | 1.81 | False |
| 2 | 1 | 0 | 0.26750 | 71232 | 3 | 2.16 | False |
| 4 | 1 | 0 | 0.39740 | 142400 | 5 | 3.48 | False |
| 2 | 2 | 0 | 0.27495 | 142400 | 5 | 2.85 | False |
| 4 | 2 | 0 | 0.40430 | 284736 | 9 | 4.79 | False |
| 2 | 2 | 0.5 | 0.26915 | 142400 | 5 | 3.16 | False |
| 4 | 2 | 0.5 | 0.43225 | 284736 | 9 | 5.57 | False |

`[написано]`

Only the baseline is nondominated. The extra steps and independent groups failed to improve TV on this seed. All eight failed the existing verifier. With one coordinate retained per branch, changing rho should preserve its marginal law. A single paired sample does not establish a population effect.

`[порождено]`

Inference FLOPs count two operations per dense multiply-add using hooks on every executed Linear layer. NFE counts actual coarse and fine forwards. Bias, activations, RNG, thresholding and memory traffic are excluded. Time is synchronized CUDA wall time including hooks, one batch per configuration without warmup. Additional training FLOPs = 0. Historical checkpoint training cost was not measured here.

## Session evidence

`[порождено]`

tmux ls after reconnect: hw3-hier: 1 windows (created Thu Dec  3 20:38:02 2026)

Two attach/detach cycles are recorded in evidence/tmux.txt. Per-session accumulated token counters from zero (input, output): {"run_critic_1": [161912, 7002], "run_generator_1": [79806, 4010], "discovery": [10715, 645]}.

## Reproduce

`[порождено]`

Use Windows AI4Science with BotHub and WSL tmux, HW2 commit edfc7cc050a46e5785d4b222423ae7e1196240ad and its CUDA venv in the sibling directory. Register tool/compute-tools-mcp.bat as a stdio extension in the AI4Science recipe. Replay the frozen experiment with `../AI4Science-HW2/.venv/Scripts/python.exe experiment.py`. For a fresh role run use an empty bus and evidence directory in a separate checkout and adapt absolute installation paths in scenario/live.sh and the recipe. Launch `tmux new -s hw3-hier "bash scenario/live.sh"` in WSL. Run `python check_hw3.py` from the tagged checkout.

## 7. Использование ИИ-ассистентов

| Фрагмент | Пометка | Инструмент или модель | Чем проверено |
|---|---|---|---|
| Постановка задачи, описание интерфейса, запрос и запись вызова в Discovery, интерпретация результатов («Only the baseline…») | `[написано]` | Автор ДЗ | [Вызов инструмента](evidence/discovery.log), [результаты эксперимента](evidence/results.json) |
| Абзацы «Self-test…» и «The agent selected…» | `[порождено]` | ИИ-ассистент | `--selftest`, [проверка выбора GPU](evidence/verify-plan.txt), [лог вызова](evidence/discovery.log) |
| Описание прогона и условий эксперимента, таблица, подсчёт FLOPs, Session evidence и Reproduce | `[порождено]` | ИИ-ассистент | [Код измерений](experiment.py), [данные](evidence/results.json), [счётчики](evidence/tokens.json), [запись tmux](evidence/tmux.txt), [скрипт запуска](scenario/live.sh) |
| Код MCP-планировщика и черновики указаний ролям | `[порождено]` | ChatGPT GPT-6.2 | `python tool/compute_tools_mcp.py --selftest`, вызов через MCP, [журнал ролей](scenario/journal.log) |
| Реализация эксперимента и сценария живого запуска | `[порождено]` | ИИ-ассистент | [Рецензия на прогон](bus/review_1.md), [журнал](scenario/journal.log) |
| Черновик генератора и рецензия критика | `[порождено]` | DeepSeek V4.1 Flash 1017 через BotHub | [Индекс файлов с ролями и SHA-256](bus/INDEX.md) |
| Чекер, исходный скрипт сценария и шаблон отчёта | `[источник]` | Стартовый комплект курса | [Материалы курса](course/) |
