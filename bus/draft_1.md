# Draft 1 вЂ” compact paired sweep (20000 samples, checkpoint seed11)

## Compute selection
- Tool: `recommend_compute(min_vram_gib=1, hours=0.1, budget_usd=0, snapshot_name=offers_1.json)`
- Observed at: 2026-12-03T17:38:20Z; snapshot saved to `bus/offers_1.json`.
- Selected: `local:0` вЂ” NVIDIA GeForce RTX 3060 Ti, 6.96 GiB free / 8.00 GiB total VRAM,
  32.4 TFLOP/s dense FP16, $0.00/h, CUDA allocation succeeded on this host.
- Unavailable providers (reported, not invented): Vast.ai вЂ” `VAST_API_KEY not configured`;
  DataSphere вЂ” `DATASPHERE_PROJECT_ID` unset and allowed configs not confirmed.
- Caveat: local zero is zero *rental* cost, not free electricity; availability is a
  point-in-time probe. No rental, reservation or job was submitted.

## Prior evidence (../AI4Science-HW2/results/hierarchy/main_table.md, first 12 lines)
Flat flow map, standard prior, three training seeds:

| K | TV mean +/- SD | Corr error | Modes at half mass | ms/20k | Accepted |
|---|---|---|---|---|---|
| 1 | 0.0789 +/- 0.0027 | 0.1136 | 1.00 | 1.80 | 0/9 |
| 2 | 0.0730 +/- 0.0036 | 0.1062 | 1.00 | 1.78 | 0/9 |
| 4 | 0.0761 +/- 0.0034 | 0.1111 | 1.00 | 2.48 | 0/9 |
| 8 | 0.0812 +/- 0.0029 | 0.1174 | 1.00 | 4.07 | 0/9 |

Takeaways used for the design:
1. K=2 is the flat optimum (lowest TV and corr error); K=4 and K=8 are worse and cost
   more wall time, so fine steps are probed only at K in {1, 2} вЂ” no K=4/8 configs.
2. No configuration was accepted (0/9) and modes at half mass stayed at 1.00, i.e. the
   flat model never splits mass. The hierarchy (one shared coarse token, factorized fine
   level) is the hypothesis under test, so group structure is the primary factor.
3. Differences are small relative to SD (~0.003), so every comparison is *paired*:
   same checkpoint (seed11), same 20000 samples, only one factor changed at a time.

## Configuration space
Triples `[groups, k, rho]`:
- `groups = 1` вЂ” joint fine level (single factorized block);
- `groups = 2` вЂ” two pairs of coordinates;
- `groups = 4` вЂ” four conditionally independent coordinates;
- `k` вЂ” fine-level steps (coarse level always 1 token, shared by all groups);
- `rho` вЂ” coarse/fine coupling coefficient (0 = no extra coupling, 0.5 = moderate).

## Proposed sweep (8 configurations, cap respected)
1. `[1,1,0]` вЂ” baseline, matches the HW2 flat K=1 reference point.
2. `[1,2,0]` вЂ” paired fine-step test vs 1 (expect the HW2 K=2 gain, TV ~0.073).
3. `[2,1,0]` вЂ” group size 2 at baseline steps.
4. `[4,1,0]` вЂ” group size 4 at baseline steps (max conditional independence).
5. `[2,2,0]` вЂ” paired fine-step test within pairs vs 3.
6. `[4,2,0]` вЂ” paired fine-step test within 4 groups vs 4.
7. `[2,2,0.5]` вЂ” paired rho test vs 5 (isolates coupling at groups=2, k=2).
8. `[4,2,0.5]` вЂ” paired rho test vs 6 (isolates coupling at groups=4, k=2).

Coverage: baseline + all three group sizes (1, 2, 4) + fine-step pairs (1->2 at each
group size) + rho pairs (0 vs 0.5 at k=2 for groups 2 and 4). 8 <= 8.

## Success criteria
- Primary: TV mean over 20000 samples below the HW2 flat K=2 value 0.0730.
- Secondary: corr error below 0.1062 and modes at half mass > 1.00 (mass splitting).
- Report mean/SD over training seeds; do not claim a win from a single seed.

## Status
Plan only. No experiment was executed; no paid action was taken.

SELECTED_ID: local:0
CONFIG: [[1,1,0],[1,2,0],[2,1,0],[4,1,0],[2,2,0],[4,2,0],[2,2,0.5],[4,2,0.5]]