# Research Compute MCP
Goal: reusable, read-only compute selection for ML research, connected to the course AI4Science/Goose agent. No LLM is used inside the MCP tool. The generator and critic use the course agent; actual evidence is recorded, never fabricated.
- Keep the MVP small; one GPU per candidate and no SSH orchestration, auto-rental or job submission. Do not send unpublished research code or secrets to providers.
- Run `python tool/compute_tools_mcp.py --selftest` before live use. The CLI/MCP uses the same planner. Preserve the course checker.
- Missing credentials, local CUDA, quotas or unknown hardware specs are reported explicitly. Do not invent offers or availability. Recheck offers before any paid action outside the assignment.
- `scenario/` and `bus/` contain real run evidence; critic must not modify the generator's draft. Report actual model and provenance, and only tag hw3 after report and real evidence exist. Never publish without explicit user approval.
