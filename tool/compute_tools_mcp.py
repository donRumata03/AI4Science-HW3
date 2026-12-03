"""Read-only research compute planner. No neural model calls, renting or job submission."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:
        # CLI/selftests intentionally do not require the MCP package.
        FastMCP = None

if sys.platform == "win32":
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

class _CLIOnly:
    def tool(self):
        return lambda f: f

mcp = FastMCP("research-compute") if FastMCP else _CLIOnly()

# Dense FP16 Tensor TFLOP/s with FP32 accumulation (approximate nominal peak).
# Known variants only; do not compare Vast's ambiguous total_flops directly.
# Sources and override procedure: README.md. Unknown GPUs remain visible, unranked.
PEAK = {"RTX 3060 TI": 32.4, "RTX 3060": 25.5, "RTX 3090": 71.2,
        "RTX 3090 TI": 79.8, "RTX 3080": 44.7, "RTX 3080 TI": 59.8,
        "RTX 4090": 165.2, "RTX 4080": 97.0, "RTX 4080 SUPER": 104.4,
        "RTX 5090": 209.5, "RTX 5070": 61.8, "RTX 5060 TI": 47.4,
        "A100": 312.0, "A100 PCIE": 312.0, "A100 SXM4": 312.0,
        "A100 SXM": 312.0, "H100 SXM": 989.4, "H100 SXM5": 989.4,
        "H100 PCIE": 756.0, "H200 SXM": 989.4, "L4": 121.0,
        "T4": 65.0, "V100": 125.0, "V100 SXM2": 125.0}

# Public Russian DataSphere prices, RUB/hour incl. VAT; single-GPU configs only.
# Static tariff/catalogue snapshot, NOT real-time capacity or an account quote.
DS = {"g1.1": ("V100", 32, 336.96), "g2.1": ("A100", 80, 542.88),
      "gt4.1": ("T4", 16, 168.48), "gt4i.1": ("T4i", 24, 234.00)}


def gpu_key(name: str) -> str:
    key = re.sub(r"\s+", " ", name.upper().replace("_", " ")).strip()
    key = re.sub(r"^(NVIDIA|GEFORCE|TESLA)\s+", "", key)
    key = re.sub(r"^(GEFORCE|TESLA)\s+", "", key)
    key = re.sub(r"\b(40GB|80GB|32GB|16GB|24GB)\b", "", key)
    return re.sub(r"\s+", " ", key).strip()


def peak(name: str) -> float | None:
    overrides = json.loads(os.environ.get("COMPUTE_GPU_PEAKS_JSON", "{}"))
    value = overrides.get(gpu_key(name), PEAK.get(gpu_key(name)))
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def command(args: list[str], timeout: int = 25) -> subprocess.CompletedProcess:
    return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)


def local() -> tuple[list[dict], str]:
    # Probe the configured *local* ML interpreter, respecting CUDA_VISIBLE_DEVICES.
    # A small CUDA allocation proves more than merely seeing an nvidia-smi entry.
    script = r'''
import json
import torch
out = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        try:
            with torch.cuda.device(i):
                x = torch.empty(1, device=f"cuda:{i}")
                torch.cuda.synchronize()
                free, total = torch.cuda.mem_get_info()
                out.append({"index": i, "gpu": torch.cuda.get_device_name(i),
                            "free_gib": free/2**30, "total_gib": total/2**30})
                del x
        except Exception:
            pass
print(json.dumps(out))
'''
    try:
        p = command([os.environ.get("COMPUTE_LOCAL_PYTHON", sys.executable), "-c", script])
        if p.returncode != 0:
            return [], "CUDA probe failed (configure COMPUTE_LOCAL_PYTHON with CUDA-enabled PyTorch)"
        devices = json.loads(p.stdout)
        cost = float(os.environ.get("COMPUTE_LOCAL_USD_HOUR", "0"))
        return [dict(id=f"local:{d['index']}", backend="local", gpu=d["gpu"],
                     vram_gib=d["free_gib"], total_vram_gib=d["total_gib"],
                     usd_hour=cost, peak_tflops=peak(d["gpu"]),
                     availability="CUDA allocation succeeded on this host",
                     launch_hint=f"Run locally on CUDA device {d['index']}; no remote access implied")
                for d in devices], ("CUDA allocation succeeded" if devices else "No usable CUDA GPU on this host")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return [], "Local CUDA probe unavailable"


def vast_rows(offers: list[dict], hours: float, disk_gb: int = 40) -> list[dict]:
    rows = []
    for o in offers:
        try:
            if int(o["num_gpus"]) != 1 or o.get("rentable") is not True:
                continue
            if o.get("rented") is True or float(o.get("reliability", 0)) < .95:
                continue
            if not (o.get("verification") == "verified" or o.get("verified") is True):
                continue
            gpu = str(o["gpu_name"])
            offer_id = int(o["id"])
            duration = float(o["duration"])
            if duration < hours * 3600:
                continue
            rows.append(dict(id=f"vast:{offer_id}", backend="vast", gpu=gpu,
                             vram_gib=float(o["gpu_ram"])/1024,
                             usd_hour=float(o["dph_total"]), peak_tflops=peak(gpu),
                             availability="listed on demand; recheck before renting",
                             duration_hours=duration/3600,
                             reliability=float(o["reliability"]),
                             launch_hint=f"vastai create instance {offer_id} --image <approved-image> --disk {disk_gb} --ssh --direct"))
        except (KeyError, ValueError, TypeError):
            continue
    return rows


def vast(min_vram: float, hours: float, budget: float, disk_gb: int) -> tuple[list[dict], str]:
    key = os.environ.get("VAST_API_KEY", "")
    if not key:
        return [], "VAST_API_KEY not configured"
    # Official REST search, USD/hour includes the selected storage estimate; traffic excluded.
    query = {"limit": 100, "type": "ondemand", "verified": {"eq": True},
             "rentable": {"eq": True}, "rented": {"eq": False},
             "num_gpus": {"eq": 1}, "gpu_ram": {"gte": math.ceil(min_vram*1024)},
             "reliability": {"gte": .95}, "duration": {"gte": math.ceil(hours*3600)},
             "dph_total": {"lte": budget/hours}, "allocated_storage": disk_gb,
             "order": [["dph_total", "asc"]]}
    req = urllib.request.Request("https://console.vast.ai/api/v0/bundles/",
             data=json.dumps(query).encode(), method="POST",
             headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=25) as response:
            raw = json.load(response)
        offers = raw["offers"]
        if not isinstance(offers, list):
            raise ValueError("bad offers response")
        return vast_rows(offers, hours, disk_gb), f"Live market: {len(offers)} returned offers (up to 100 cheapest matching API filters)"
    except urllib.error.HTTPError as e:
        return [], f"Vast API HTTP {e.code}; inspect configuration/API permission"
    except (OSError, ValueError, KeyError, TypeError):
        return [], "Vast API request or response parsing failed"


def datasphere() -> tuple[list[dict], str]:
    project = os.environ.get("DATASPHERE_PROJECT_ID", "").strip()
    allowed = {s.strip() for s in os.environ.get("DATASPHERE_ALLOWED_CONFIGS", "").split(",") if s.strip()}
    if not project or not allowed:
        return [], "Set DATASPHERE_PROJECT_ID and manually confirmed DATASPHERE_ALLOWED_CONFIGS"
    try:
        fx = float(os.environ.get("COMPUTE_USD_RUB", "0"))
        if not math.isfinite(fx) or fx <= 0:
            return [], "Set positive COMPUTE_USD_RUB (RUB per USD) for a common currency"
        p = command(["datasphere", "project", "job", "list", "-p", project])
        if p.returncode:
            return [], "DataSphere Jobs list failed; check yc authentication/project permissions"
        rows = []
        for config in sorted(allowed & DS.keys()):
            gpu, ram, rub_hour = DS[config]
            rows.append(dict(id=f"datasphere:{config}", backend="datasphere", gpu=gpu,
                             vram_gib=ram, usd_hour=rub_hour/fx, rub_hour=rub_hour,
                             peak_tflops=peak(gpu),
                             availability="project list succeeded; allowed config supplied by user; quota, grant, queue and live capacity unverified",
                             launch_hint="datasphere project job execute -p <project-id> -c <job.yaml>; set cloud-instance-types to " + config))
        return rows, "Jobs list succeeded; prices are static public RUB tariffs; capacity/submit rights not guaranteed"
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return [], "DataSphere backend unavailable; check CLI/authentication and currency"


def rank(rows: list[dict], request: dict) -> list[dict]:
    hours, budget = request["hours"], request["budget_usd"]
    results = []
    for original in rows:
        row = dict(original)
        reasons = []
        p, c, v = row["peak_tflops"], row["usd_hour"], row["vram_gib"]
        if not math.isfinite(v) or v < request["min_vram_gib"]:
            reasons.append("insufficient VRAM")
        if not math.isfinite(c) or c < 0 or (c == 0 and row["backend"] != "local"):
            reasons.append("invalid price")
        elif c*hours > budget + 1e-9:
            reasons.append("over budget")
        if p is None or not math.isfinite(p) or p <= 0:
            reasons.append("unknown comparable FP16 peak")
        elif p < request["min_peak_tflops"]:
            reasons.append("insufficient theoretical peak")
        row["eligible"] = not reasons
        row["reasons"] = reasons
        row["estimated_usd"] = round(c*hours, 6) if math.isfinite(c) else None
        row["tflop_per_usd"] = round(3600*p/c, 3) if not reasons and c > 0 else None
        results.append(row)
    def order(row: dict) -> tuple:
        if not row["eligible"]:
            return (2, 0, row["id"])
        if row["usd_hour"] == 0:
            return (0, -row["peak_tflops"], row["id"])
        return (1, -row["tflop_per_usd"], row["id"])
    return sorted(results, key=order)


def build_plan(min_vram_gib: float, hours: float, budget_usd: float,
               min_peak_tflops: float, disk_gb: int) -> dict:
    if not all(math.isfinite(x) for x in (min_vram_gib,hours,budget_usd,min_peak_tflops)) or min_vram_gib < 0 or hours <= 0 or budget_usd < 0 or min_peak_tflops < 0 or disk_gb < 1:
        raise ValueError("Invalid request: finite nonnegative limits, hours and disk positive")
    request = dict(min_vram_gib=min_vram_gib, hours=hours, budget_usd=budget_usd,
                   min_peak_tflops=min_peak_tflops, disk_gb=disk_gb)
    # Query each independently; one unavailable backend cannot kill the others.
    sources, rows = {}, []
    for name, fn in (("local", local), ("vast", lambda: vast(min_vram_gib,hours,budget_usd,disk_gb)), ("datasphere", datasphere)):
        try:
            items, status = fn()
            rows.extend(items)
            sources[name] = status
        except Exception as exc:
            # Never include arbitrary error text that could disclose credentials.
            sources[name] = "Backend failed: " + type(exc).__name__
    ranked = rank(rows, request)
    return dict(observed_at=dt.datetime.now(dt.timezone.utc).isoformat(), request=request,
                sources=sources, candidates=ranked,
                selected_id=next((r["id"] for r in ranked if r["eligible"]), None),
                assumptions=["Single GPU; comparable dense FP16 tensor peak, not measured training speed",
                             "Limited returned Vast offers, not global market optimum; disk estimate included; traffic excluded",
                             "DataSphere public RUB tariffs converted with user supplied FX; grants and account limits not checked",
                             "Local zero means zero rental cost, not free electricity; availability is a point-in-time probe",
                             "Hours is a rental window, not a workload runtime prediction; no multi-GPU scheduling",
                             "Plan only: no money spent, reservation or job submitted"])


@mcp.tool()
def recommend_compute(min_vram_gib: float, hours: float, budget_usd: float,
                      min_peak_tflops: float = 0.0, disk_gb: int = 40,
                      snapshot_name: str = "") -> str:
    """Find and rank suitable GPUs for a machine learning experiment by estimated FLOPs per dollar.
    Use when deciding between this machine's CUDA GPU, live Vast.ai offers and DataSphere Jobs.
    Supply required VRAM in GiB, maximum rental duration in hours, total USD budget, optional
    minimum dense FP16 Tensor TFLOP/s and disk size in GB. Returns JSON with best candidate,
    alternatives, reasons for unavailable providers and pricing/availability caveats.
    A zero-rental-cost local GPU gets priority only if all constraints hold. This never rents or launches.
    Optionally save the full snapshot in bus/offers_N.json using snapshot_name='offers_N.json'.
    """
    plan = build_plan(min_vram_gib, hours, budget_usd, min_peak_tflops, disk_gb)
    if snapshot_name:
        if not re.fullmatch(r"offers_\d+\.json", snapshot_name):
            raise ValueError("snapshot_name must be offers_N.json")
        bus = Path.cwd()/"bus"
        bus.mkdir(exist_ok=True)
        target = bus/snapshot_name
        if bus.is_symlink() or target.is_symlink():
            raise ValueError("Symlink snapshots not supported")
        target.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        plan["snapshot_path"] = f"bus/{snapshot_name}"
    # Limit agent context; snapshot retains all examined candidates.
    plan["candidate_count"] = len(plan["candidates"])
    plan["candidates"] = plan["candidates"][:10]
    return json.dumps(plan, ensure_ascii=False, indent=2)


def verify_plan(snapshot: Path, draft: Path) -> bool:
    plan = json.loads(snapshot.read_text(encoding="utf-8"))
    # Recompute eligibility and ordering from the stored candidate data; no market re-query.
    ranked = rank(plan["candidates"], plan["request"])
    best = next((r["id"] for r in ranked if r["eligible"]), None)
    match = re.search(r"^SELECTED_ID:\s*(\S+)\s*$", draft.read_text(encoding="utf-8"), re.M)
    correct = (match is not None and match[1] == (best or "NONE") and plan["selected_id"] == best)
    print(json.dumps({"selected_correct": correct, "expected": best, "snapshot_time": plan["observed_at"],
                      "scope": "ranking on saved snapshot only; not proof of capacity or actual runtime"}, ensure_ascii=False))
    return correct


def selftest() -> None:
    req = dict(min_vram_gib=16, hours=4, budget_usd=5, min_peak_tflops=60, disk_gb=40)
    def row(id, backend, ram, cost, p):
        return dict(id=id, backend=backend, vram_gib=ram, usd_hour=cost, peak_tflops=p)
    rows = [row("local:0","local",8,0,32.4), row("vast:1","vast",24,.5,165.2),
            row("datasphere:g2.1","datasphere",80,2,312), row("vast:2","vast",24,.3,71.2),
            row("vast:3","vast",24,.1,None), row("vast:4","vast",24,.1,10)]
    ranked = rank(rows, req)
    assert ranked[0]["id"] == "vast:1"
    assert ranked[1]["id"] == "vast:2"
    assert {r["id"] for r in ranked if not r["eligible"]} == {"local:0","datasphere:g2.1","vast:3","vast:4"}
    assert ranked[0]["tflop_per_usd"] == 3600*165.2/.5
    assert rank([row("local:0","local",24,0,165.2)]+rows, req)[0]["id"] == "local:0"
    assert rank([], req) == []
    assert gpu_key("NVIDIA GeForce RTX 3060 Ti") == "RTX 3060 TI"
    sample = dict(id=1,num_gpus=1,rentable=True,rented=False,reliability=.99,verification="verified",
                  gpu_name="RTX_4090",gpu_ram=24576,dph_total=.5,duration=14401)
    assert vast_rows([sample],4)[0]["vram_gib"] == 24
    assert vast_rows([dict(sample,duration=14399),dict(sample,num_gpus=2),dict(sample,rentable=False)],4) == []
    from unittest.mock import patch
    from tempfile import TemporaryDirectory
    from contextlib import redirect_stdout
    import io
    sample_response = io.BytesIO(json.dumps({"offers": [sample]}).encode())
    with patch.dict(os.environ, {"VAST_API_KEY": "test-fixture-not-a-real-key"}, clear=True), \
         patch("urllib.request.urlopen", return_value=sample_response) as http:
        offers, status = vast(16, 4, 5, 40)
        assert len(offers) == 1 and "Live market" in status
        sent = json.loads(http.call_args.args[0].data)
        assert sent["gpu_ram"]["gte"] == 16384 and sent["allocated_storage"] == 40
    with patch.dict(os.environ, {"DATASPHERE_PROJECT_ID": "fixture", "DATASPHERE_ALLOWED_CONFIGS": "g2.1,gt4i.1", "COMPUTE_USD_RUB": "100"}, clear=True), \
         patch(__name__ + ".command", return_value=subprocess.CompletedProcess([], 0, "", "")):
        offers, _ = datasphere()
        assert len(offers) == 2 and math.isclose(offers[0]["usd_hour"],5.4288)
        assert offers[1]["peak_tflops"] is None
    with TemporaryDirectory() as tmp:
        snap, draft = Path(tmp)/"offers.json", Path(tmp)/"draft.md"
        snap.write_text(json.dumps(dict(request=req,candidates=ranked,selected_id="vast:1",observed_at="fixture")),encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            draft.write_text("SELECTED_ID: vast:1\n",encoding="utf-8")
            assert verify_plan(snap,draft)
            draft.write_text("SELECTED_ID: vast:2\n",encoding="utf-8")
            assert not verify_plan(snap,draft)
    print("Selftest passed: constraints, ranking, local preference, unknown GPU, mocked Vast/DS adapters, positive/negative verifier.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--recommend", action="store_true")
    parser.add_argument("--min-vram", type=float, default=16)
    parser.add_argument("--hours", type=float, default=4)
    parser.add_argument("--budget", type=float, default=8)
    parser.add_argument("--min-peak", type=float, default=0)
    parser.add_argument("--disk", type=int, default=40)
    parser.add_argument("--snapshot", default="")
    parser.add_argument("--verify-plan", nargs=2, metavar=("SNAPSHOT", "DRAFT"))
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.recommend:
        print(recommend_compute(args.min_vram,args.hours,args.budget,args.min_peak,args.disk,args.snapshot))
    elif args.verify_plan:
        sys.exit(0 if verify_plan(*map(Path,args.verify_plan)) else 1)
    elif FastMCP:
        mcp.run()
    else:
        sys.exit("Install mcp or use the AI4Science virtual environment.")
