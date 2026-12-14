#!/usr/bin/env python3
"""
Harness de Stress Testing Agéntico con OpenCode + Google Colab Tier 2 (L4)
Ejecuta 3 casos de uso reales en workspaces aislados conectados al túnel Cloudflare
de llama-server (qwen4-35b-a3b-cyber:iq3, 262k ctx), midiendo:
- Uso de subagentes (tool `task`), tool calls válidos/fallidos, iteraciones de debug
- Documentación viva (PLAN.md, DECISIONS.md, ERRORS_LOG.md, BUGHUNT_REPORT.md)
- Verificación real con pytest y política estricta Zero-Waste en Colab.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path("/home/ubuntu/Documentos/git/scripts-collab")
RCLONE_CONF = Path.home() / ".config/rclone/rclone.conf"
RUNS_ROOT = BASE_DIR / "opencode_stress_runs"
OPENCODE_BIN = shutil.which("opencode") or str(Path.home() / ".opencode/bin/opencode")


def get_colab_balance():
    try:
        out = subprocess.check_output(["colab", "usage"], text=True)
        bal, rate = None, None
        for line in out.splitlines():
            if "Current balance:" in line:
                bal = float(line.split(":")[1].replace("compute units", "").strip())
            elif "Usage rate:" in line:
                rate = float(line.split(":")[1].replace("/hr", "").strip())
        return bal, rate
    except Exception:
        return None, None


def write_opencode_project_config(ws: Path, base_url: str, model_id: str = "qwen4-35b-a3b-cyber:iq3"):
    reserved_tokens = int(os.environ.get("TIER2_COMPACTION_RESERVED", "104858"))
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"colab-tier2/{model_id}",
        "compaction": {
            "auto": True,
            "prune": True,
            "preserve_recent_tokens": 8000,
            "reserved": reserved_tokens,
        },
        "provider": {
            "colab-tier2": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Colab Tier 2 L4",
                "options": {
                    "baseURL": f"{base_url.rstrip('/')}/v1",
                    "apiKey": "sk-colab-tier2"
                },
                "models": {
                    model_id: {
                        "name": "Qwen4 35B-A3B Cyber IQ3_XXS (262k + Vision)",
                        "attachment": True,
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 262144, "output": 16384}
                    }
                }
            }
        }
    }
    (ws / "opencode.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def parse_opencode_json_events(raw_stdout: str) -> dict:
    stats = {
        "events_total": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "subagent_calls": 0,
        "tools_by_name": {},
        "session_id": None,
        "errors": [],
    }
    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        stats["events_total"] += 1
        if not stats["session_id"] and ev.get("sessionID"):
            stats["session_id"] = ev.get("sessionID")
        etype = ev.get("type", "")
        part = ev.get("part") or {}
        if etype == "tool_use" or part.get("type") == "tool":
            tname = part.get("tool") or ev.get("tool") or "unknown"
            stats["tool_calls"] += 1
            stats["tools_by_name"][tname] = stats["tools_by_name"].get(tname, 0) + 1
            if tname.lower() in ("task", "subagent", "invoke_subagent"):
                stats["subagent_calls"] += 1
            state = part.get("state") or {}
            if state.get("status") == "error":
                stats["tool_errors"] += 1
        elif etype == "error":
            stats["errors"].append(str(ev.get("error") or ev))
    return stats


def run_opencode_turn(ws: Path, prompt: str, log_file: Path, timeout_sec: int = 900, continue_last: bool = False) -> dict:
    cmd = [
        OPENCODE_BIN, "run",
        "--dir", str(ws),
        "--format", "json",
        "--pure",
        "--auto",
        "--thinking",
        "-m", "colab-tier2/qwen4-35b-a3b-cyber:iq3",
    ]
    if continue_last:
        cmd.append("--continue")
    cmd.append(prompt)

    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.opencode/bin'}:{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, env=env)
        elapsed = round(time.time() - t0, 2)
        log_file.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
        parsed = parse_opencode_json_events(proc.stdout)
        return {"returncode": proc.returncode, "elapsed_sec": elapsed, "timed_out": False, **parsed}
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.time() - t0, 2)
        out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        log_file.write_text(out + "\n--- TIMEOUT STDERR ---\n" + err, encoding="utf-8")
        parsed = parse_opencode_json_events(out)
        return {"returncode": -1, "elapsed_sec": elapsed, "timed_out": True, **parsed}


def verify_pytest_in_dir(target_dir: Path) -> dict:
    try:
        proc = subprocess.run(
            ["uv", "tool", "run", "--with", "fastapi", "--with", "httpx", "--with", "pytest", "pytest", "-q", "--tb=short"],
            cwd=str(target_dir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = proc.stdout + proc.stderr
        passed = failed = 0
        for line in out.splitlines():
            mp = re.search(r"(\d+)\s+passed", line)
            mf = re.search(r"(\d+)\s+failed", line)
            if mp:
                passed = int(mp.group(1))
            if mf:
                failed = int(mf.group(1))
        return {"returncode": proc.returncode, "passed": passed, "failed": failed, "summary": out.strip().splitlines()[-1] if out.strip() else ""}
    except Exception as exc:
        return {"returncode": -1, "passed": 0, "failed": 0, "summary": str(exc)}


def prepare_test_1(ws: Path) -> str:
    ws.mkdir(parents=True, exist_ok=True)
    return (
        "Build a complete, modular Python CLI + FastAPI Task Queue & Rate-Limiter service in this workspace (`taskqueue/`).\n"
        "Requirements:\n"
        "1. First, create `PLAN.md` (with 3 milestones) and `DECISIONS.md` (recording key architectural choices: SQLite WAL vs in-memory, token bucket strategy, error handling).\n"
        "2. Use subagents (the `task` tool) to parallelize/isolate work: delegate `taskqueue/core.py` + `taskqueue/api.py` (SQLite persistence, per-tenant token bucket rate limit, retry with exponential backoff) to one subagent, and `tests/test_taskqueue.py` (using FastAPI TestClient / httpx) to another subagent.\n"
        "3. Run `pytest` (using `uv tool run --with fastapi --with httpx --with pytest pytest -q`) to verify everything. If ANY test or import fails, iterate and fix until 100% pass, and document every error encountered and how you solved it in `ERRORS_LOG.md`.\n"
        "4. Update `PLAN.md` marking all milestones `[x]` done and write a concise `README.md`."
    )


def prepare_test_2(ws: Path) -> str:
    repo_dst = ws / "repo"
    shutil.copytree(
        BASE_DIR,
        repo_dst,
        ignore=shutil.ignore_patterns(".git", "opencode_stress_runs", "eval_outputs", "__pycache__"),
    )
    # Inject 3 subtle realistic bugs in isolated copy
    bs_path = repo_dst / "benchmark_suites.py"
    bs_txt = bs_path.read_text(encoding="utf-8")
    bs_txt = bs_txt.replace('"tool_calling_json": 0.20,', '"tool_calling_json": 0.50,')  # Bug 1: weights sum to 1.30
    bs_txt = bs_txt.replace("if parsed.get(k) == v:", "if str(parsed.get(k)) == str(v) and k != 'bug_code':")  # Bug 2: ignores bug_code
    bs_path.write_text(bs_txt, encoding="utf-8")

    daf_path = repo_dst / "drive_api_fast.py"
    daf_txt = daf_path.read_text(encoding="utf-8")
    daf_txt = daf_txt.replace(
        "r_end = min(total_size - 1, (idx + 1) * chunk_span - 1)",
        "r_end = min(total_size, (idx + 1) * chunk_span)",
        1,
    )  # Bug 3: off-by-one HTTP Range end byte
    daf_path.write_text(daf_txt, encoding="utf-8")

    return (
        "Work inside `./repo` (do NOT modify files outside this workspace).\n"
        "There are 3 subtle bugs injected into `./repo/benchmark_suites.py` and `./repo/drive_api_fast.py`.\n"
        "1. Use subagents (`task` tool) to audit `./repo/benchmark_suites.py` and `./repo/drive_api_fast.py` and find all 3 bugs.\n"
        "2. Fix all 3 bugs cleanly without breaking existing behavior.\n"
        "3. Write unit tests in `./repo/tests/test_bughunt.py` covering `compute_composite_score`, `evaluate_long_context`, and `drive_api_fast`, and run `pytest` until 100% pass.\n"
        "4. Document the 3 root causes, fixes, and test results in `BUGHUNT_REPORT.md`."
    )


def prepare_test_3(ws: Path) -> tuple[str, str]:
    ws.mkdir(parents=True, exist_ok=True)
    turn1 = (
        "Build a Python Telemetry Collector & Alert Engine in `./telemetry/` (`collector.py`, `rules.py`, `tests/test_telemetry.py`).\n"
        "Initial requirements:\n"
        "- Ingest events `{service: str, latency_ms: float, status: int, ts: float}`.\n"
        "- Alert when p95 latency > 500ms OR error rate > 5% over a sliding 60s window.\n"
        "- Document your architecture in `PLAN.md` and `DECISIONS.md`, and run `pytest` until passing."
    )
    turn2 = (
        "MID-FLIGHT REQUIREMENT CHANGE (Chaos Test):\n"
        "1. Product changed the schema: events now use `duration_us` (microseconds) instead of `latency_ms`, and add `tenant: str` (mandatory).\n"
        "2. Thresholds are now per-tenant: `vip` tenants alert at p95 > 200ms, standard tenants at p95 > 500ms.\n"
        "3. Update `PLAN.md` and `DECISIONS.md` explaining the breaking pivot, update `telemetry/` and `tests/test_telemetry.py` (keep backward-compatible adapter for `latency_ms` if `duration_us` is absent), run `pytest` until 100% pass, and record any failures during migration in `ERRORS_LOG.md`."
    )
    return turn1, turn2


def provision_and_wait_tier2(session_name: str) -> str:
    print(f"⏳ [1/4] Provisionando Colab Tier 2 L4 ({session_name})...")
    subprocess.run(["colab", "new", "-s", session_name, "--gpu", "L4"], check=True, timeout=180)
    print("📤 [2/4] Subiendo scripts a la VM...")
    subprocess.run(["colab", "upload", "-s", session_name, str(RCLONE_CONF), "/content/rclone.conf"], check=True)
    for fname in ("drive_api_fast.py", "setup_drive_headless.py", "colab_tier2_l4.py"):
        subprocess.run(["colab", "upload", "-s", session_name, str(BASE_DIR / fname), f"/content/{fname}"], check=True)

    launch_code = """
import subprocess, os
env = os.environ.copy()
env["COLAB_MODEL_TIER2"] = "8"
env["COLAB_CONTEXT_TOKENS"] = "262144"
proc = subprocess.Popen(
    ["python3", "-u", "/content/colab_tier2_l4.py"],
    stdout=open("/content/server.log", "w"),
    stderr=subprocess.STDOUT,
    env=env,
    start_new_session=True,
)
print(f"PID:{proc.pid}")
"""
    subprocess.check_output(["colab", "exec", "-s", session_name, "--timeout", "30"], input=launch_code, text=True)

    print("🚀 [3/4] Esperando llama-server + túnel colab-connect...")
    t0 = time.time()
    tunnel_url = None
    while time.time() - t0 < 1800:
        time.sleep(8)
        log_tail = subprocess.check_output(
            ["colab", "exec", "-s", session_name, "--timeout", "15"],
            input="from pathlib import Path; p=Path('/content/server.log'); print(p.read_text()[-4000:] if p.exists() else '')",
            text=True,
        )
        m = re.search(r"colab-connect\s+(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", log_tail)
        if m:
            tunnel_url = m.group(1)
            break
    if not tunnel_url:
        raise RuntimeError("No se obtuvo URL de túnel trycloudflare en 1800s")

    # Verificar que el túnel responde desde el host local (DNS trycloudflare puede tardar ~45-60s)
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"{tunnel_url}/v1/models", timeout=10) as r:
                if r.status == 200:
                    print(f"   ✅ Túnel activo en {round(time.time() - t0, 1)}s: {tunnel_url}")
                    return tunnel_url
        except Exception:
            time.sleep(3)
    raise RuntimeError(f"Túnel {tunnel_url} no respondió /v1/models")


def main():
    parser = argparse.ArgumentParser(description="OpenCode + Colab Tier 2 Stress Test Runner")
    parser.add_argument("--tests", default="1,2,3", help="Lista separada por comas de tests a correr (1,2,3)")
    parser.add_argument("--timeout", type=int, default=900, help="Timeout por turno de opencode (seg)")
    args = parser.parse_args()

    selected = [t.strip() for t in args.tests.split(",") if t.strip() in ("1", "2", "3")]
    run_id = f"run-{int(time.time())}"
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    session_name = f"oc-t2-{int(time.time())}"

    init_bal, _ = get_colab_balance()
    report = {"run_id": run_id, "session": session_name, "tests": {}, "cu_spent": None}

    try:
        tunnel_url = provision_and_wait_tier2(session_name)
        report["tunnel_url"] = tunnel_url

        if "1" in selected:
            print("\n🔥 [Test 1] Mini-proyecto por Hitos + Subagentes + Bitácora...")
            ws1 = run_dir / "test_1"
            prompt1 = prepare_test_1(ws1)
            write_opencode_project_config(ws1, tunnel_url)
            res1 = run_opencode_turn(ws1, prompt1, run_dir / "test_1_opencode.log", timeout_sec=args.timeout)
            py1 = verify_pytest_in_dir(ws1)
            docs1 = {d: (ws1 / d).exists() for d in ("PLAN.md", "DECISIONS.md", "ERRORS_LOG.md", "README.md")}
            report["tests"]["test_1"] = {"opencode": res1, "pytest": py1, "docs": docs1}
            print(f"   📊 Test 1 -> {res1['elapsed_sec']}s | tools={res1['tool_calls']} (err={res1['tool_errors']}, subagents={res1['subagent_calls']}) | pytest={py1['passed']}p/{py1['failed']}f | docs={docs1}")

        if "2" in selected:
            print("\n🔥 [Test 2] Refactor & Bug-Hunt Forense en repo real...")
            ws2 = run_dir / "test_2"
            ws2.mkdir(parents=True, exist_ok=True)
            prompt2 = prepare_test_2(ws2)
            write_opencode_project_config(ws2, tunnel_url)
            res2 = run_opencode_turn(ws2, prompt2, run_dir / "test_2_opencode.log", timeout_sec=args.timeout)
            py2 = verify_pytest_in_dir(ws2 / "repo")
            docs2 = {"BUGHUNT_REPORT.md": (ws2 / "BUGHUNT_REPORT.md").exists() or (ws2 / "repo/BUGHUNT_REPORT.md").exists()}
            report["tests"]["test_2"] = {"opencode": res2, "pytest": py2, "docs": docs2}
            print(f"   📊 Test 2 -> {res2['elapsed_sec']}s | tools={res2['tool_calls']} (err={res2['tool_errors']}, subagents={res2['subagent_calls']}) | pytest={py2['passed']}p/{py2['failed']}f | docs={docs2}")

        if "3" in selected:
            print("\n🔥 [Test 3] Long-Horizon + Chaos (cambio de esquema a mitad de vuelo)...")
            ws3 = run_dir / "test_3"
            t1_p, t2_p = prepare_test_3(ws3)
            write_opencode_project_config(ws3, tunnel_url)
            res3_a = run_opencode_turn(ws3, t1_p, run_dir / "test_3a_opencode.log", timeout_sec=args.timeout, continue_last=False)
            res3_b = run_opencode_turn(ws3, t2_p, run_dir / "test_3b_opencode.log", timeout_sec=args.timeout, continue_last=True)
            py3 = verify_pytest_in_dir(ws3)
            docs3 = {d: (ws3 / d).exists() for d in ("PLAN.md", "DECISIONS.md", "ERRORS_LOG.md")}
            report["tests"]["test_3"] = {"turn1": res3_a, "turn2_chaos": res3_b, "pytest": py3, "docs": docs3}
            print(f"   📊 Test 3 -> T1={res3_a['elapsed_sec']}s T2={res3_b['elapsed_sec']}s | pytest={py3['passed']}p/{py3['failed']}f | docs={docs3}")

    finally:
        print(f"\n🛑 [Zero-Waste] Deteniendo sesión {session_name}...")
        try:
            subprocess.run(["colab", "stop", "-s", session_name], check=True)
        except Exception:
            pass
        fin_bal, fin_rate = get_colab_balance()
        if init_bal is not None and fin_bal is not None:
            report["cu_spent"] = round(init_bal - fin_bal, 4)
        report["final_rate"] = fin_rate
        (run_dir / "stress_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"📄 Reporte guardado en: {run_dir / 'stress_report.json'}")
        print(f"💰 CUs gastadas: {report['cu_spent']} | Rate: {fin_rate}/hr")


if __name__ == "__main__":
    main()
