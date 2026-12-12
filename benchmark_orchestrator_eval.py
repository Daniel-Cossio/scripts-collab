#!/usr/bin/env python3
"""
Framework de Orquestación y Evaluación Comparativa Multi-Tier en Google Colab
Mide empíricamente:
- Tiempos de provisión, carga a VRAM desde Drive (5 TB)
- Latencia de respuesta, TTFT, Throughput (tokens/segundo)
- Consumo de ventanas de contexto (Prompt / Completion tokens)
- Consumo real de Compute Units (CUs)
- Calidad técnica objetiva: Análisis AST, ejecución de pytest sobre código generado
- Cierre forzoso de instancias bajo política Zero-Waste
"""

import os
import sys
import time
import json
import ast
import subprocess
import argparse
from pathlib import Path

import benchmark_suites

BASE_DIR = Path("/home/ubuntu/Documentos/git/scripts-collab")
OUTPUT_DIR = BASE_DIR / "eval_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RCLONE_CONF = Path.home() / ".config/rclone/rclone.conf"
RESULTS_FILE = BASE_DIR / "benchmark_comparison_results.json"

TASK_PROMPT = """Implement an asynchronous Token Bucket rate limiter in Python.

Requirements:
1. Define class `AsyncTokenBucket`:
   - `__init__(self, capacity: float, refill_rate: float)`: capacity is max tokens, refill_rate is tokens added per second.
   - `async def acquire(self, tokens: float = 1.0) -> bool`: Consumes tokens immediately if available and returns True. If not enough tokens, returns False without waiting.
   - `async def wait_for_tokens(self, tokens: float = 1.0, timeout: float = None) -> bool`: Waits asynchronously until enough tokens are available to consume, then consumes them and returns True. If timeout expires before tokens are available, returns False.
   - Ensure coroutine-safety using `asyncio.Lock`.
2. Write a unit test suite using `pytest` and `pytest-asyncio` testing:
   - Immediate acquire succeeds when tokens available.
   - Immediate acquire fails when tokens exhausted.
   - Tokens refill correctly over time.
   - `wait_for_tokens` successfully waits and acquires when refilled.
   - `wait_for_tokens` returns False on timeout.
   - Concurrent tasks acquiring tokens safely.

Provide clean, modular, typed Python code with all tests included. Output executable python code inside ```python blocks."""

TIERS_CONFIG = {
    "1": {
        "name": "tier1-t4",
        "accelerator": "T4",
        "high_mem": False,
        "script": "colab_tier1_t4.py",
        "model_alias": "deepseek-v4-qwen3.5:9b",
        "context_tokens": "131072",
        "cost_hr": 1.15
    },
    "2": {
        "name": "tier2-l4",
        "accelerator": "L4",
        "high_mem": False,
        "script": "colab_tier2_l4.py",
        "model_alias": "qwen3.6-35b-a3b:uncensored",
        "context_tokens": "131072",
        "cost_hr": 1.94
    },
    "3": {
        "name": "tier3-a100-40gb",
        "accelerator": "A100",
        "high_mem": False,
        "script": "colab_tier3_a100.py",
        "model_alias": "kimi-linear-48b-a3b:uncensored",
        "context_tokens": "131072",  # Ajustado para carga balanceada en 40GB
        "cost_hr": 6.73
    },
    "4": {
        "name": "tier4-a100-80gb",
        "accelerator": "A100",
        "high_mem": True,
        "script": "colab_tier4_a100_80gb.py",
        "model_alias": "qwen3.6-opus:apex",
        "context_tokens": "262144",
        "cost_hr": 8.88
    }
}

def get_colab_balance():
    try:
        out = subprocess.check_output(["colab", "usage"], text=True)
        balance, rate = None, None
        for line in out.splitlines():
            if "Current balance:" in line:
                balance = float(line.split(":")[1].replace("compute units", "").strip())
            elif "Usage rate:" in line:
                rate = float(line.split(":")[1].replace("/hr", "").strip())
        return balance, rate
    except Exception:
        return None, None

def _invoke_llama_chat(session_name: str, payload_data: dict, local_resp_file: Path, timeout_sec: int = 600) -> dict:
    """Envía un request /v1/chat/completions dentro de la VM Colab y descarga el JSON completo."""
    payload_json_str = json.dumps(payload_data)
    exec_code = f"""
import urllib.request, json, time

data = {repr(payload_json_str)}.encode("utf-8")
req = urllib.request.Request("http://localhost:8899/v1/chat/completions", data=data, headers={{"Content-Type": "application/json"}})

t0 = time.time()
with urllib.request.urlopen(req, timeout={timeout_sec}) as resp:
    res = json.loads(resp.read().decode("utf-8"))
t_total = time.time() - t0

res["__client_timing"] = {{"total_sec": t_total}}
with open("/content/response.json", "w", encoding="utf-8") as f:
    json.dump(res, f)

print(json.dumps({{
    "total_sec": t_total,
    "usage": res.get("usage", {{}}),
    "finish_reason": res["choices"][0].get("finish_reason", "")
}}))
"""
    subprocess.check_output(
        ["colab", "exec", "-s", session_name, "--timeout", str(timeout_sec + 60)],
        input=exec_code,
        text=True,
    )
    local_resp_file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["colab", "download", "-s", session_name, "/content/response.json", str(local_resp_file)], check=True)
    with open(local_resp_file, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_code_quality(output_text: str, tier_id: str) -> dict:
    """Extrae código python, valida AST y ejecuta pytest sobre las pruebas generadas."""
    eval_res = {
        "ast_valid": False,
        "lines_of_code": 0,
        "tests_collected": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "has_lock": False,
        "has_acquire": False,
        "has_wait": False,
        "all_tests_pass": False,
        "error": None
    }
    
    # Extraer bloques de python
    code_blocks = []
    in_block = False
    current_block = []
    for line in output_text.splitlines():
        if line.strip().startswith("```python"):
            in_block = True
            current_block = []
            continue
        elif in_block and line.strip().startswith("```"):
            in_block = False
            code_blocks.append("\n".join(current_block))
            current_block = []
            continue
        if in_block:
            current_block.append(line)

    if in_block and current_block:
        code_blocks.append("\n".join(current_block))

    if not code_blocks:
        clean_lines = []
        for line in output_text.splitlines():
            if line.strip().startswith("```"):
                continue
            clean_lines.append(line)
        code_to_eval = "\n".join(clean_lines)
    else:
        code_to_eval = "\n\n".join(code_blocks)

    lines = code_to_eval.splitlines()
    eval_res["lines_of_code"] = len(lines)
    eval_res["has_lock"] = "asyncio.Lock" in code_to_eval or "Lock(" in code_to_eval
    eval_res["has_acquire"] = "def acquire" in code_to_eval
    eval_res["has_wait"] = "def wait_for_tokens" in code_to_eval

    # Validar AST (si fue truncado al final, retroceder hasta que compile válidamente)
    ast_valid = False
    parsed_code = code_to_eval
    for i in range(len(lines), 0, -1):
        candidate = "\n".join(lines[:i])
        try:
            ast.parse(candidate)
            ast_valid = True
            parsed_code = candidate
            break
        except SyntaxError:
            pass

    eval_res["ast_valid"] = ast_valid
    if not ast_valid:
        eval_res["error"] = "SyntaxError: No valid Python AST could be formed"
        return eval_res

    code_to_eval = parsed_code

    # Guardar archivo para pytest
    test_file = OUTPUT_DIR / f"test_tier_{tier_id}.py"
    with open(test_file, "w", encoding="utf-8") as f:
        f.write(code_to_eval)

    # Ejecutar pytest con uv
    try:
        cmd = [
            "uv", "tool", "run", "--with", "pytest-asyncio", "--with", "pytest-mock",
            "pytest", str(test_file),
            "-o", "asyncio_mode=auto",
            "-q", "--tb=short"
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        pytest_out = proc.stdout + proc.stderr
        
        # Parsear salida de pytest
        for line in pytest_out.splitlines():
            if "passed" in line or "failed" in line or "error" in line:
                import re
                p_match = re.search(r"(\d+)\s+passed", line)
                f_match = re.search(r"(\d+)\s+failed", line)
                if p_match:
                    eval_res["tests_passed"] = int(p_match.group(1))
                if f_match:
                    eval_res["tests_failed"] = int(f_match.group(1))
        
        eval_res["tests_collected"] = eval_res["tests_passed"] + eval_res["tests_failed"]
        if eval_res["tests_collected"] > 0 and eval_res["tests_failed"] == 0:
            eval_res["all_tests_pass"] = True
        eval_res["pytest_output_summary"] = pytest_out.strip().splitlines()[-1] if pytest_out.strip() else ""
    except subprocess.TimeoutExpired:
        eval_res["error"] = "TimeoutExpired: Pytest took >20s (probable deadlock/infinite sleep in generated coroutine)"
        eval_res["pytest_output_summary"] = "TIMEOUT / DEADLOCK DETECTED"
    except Exception as e:
        eval_res["error"] = f"Pytest execution error: {e}"

    return eval_res

def run_single_tier_benchmark(tier_id: str) -> dict:
    tier_info = TIERS_CONFIG[str(tier_id)]
    session_name = f"eval-t{tier_id}-{int(time.time())}"
    accelerator = tier_info["accelerator"]
    high_mem = tier_info["high_mem"]
    script_name = tier_info["script"]

    model_alias = tier_info["model_alias"]
    if str(tier_id) == "1":
        t1_opt = os.environ.get("COLAB_MODEL_TIER1")
        if t1_opt == "4":
            model_alias = "gemma4-coder:12b"
        elif t1_opt == "5":
            model_alias = "qwen3.8-27b:iq2"
        elif t1_opt == "6":
            model_alias = "qwen4-35b-a3b-uncensored:iq2"
    elif str(tier_id) == "2":
        t2_opt = os.environ.get("COLAB_MODEL_TIER2")
        if t2_opt == "5":
            model_alias = "gemma4-abliterated:31b"
        elif t2_opt == "6":
            model_alias = "qwen3.8-27b:q4"
        elif t2_opt == "7":
            model_alias = "qwen4-35b-a3b:iq3"
        elif t2_opt == "8":
            model_alias = "qwen4-35b-a3b-cyber:iq3"
    elif str(tier_id) == "3":
        t3_opt = os.environ.get("COLAB_MODEL_TIER3")
        if t3_opt == "2":
            model_alias = "qwen3.6-opus:apex"
        elif t3_opt == "3":
            model_alias = "llama-3.3-70b:uncensored"
        elif t3_opt == "4":
            model_alias = "deepseek-r1-70b:uncensored"
        elif t3_opt == "5":
            model_alias = "qwen4-35b-a3b-abliterated:q4xl"

    print("\n" + "=" * 80)
    print(f"🔬 INICIANDO EVALUACIÓN MULTI-TIER: Tier {tier_id} ({tier_info['name']})")
    print(f"   Acelerador: {accelerator} | High-Mem: {high_mem} | Modelo: {model_alias}")
    print("=" * 80)

    initial_balance, _ = get_colab_balance()
    t_start = time.time()

    result = {
        "tier_id": tier_id,
        "name": tier_info["name"],
        "accelerator": accelerator,
        "high_mem": high_mem,
        "model": model_alias,
        "cost_hr": tier_info["cost_hr"],
        "status": "INITIALIZING",
        "metrics": {},
        "quality": {},
        "timestamps": {"start": t_start}
    }

    attach_session = os.environ.get("BENCH_ATTACH_SESSION", "").strip()
    if attach_session:
        session_name = attach_session

    try:
        if attach_session:
            print(f"🔗 Re-enganchando sesión activa '{session_name}'...")
            t_provision = float(os.environ.get("BENCH_T_PROVISION", "0"))
            result["metrics"]["t_provision_sec"] = round(t_provision, 2)
            gpu_info = subprocess.check_output(
                ["colab", "exec", "-s", session_name, "--timeout", "30"],
                input="import subprocess; print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip())",
                text=True,
                timeout=45
            ).strip()
            result["metrics"]["gpu_hardware"] = gpu_info
            print(f"   🎮 GPU Real: {gpu_info}")
            t_load_start = float(os.environ.get("BENCH_T_LOAD_START", str(time.time())))
            orig_bal = os.environ.get("BENCH_ORIG_BALANCE")
            if orig_bal:
                initial_balance = float(orig_bal)
            ctx_env = os.environ.get("COLAB_CONTEXT_TOKENS")
            if ctx_env:
                result["metrics"]["context_tokens"] = int(ctx_env)
        else:
            # 1. Provisión de la VM
            t0 = time.time()
            new_cmd = ["colab", "new", "-s", session_name, "--gpu", accelerator]
            if high_mem:
                new_cmd.append("--high-mem")
            print(f"⏳ [1/6] Provisionando VM con {' '.join(new_cmd)}...")
            try:
                colab_env = os.environ.copy()
                colab_env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
                colab_env["COLAB_CLI_RETRY_BACKOFF"] = "5"
                subprocess.run(new_cmd, check=True, env=colab_env, timeout=180)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print(f"⚠️ Acelerador {accelerator} no disponible actualmente en el pool: {e}")
                result["status"] = "UNAVAILABLE"
                result["error"] = f"GPU pool exhausted for {accelerator}: {e}"
                return result
                
            t_provision = time.time() - t0
            result["metrics"]["t_provision_sec"] = round(t_provision, 2)
            print(f"   ✅ VM Provisionada en {t_provision:.2f}s")

            # 2. Consultar GPU Real y Memoria RAM/Disco inicial
            print("🔍 [2/6] Verificando GPU y RAM en la VM...")
            hw_info = subprocess.check_output(
                ["colab", "exec", "-s", session_name, "--timeout", "30"],
                input=(
                    "import subprocess\n"
                    "print('GPU:' + subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip())\n"
                    "print('FREE_H:\\n' + subprocess.check_output(['free', '-h'], text=True).strip())\n"
                    "print('NVIDIA_SMI:\\n' + subprocess.check_output(['nvidia-smi'], text=True).strip())\n"
                ),
                text=True
            ).strip()
            gpu_info = ""
            for hline in hw_info.splitlines():
                if hline.startswith("GPU:"):
                    gpu_info = hline.split(":", 1)[1].strip()
            result["metrics"]["gpu_hardware"] = gpu_info
            result["metrics"]["vm_hw_before_load"] = hw_info
            print(f"   🎮 GPU Real: {gpu_info}")
            print(hw_info)

            # 3. Subir scripts a la VM
            print("📤 [3/6] Transfiriendo rclone.conf, drive_api_fast.py y scripts a la VM...")
            subprocess.run(["colab", "upload", "-s", session_name, str(RCLONE_CONF), "/content/rclone.conf"], check=True)
            subprocess.run(["colab", "upload", "-s", session_name, str(BASE_DIR / "drive_api_fast.py"), "/content/drive_api_fast.py"], check=True)
            subprocess.run(["colab", "upload", "-s", session_name, str(BASE_DIR / "setup_drive_headless.py"), "/content/setup_drive_headless.py"], check=True)
            subprocess.run(["colab", "upload", "-s", session_name, str(BASE_DIR / script_name), f"/content/{script_name}"], check=True)

            # 4. Lanzar llama-server en background dentro de la VM
            print(f"🚀 [4/6] Iniciando {script_name} y cargando modelo desde Drive...")
            t_load_start = time.time()
            tier1_val = os.environ.get("COLAB_MODEL_TIER1", "")
            tier2_val = os.environ.get("COLAB_MODEL_TIER2", "")
            tier3_val = os.environ.get("COLAB_MODEL_TIER3", "")
            tier4_val = os.environ.get("COLAB_MODEL_TIER4", "")
            ctx_tokens = tier_info['context_tokens']
            if str(tier_id) == "1" and tier1_val == "5":
                ctx_tokens = "65536"
            elif str(tier_id) == "1" and tier1_val == "6":
                ctx_tokens = os.environ.get("COLAB_CONTEXT_TOKENS", "131072")
            elif str(tier_id) == "2" and tier2_val in ("5", "6", "7"):
                ctx_tokens = "32768"
            elif str(tier_id) == "2" and tier2_val == "8":
                ctx_tokens = os.environ.get("COLAB_CONTEXT_TOKENS", "262144")
            elif str(tier_id) == "3" and tier3_val == "5":
                ctx_tokens = os.environ.get("COLAB_CONTEXT_TOKENS", "524288")
            elif str(tier_id) == "3" and tier3_val in ("3", "4"):
                ctx_tokens = os.environ.get("COLAB_CONTEXT_TOKENS", "65536")
            elif str(tier_id) == "4" and tier4_val == "5":
                ctx_tokens = os.environ.get("COLAB_CONTEXT_TOKENS", "524288")
            extra_llama_args = os.environ.get("COLAB_LLAMA_EXTRA_ARGS", "")
            launch_code = f"""
import subprocess, os
env = os.environ.copy()
env["COLAB_CONTEXT_TOKENS"] = "{ctx_tokens}"
if "{tier1_val}":
    env["COLAB_MODEL_TIER1"] = "{tier1_val}"
if "{tier2_val}":
    env["COLAB_MODEL_TIER2"] = "{tier2_val}"
if "{tier3_val}":
    env["COLAB_MODEL_TIER3"] = "{tier3_val}"
if "{tier4_val}":
    env["COLAB_MODEL_TIER4"] = "{tier4_val}"
if {repr(extra_llama_args)}:
    env["COLAB_LLAMA_EXTRA_ARGS"] = {repr(extra_llama_args)}
proc = subprocess.Popen(
    ["python3", "-u", "/content/{script_name}"],
    stdout=open("/content/server.log", "w"),
    stderr=subprocess.STDOUT,
    env=env,
    start_new_session=True
)
print(f"PID:{{proc.pid}}")
"""
            result["metrics"]["context_tokens"] = int(ctx_tokens)
            subprocess.check_output(["colab", "exec", "-s", session_name, "--timeout", "30"], input=launch_code, text=True)

        # Esperar a que el servidor responda en http://localhost:8899/v1/models
        server_ready = False
        max_wait_server = 2400  # 40 minutos max para permitir copia desde Drive y carga en VRAM/RAM
        start_wait = time.time()
        check_code = """
import urllib.request, subprocess
try:
    with urllib.request.urlopen("http://localhost:8899/v1/models", timeout=2) as resp:
        print("READY")
except Exception as e:
    ps = subprocess.run(["pgrep", "-f", "colab_tier"], capture_output=True, text=True)
    if ps.returncode != 0:
        print("DEAD")
    else:
        print(f"WAITING: {e}")
"""
        last_log_print = time.time()
        while time.time() - start_wait < max_wait_server:
            time.sleep(5)
            try:
                probe = subprocess.check_output(
                    ["colab", "exec", "-s", session_name, "--timeout", "10"],
                    input=check_code,
                    text=True,
                    timeout=25
                ).strip()
            except Exception as e_probe:
                print(f"      [Aviso sonda @ {int(time.time() - start_wait)}s] {e_probe}")
                continue
            if "READY" in probe:
                server_ready = True
                break
            if "DEAD" in probe:
                print("❌ Error: El proceso lanzador del servidor terminó prematuramente.")
                break
            if time.time() - last_log_print > 25:
                last_log_print = time.time()
                try:
                    tail = subprocess.check_output(
                        ["colab", "exec", "-s", session_name, "--timeout", "10"],
                        input="import subprocess; print(subprocess.check_output(['tail', '-n', '3', '/content/server.log'], text=True).strip())",
                        text=True,
                        timeout=25
                    ).strip()
                    print(f"      [Cargando tensores @ {int(time.time() - start_wait)}s] {tail}")
                except Exception:
                    pass

        if not server_ready:
            print("❌ Error: llama-server no alcanzó el estado READY.")
            # Obtener tail del log
            log_tail = subprocess.check_output(["colab", "exec", "-s", session_name, "--timeout", "10"], input="import subprocess; print(subprocess.check_output(['tail', '-n', '60', '/content/server.log'], text=True))", text=True)
            print(f"   Log del servidor:\n{log_tail}")
            result["status"] = "FAILED"
            result["error"] = f"Server startup failed/timeout. Log:\n{log_tail}"
            return result

        t_load_done = time.time() - t_load_start
        result["metrics"]["t_load_sec"] = round(t_load_done, 2)
        print(f"   ✅ llama-server listo en {t_load_done:.2f}s (Hit en Drive + VRAM)")

        # Descargar server.log para telemetría exacta (Drive->NVMe MiB/s y carga de capas)
        try:
            local_srv_log = OUTPUT_DIR / f"server_tier_{tier_id}.log"
            subprocess.run(["colab", "download", "-s", session_name, "/content/server.log", str(local_srv_log)], check=True)
        except Exception:
            pass

        # Medir VRAM y RAM tras la carga
        vram_info = subprocess.check_output(
            ["colab", "exec", "-s", session_name, "--timeout", "10"],
            input="import subprocess; print(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.free,memory.total', '--format=csv,noheader'], text=True).strip())",
            text=True
        ).strip()
        vram_line = vram_info.splitlines()[-1].strip() if vram_info else ""
        vram_parts = [p.strip() for p in vram_line.split(",")]
        vram_used_clean = vram_parts[0] if vram_parts else vram_line
        result["metrics"]["vram_used_after_load"] = vram_used_clean
        if len(vram_parts) >= 3:
            result["metrics"]["vram_free_after_load"] = vram_parts[1]
            result["metrics"]["vram_total"] = vram_parts[2]
            print(f"   🧠 VRAM Ocupada: {vram_parts[0]} | Libre: {vram_parts[1]} / {vram_parts[2]}")
        else:
            print(f"   🧠 VRAM Ocupada: {vram_used_clean}")

        ram_used = subprocess.check_output(
            ["colab", "exec", "-s", session_name, "--timeout", "10"],
            input="import subprocess; print(subprocess.check_output(['free', '-m'], text=True).strip()); print('RSS_KIB:' + subprocess.check_output(['bash', '-c', 'ps -o rss= -C llama-server || echo 0'], text=True).strip())",
            text=True,
            timeout=25
        ).strip()
        for rline in ram_used.splitlines():
            if rline.startswith("Mem:"):
                parts = rline.split()
                if len(parts) >= 3:
                    result["metrics"]["ram_used_mib_after_load"] = int(parts[2])
                    result["metrics"]["ram_total_mib"] = int(parts[1])
                    print(f"   💾 RAM Ocupada: {parts[2]} MiB / {parts[1]} MiB")
            elif rline.startswith("RSS_KIB:"):
                rss_str = rline.split(":", 1)[1].strip()
                if rss_str.isdigit() and int(rss_str) > 0:
                    rss_mib = round(int(rss_str) / 1024, 1)
                    result["metrics"]["llama_server_rss_mib"] = rss_mib
                    print(f"   💾 llama-server RSS: {rss_mib} MiB")

        # 5. Delegar y Ejecutar Batería de Benchmark
        suite_mode = os.environ.get("COLAB_BENCH_SUITE", "full")
        long_ctx_target = int(os.environ.get("COLAB_BENCH_LONG_CTX", "24576"))
        ctx_int = int(result["metrics"].get("context_tokens") or tier_info["context_tokens"])

        if suite_mode == "legacy":
            print("🎯 [5/6] Delegando tarea de benchmark legacy al modelo...")
            payload_data = {
                "model": model_alias,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an expert Python engineer. Implement the requested Python module and pytest test suite. Do not think or explain; output only the executable python code inside ```python blocks."
                    },
                    {"role": "user", "content": TASK_PROMPT}
                ],
                "temperature": 0.2,
                "max_tokens": 3072,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}
            }
            resp_full = _invoke_llama_chat(session_name, payload_data, OUTPUT_DIR / f"response_tier_{tier_id}.json")
            t_generation = float((resp_full.get("__client_timing") or {}).get("total_sec", 0.0))
            usage = resp_full.get("usage") or {}
            completion_tokens = usage.get("completion_tokens", 0)
            tok_per_sec = round(completion_tokens / t_generation, 2) if t_generation > 0 else 0.0
            result["metrics"].update({
                "t_generation_sec": round(t_generation, 2),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": completion_tokens,
                "total_tokens": usage.get("total_tokens", 0),
                "tokens_per_second": tok_per_sec,
                "finish_reason": resp_full["choices"][0].get("finish_reason"),
            })
            timings = resp_full.get("timings") or {}
            if timings.get("prompt_per_second") is not None:
                result["metrics"]["prompt_tokens_per_second"] = round(float(timings["prompt_per_second"]), 2)
            if timings.get("predicted_per_second") is not None:
                result["metrics"]["predicted_tokens_per_second"] = round(float(timings["predicted_per_second"]), 2)
            print(f"   ⚡ Generación: {completion_tokens} tokens en {t_generation:.2f}s ➔ {tok_per_sec} tok/s")
            msg_obj = resp_full["choices"][0]["message"]
            generated_code_text = msg_obj.get("content") or msg_obj.get("reasoning_content", "")
            print("🧪 [6/6] Ejecutando análisis de AST y suite de pytest sobre el código...")
            quality = evaluate_code_quality(generated_code_text, tier_id)
            result["quality"] = quality
            print(f"   📝 Líneas de código: {quality['lines_of_code']} | AST Válido: {quality['ast_valid']}")
            print(f"   🚦 Tests Ejecutados: {quality['tests_collected']} | Pasados: {quality['tests_passed']} | Fallados: {quality['tests_failed']}")
            print(f"   🏆 ¿Logró el Objetivo?: {'SÍ' if quality['all_tests_pass'] else 'PARCIAL / NO'}")
        else:
            safe_long_ctx = min(long_ctx_target, max(8192, int(ctx_int * 0.65)))
            long_prompt, long_expected = benchmark_suites.build_long_context_probe(target_tokens=safe_long_ctx)
            probe_specs = [
                {
                    "name": "swe_concurrency_golden",
                    "system": "You are an expert Python engineer. Output ONLY executable Python code inside a single ```python block.",
                    "prompt": benchmark_suites.PROMPT_SWE_CONCURRENCY,
                    "max_tokens": 2048,
                    "thinking": False,
                },
                {
                    "name": "reasoning_algo_golden",
                    "system": "You are an expert algorithms engineer. Think carefully through edge cases, then output ONLY the executable Python implementation inside a single ```python block.",
                    "prompt": benchmark_suites.PROMPT_REASONING_ALGO,
                    "max_tokens": 4096,
                    "thinking": True,
                },
                {
                    "name": "long_context_needle",
                    "system": "You are a precise code analyst. Output ONLY the requested JSON object.",
                    "prompt": long_prompt,
                    "max_tokens": 512,
                    "thinking": False,
                },
                {
                    "name": "tool_calling_json",
                    "system": "Output ONLY a valid JSON array matching the requested tool call schema.",
                    "prompt": benchmark_suites.PROMPT_TOOL_CALLING,
                    "max_tokens": 512,
                    "thinking": False,
                },
            ]
            print(f"🎯 [5/6] Ejecutando batería completa de 4 probes (Long-Ctx target ~{safe_long_ctx} tok)...")
            probes_out = {}
            for spec in probe_specs:
                pname = spec["name"]
                payload_data = {
                    "model": model_alias,
                    "messages": [
                        {"role": "system", "content": spec["system"]},
                        {"role": "user", "content": spec["prompt"]},
                    ],
                    "temperature": 0.2,
                    "max_tokens": spec["max_tokens"],
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": spec["thinking"]},
                }
                resp_full = _invoke_llama_chat(
                    session_name,
                    payload_data,
                    OUTPUT_DIR / f"response_tier_{tier_id}_{pname}.json",
                )
                msg_obj = resp_full["choices"][0]["message"]
                text_out = msg_obj.get("content") or msg_obj.get("reasoning_content", "")
                usage = resp_full.get("usage") or {}
                timings = resp_full.get("timings") or {}
                t_sec = float((resp_full.get("__client_timing") or {}).get("total_sec", 0.0))

                if pname == "swe_concurrency_golden":
                    p_eval = benchmark_suites.evaluate_golden_pytest(
                        text_out, benchmark_suites.GOLDEN_TESTS_TOKEN_BUCKET,
                        OUTPUT_DIR / f"golden_tier_{tier_id}_swe.py",
                    )
                    result["metrics"]["t_generation_sec"] = round(t_sec, 2)
                    result["metrics"]["prompt_tokens"] = usage.get("prompt_tokens", 0)
                    result["metrics"]["completion_tokens"] = usage.get("completion_tokens", 0)
                    if timings.get("predicted_per_second") is not None:
                        result["metrics"]["predicted_tokens_per_second"] = round(float(timings["predicted_per_second"]), 2)
                elif pname == "reasoning_algo_golden":
                    p_eval = benchmark_suites.evaluate_golden_pytest(
                        text_out, benchmark_suites.GOLDEN_TESTS_TTL_LRU,
                        OUTPUT_DIR / f"golden_tier_{tier_id}_algo.py",
                    )
                    if timings.get("predicted_per_second") is not None:
                        result["metrics"]["reasoning_decode_tok_s"] = round(float(timings["predicted_per_second"]), 2)
                elif pname == "long_context_needle":
                    p_eval = benchmark_suites.evaluate_long_context(text_out, long_expected)
                    result["metrics"]["long_ctx_prompt_tokens"] = usage.get("prompt_tokens", 0)
                    if timings.get("prompt_per_second") is not None:
                        result["metrics"]["long_ctx_prefill_tok_s"] = round(float(timings["prompt_per_second"]), 2)
                else:
                    p_eval = benchmark_suites.evaluate_tool_calling(text_out)

                p_eval["t_sec"] = round(t_sec, 2)
                p_eval["prompt_tokens"] = usage.get("prompt_tokens", 0)
                p_eval["completion_tokens"] = usage.get("completion_tokens", 0)
                if timings.get("prompt_per_second") is not None:
                    p_eval["prefill_tok_s"] = round(float(timings["prompt_per_second"]), 2)
                if timings.get("predicted_per_second") is not None:
                    p_eval["decode_tok_s"] = round(float(timings["predicted_per_second"]), 2)
                probes_out[pname] = p_eval
                print(f"   🧪 {pname}: score={p_eval['score']}% ({p_eval['t_sec']}s, prompt={p_eval['prompt_tokens']} tok)")

            composite = benchmark_suites.compute_composite_score(probes_out)
            result["probes"] = probes_out
            result["quality"] = {
                "composite_score": composite,
                "swe_score": probes_out["swe_concurrency_golden"]["score"],
                "reasoning_score": probes_out["reasoning_algo_golden"]["score"],
                "long_ctx_score": probes_out["long_context_needle"]["score"],
                "tool_json_score": probes_out["tool_calling_json"]["score"],
                "all_tests_pass": composite >= 90.0,
            }
            print(f"🏆 [6/6] Composite Score Tier {tier_id}: {composite}/100")

        result["status"] = "SUCCESS"

    except Exception as e:
        print(f"❌ Error durante la evaluación de Tier {tier_id}: {e}")
        result["status"] = "FAILED"
        result["error"] = str(e)

    finally:
        # Zero-Waste: Apagar la sesión inmediatamente
        print(f"🛑 [Zero-Waste] Apagando y liberando sesión {session_name}...")
        t_teardown_start = time.time()
        try:
            subprocess.run(["colab", "stop", "-s", session_name], check=True)
            print("   ✅ Sesión Colab apagada.")
        except Exception:
            pass
        t_teardown = time.time() - t_teardown_start
        result["metrics"]["t_teardown_sec"] = round(t_teardown, 2)

        final_balance, final_rate = get_colab_balance()
        if initial_balance is not None and final_balance is not None:
            spent = round(initial_balance - final_balance, 4)
            result["metrics"]["cu_spent"] = spent
            print(f"   💰 CUs gastadas en la prueba: {spent} CU (Consumo en reposo: {final_rate}/hr)")

    return result

def main():
    parser = argparse.ArgumentParser(description="Multi-Tier Orchestration & Benchmark Evaluator")
    parser.add_argument("--tier", "-t", default="all", choices=["1", "2", "3", "4", "all"], help="Tier específico o 'all'")
    parser.add_argument("--model-tier1", default=os.environ.get("COLAB_MODEL_TIER1", "1"), help="Modelo para Tier 1 (1-6)")
    parser.add_argument("--model-tier2", default=os.environ.get("COLAB_MODEL_TIER2", "1"), help="Modelo para Tier 2 (1-8)")
    parser.add_argument("--model-tier3", default=os.environ.get("COLAB_MODEL_TIER3", "1"), help="Modelo para Tier 3 (1-5)")
    parser.add_argument("--model-tier4", default=os.environ.get("COLAB_MODEL_TIER4", "1"), help="Modelo para Tier 4 (1-5)")
    parser.add_argument("--suite", default=os.environ.get("COLAB_BENCH_SUITE", "full"), choices=["full", "legacy"], help="Suite de evaluación ('full' 4 probes o 'legacy')")
    parser.add_argument("--long-ctx-tokens", default=os.environ.get("COLAB_BENCH_LONG_CTX", "24576"), help="Tokens objetivo para prueba de contexto largo")
    args = parser.parse_args()

    os.environ["COLAB_MODEL_TIER1"] = args.model_tier1
    os.environ["COLAB_MODEL_TIER2"] = args.model_tier2
    os.environ["COLAB_MODEL_TIER3"] = args.model_tier3
    os.environ["COLAB_MODEL_TIER4"] = args.model_tier4
    os.environ["COLAB_BENCH_SUITE"] = args.suite
    os.environ["COLAB_BENCH_LONG_CTX"] = str(args.long_ctx_tokens)

    tiers_to_run = ["1", "2", "3", "4"] if args.tier == "all" else [args.tier]
    
    print("\n" + "#" * 80)
    print("🏆 BATERÍA DE EVALUACIÓN MULTI-TIER: ARBITRAJE DE CÓMPUTO Y CALIDAD")
    print(f"   Tiers en cola: {', '.join(tiers_to_run)}")
    print("#" * 80)

    all_results = []
    if RESULTS_FILE.exists():
        try:
            with open(RESULTS_FILE, "r", encoding="utf-8") as f:
                all_results = json.load(f)
        except Exception:
            all_results = []

    for t in tiers_to_run:
        res = run_single_tier_benchmark(t)
        all_results.append(res)
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        # Pausa de 3 segundos entre tiers para asegurar desconexión de red
        time.sleep(3)

    print("\n" + "=" * 80)
    print("🏁 EVALUACIÓN MULTI-TIER FINALIZADA CON ÉXITO")
    print(f"   Resultados consolidados en: {RESULTS_FILE}")
    print("=" * 80)

if __name__ == "__main__":
    main()
