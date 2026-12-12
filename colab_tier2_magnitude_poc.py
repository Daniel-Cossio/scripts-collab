#!/usr/bin/env python3
"""
PoC en vivo de Magnitude 0.3.20 (github.com/magnitudedev/magnitude) en Google Colab Tier 2 (NVIDIA L4 sm_89).
Verifica instalación nativa sin Docker, detección CUDA/ldconfig, soporte de GGUF local desde Google Drive
y ejecuta benchmark SWE (AsyncTokenBucket) en puerto 10100 (/inference/v1) bajo política Zero-Waste.
"""

import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path("/home/ubuntu/Documentos/git/scripts-collab")
OUTPUT_DIR = BASE_DIR / "eval_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RCLONE_CONF = Path.home() / ".config/rclone/rclone.conf"

SESSION_NAME = f"magnitude-poc-l4-{int(time.time())}"
MAGNITUDE_VERSION = "0.3.20"
MODEL_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
MODEL_TARGET_FILE = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf"
DRIVE_CACHE_ROOT = "gdrive:ColabModelsCache/huggingface"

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


def get_colab_usage():
    """Consulta balance, tasa de consumo y asignaciones activas en Colab CLI."""
    try:
        out = subprocess.check_output(["colab", "usage"], text=True)
        balance, rate, active = None, None, None
        for line in out.splitlines():
            if "Current balance:" in line:
                balance = float(line.split(":")[1].replace("compute units", "").strip())
            elif "Usage rate:" in line:
                rate = float(line.split(":")[1].replace("/hr", "").strip())
            elif "Active assignments:" in line:
                active = int(line.split(":")[1].strip())
        return balance, rate, active, out.strip()
    except Exception as e:
        print(f"⚠️ Error al consultar uso de Colab: {e}")
        return None, None, None, ""


def run_vm_shell(cmd: str, timeout: int = 240) -> str:
    """Ejecuta un comando shell en la VM Colab vía colab exec."""
    py_code = f"""
import subprocess
try:
    out = subprocess.check_output({json.dumps(cmd)}, shell=True, text=True, stderr=subprocess.STDOUT)
    print(out)
except subprocess.CalledProcessError as e:
    print(e.output)
    print(f"EXIT_CODE:{{e.returncode}}")
"""
    return subprocess.check_output(
        ["colab", "exec", "-s", SESSION_NAME, "--timeout", str(timeout)],
        input=py_code,
        text=True,
        timeout=timeout + 30,
    )


def run_vm_python(py_code: str, timeout: int = 240) -> str:
    """Ejecuta código Python en el kernel activo de la VM Colab."""
    return subprocess.check_output(
        ["colab", "exec", "-s", SESSION_NAME, "--timeout", str(timeout)],
        input=py_code,
        text=True,
        timeout=timeout + 30,
    )


def evaluate_code_quality(output_text: str) -> dict:
    """Extrae código Python, valida AST y ejecuta pytest sobre las pruebas generadas."""
    eval_res = {
        "ast_valid": False,
        "lines_of_code": 0,
        "tests_collected": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "all_tests_pass": False,
        "error": None,
        "pytest_output_summary": "",
    }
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
        clean_lines = [l for l in output_text.splitlines() if not l.strip().startswith("```")]
        code_to_eval = "\n".join(clean_lines)
    else:
        code_to_eval = "\n\n".join(code_blocks)

    lines = code_to_eval.splitlines()
    eval_res["lines_of_code"] = len(lines)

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

    test_file = OUTPUT_DIR / "test_magnitude_tier2.py"
    test_file.write_text(parsed_code, encoding="utf-8")

    try:
        cmd = [
            "uv", "tool", "run", "--with", "pytest-asyncio", "--with", "pytest-mock",
            "pytest", str(test_file),
            "-o", "asyncio_mode=auto",
            "-q", "--tb=short",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        pytest_out = proc.stdout + proc.stderr
        for line in pytest_out.splitlines():
            if "passed" in line or "failed" in line or "error" in line:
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
        eval_res["error"] = "TimeoutExpired: Pytest >20s"
    except Exception as e:
        eval_res["error"] = f"Pytest error: {e}"
    return eval_res


def provision_l4() -> bool:
    """Provisiona una VM NVIDIA L4 con reintentos ante 503 transitorio."""
    colab_env = os.environ.copy()
    colab_env["COLAB_CLI_ASSIGN_RETRIES"] = "4"
    colab_env["COLAB_CLI_RETRY_BACKOFF"] = "10"
    for attempt in range(1, 4):
        print(f"   Intento {attempt}/3 de provisión L4...")
        try:
            subprocess.run(
                ["colab", "new", "-s", SESSION_NAME, "--gpu", "L4"],
                check=True,
                env=colab_env,
                timeout=240,
            )
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"   ⚠️ Fallo intento {attempt}: {e}")
            subprocess.run(["colab", "stop", "-s", SESSION_NAME], capture_output=True)
            if attempt < 3:
                time.sleep(15)
    return False


def main():
    print("=" * 75)
    print(f"🚀 PoC EN VIVO: Magnitude {MAGNITUDE_VERSION} EN GOOGLE COLAB TIER 2 (NVIDIA L4 sm_89)")
    print(f"   Sesión: {SESSION_NAME}")
    print("=" * 75)

    balance_init, rate_init, _, _ = get_colab_usage()
    print(f"💰 Balance inicial: {balance_init} CU | Tasa: {rate_init}/hr")
    t0 = time.time()
    provisioned = False

    try:
        # 1. Provisión de VM Tier 2 (L4)
        print("\n⏳ [1/7] Provisionando VM Tier 2 (NVIDIA L4)...")
        if not provision_l4():
            print("🛑 BLOQUEO: Pool de GPUs NVIDIA L4 no disponible en Google Colab (Service Unavailable).")
            return
        provisioned = True
        print("   ✅ Sesión L4 activa.")

        # 2. Medición inicial de hardware, glibc, Docker y registro ldconfig de libcuda.so.1
        print("\n📊 [2/7] Inspeccionando hardware y registrando libcuda.so.1 en ldconfig...")
        hw = run_vm_shell(
            "nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version --format=csv && "
            "echo '---GLIBC---' && getconf GNU_LIBC_VERSION && "
            "echo '---FREE---' && free -h && "
            "echo '---DF---' && df -h /content && "
            "echo '---LIBCUDA---' && find /usr -name 'libcuda.so*' 2>/dev/null && "
            "LIBCUDA_DIR=$(dirname $(find /usr -name 'libcuda.so.1' 2>/dev/null | head -n 1)); "
            "if [ -n \"$LIBCUDA_DIR\" ]; then echo \"$LIBCUDA_DIR\" > /etc/ld.so.conf.d/nvidia-colab.conf && ldconfig && ldconfig -p | grep libcuda.so.1; fi && "
            "echo '---DOCKER---' && (which docker || echo 'NO_DOCKER')"
        )
        print(hw.strip())

        # 3. Instalación nativa CLI-only de Magnitude 0.3.20 (sin Docker)
        print(f"\n📦 [3/7] Instalando Magnitude CLI {MAGNITUDE_VERSION} nativo (sin Docker)...")
        install_out = run_vm_shell(
            f"curl -fsSL https://magnitude.dev/install.sh | sh -s -- --version {MAGNITUDE_VERSION} 2>&1 && "
            "echo '---VERSION---' && /root/.magnitude/bin/magnitude --version",
            timeout=240,
        )
        print(install_out.strip())
        if "EXIT_CODE:" in install_out:
            print("🛑 BLOQUEO: Falló la instalación nativa de Magnitude CLI en Colab.")
            return

        # 4. Levantar `magnitude serve` en background en puerto 10100 (con LD_LIBRARY_PATH + ldconfig)
        print("\n🚀 [4/7] Levantando `magnitude serve` en puerto 10100...")
        start_srv_py = """
import subprocess, time, urllib.request, os
env = os.environ.copy()
ld = env.get("LD_LIBRARY_PATH", "")
if "/usr/lib64-nvidia" not in ld:
    env["LD_LIBRARY_PATH"] = "/usr/lib64-nvidia" + (f":{ld}" if ld else "")
proc = subprocess.Popen(
    ["/root/.magnitude/bin/magnitude", "serve"],
    stdout=open("/content/magnitude_serve.log", "w"),
    stderr=subprocess.STDOUT,
    env=env,
    start_new_session=True,
)
print(f"SERVE_PID:{proc.pid}")
ready = False
for i in range(45):
    time.sleep(2)
    if proc.poll() is not None:
        print(f"SERVE_EXITED:{proc.returncode}")
        break
    try:
        with urllib.request.urlopen("http://127.0.0.1:10100/health", timeout=2) as r:
            print(f"HEALTH:{r.status}:{r.read().decode('utf-8', 'ignore')}")
            ready = True
            break
    except Exception as e:
        if i % 5 == 0:
            print(f"WAIT_{i}:{e}")
if not ready:
    print("LOG_TAIL:")
    with open("/content/magnitude_serve.log", "r", errors="ignore") as f:
        print(f.read()[-2000:])
"""
        srv_out = run_vm_python(start_srv_py, timeout=120)
        print(srv_out.strip())
        if "HEALTH:200" not in srv_out:
            print("🛑 BLOQUEO: `magnitude serve` no alcanzó estado /health 200 en puerto 10100.")
            return

        # Verificar backend GPU/CUDA y hardware reconocido por Magnitude
        hw_mag = run_vm_shell(
            "MAG=/root/.magnitude/bin/magnitude; "
            "echo '---MAG_HARDWARE---'; $MAG hardware 2>&1 || true; "
            "echo '---MAG_DEVICES---'; $MAG devices 2>&1 || true; "
            "echo '---MAG_SHOW_HF---'; $MAG models show '" + MODEL_REPO + "' --json 2>&1 || true"
        )
        print(hw_mag.strip())

        if '"backend":"cpu"' in srv_out:
            print("🛑 BLOQUEO: `magnitude serve` sigue cayendo a backend CPU pese a ldconfig/LD_LIBRARY_PATH.")
            return

        # 5. Copiar GGUF desde Google Drive usando rclone copyto en background + polling
        print(f"\n📥 [5/7] Copiando {MODEL_TARGET_FILE} (21.55 GiB) desde Drive hacia /content/local_models/...")
        if not RCLONE_CONF.exists():
            print(f"🛑 BLOQUEO: No existe {RCLONE_CONF} en local.")
            return
        subprocess.run(["colab", "upload", "-s", SESSION_NAME, str(RCLONE_CONF), "/content/rclone.conf"], check=True)
        rclone_locate = run_vm_shell(
            "mkdir -p /root/.config/rclone /content/local_models/Qwen4-35B-A3B-Uncensored-GGUF && "
            "cp /content/rclone.conf /root/.config/rclone/rclone.conf && "
            "(which rclone || (curl -sL https://downloads.rclone.org/rclone-current-linux-amd64.deb -o /tmp/rclone.deb && dpkg -i /tmp/rclone.deb >/dev/null 2>&1)) && "
            f"rclone lsf -R {DRIVE_CACHE_ROOT} --include '*{MODEL_TARGET_FILE}'",
            timeout=120,
        )
        rel_matches = [l.strip() for l in rclone_locate.splitlines() if l.strip().endswith(MODEL_TARGET_FILE)]
        if not rel_matches:
            print(rclone_locate.strip())
            print(f"🛑 BLOQUEO: No se encontró {MODEL_TARGET_FILE} en {DRIVE_CACHE_ROOT}.")
            return

        remote_gguf = f"{DRIVE_CACHE_ROOT}/{rel_matches[0]}"
        local_gguf = f"/content/local_models/Qwen4-35B-A3B-Uncensored-GGUF/{MODEL_TARGET_FILE}"
        print(f"   Origen:  {remote_gguf}")
        print(f"   Destino: {local_gguf}")

        launch_cp_py = f"""
import subprocess
_RCLONE_LOG = open("/content/rclone_copy.log", "w")
_RCLONE_PROC = subprocess.Popen(
    [
        "rclone", "copyto", {json.dumps(remote_gguf)}, {json.dumps(local_gguf)},
        "--transfers", "2", "--multi-thread-streams", "4", "--buffer-size", "128M",
        "--stats", "15s", "--stats-one-line", "-v"
    ],
    stdout=_RCLONE_LOG,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
with open("/content/rclone_copy.pid", "w") as f:
    f.write(str(_RCLONE_PROC.pid))
print(f"RCLONE_PID:{{_RCLONE_PROC.pid}}")
"""
        print(run_vm_python(launch_cp_py, timeout=60).strip())

        poll_cp_py = f"""
import os
rc = _RCLONE_PROC.poll()
if rc is None:
    print("STATE:RUNNING")
else:
    try:
        _RCLONE_LOG.close()
    except Exception:
        pass
    if rc == 0 and os.path.exists({json.dumps(local_gguf)}):
        sz = os.path.getsize({json.dumps(local_gguf)})
        print(f"STATE:DONE:{{sz}}")
    else:
        print(f"STATE:FAILED:{{rc}}")
try:
    with open("/content/rclone_copy.log", "r", errors="ignore") as f:
        log_lines = [l.strip() for l in f.read().splitlines() if l.strip()]
    for l in log_lines[-3:]:
        print("LOG:" + l)
except Exception:
    pass
"""

        t_cp = time.time()
        cp_ok = False
        poll_errors = 0
        while time.time() - t_cp < 2400:
            time.sleep(20)
            try:
                probe = run_vm_python(poll_cp_py, timeout=90)
                poll_errors = 0
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                poll_errors += 1
                print(f"   ⚠️ Error transitorio sondeando rclone ({poll_errors}/5): {e}", flush=True)
                if poll_errors >= 5:
                    print("   ❌ Demasiados errores consecutivos sondeando rclone.")
                    break
                continue
            lines = [l.strip() for l in probe.splitlines() if l.strip() and not l.startswith("[colab]")]
            done_line = next((l for l in lines if l.startswith("STATE:DONE:")), None)
            fail_line = next((l for l in lines if l.startswith("STATE:FAILED:")), None)
            log_lines = [l[4:] for l in lines if l.startswith("LOG:")]
            if done_line:
                cp_ok = True
                size_bytes = int(done_line.split(":")[-1])
                size_gib = size_bytes / (1024 ** 3)
                print(f"   ✅ Copia completada y proceso rclone cosechado en {time.time() - t_cp:.1f}s ({size_gib:.2f} GiB)")
                break
            elif fail_line:
                print("   ❌ Falló rclone copyto:", "\n".join(lines))
                break
            else:
                tail = log_lines[-1] if log_lines else (lines[-1] if lines else "copiando...")
                print(f"   [rclone @ {int(time.time() - t_cp)}s] {tail}", flush=True)

        if not cp_ok:
            # Asegurar terminación y cosecha de rclone si agotó timeout o falló
            try:
                run_vm_python(
                    "if '_RCLONE_PROC' in globals() and _RCLONE_PROC.poll() is None:\n"
                    "    _RCLONE_PROC.terminate()\n"
                    "    _RCLONE_PROC.wait(timeout=5)\n",
                    timeout=30,
                )
            except Exception:
                pass
            print("🛑 BLOQUEO: rclone copyto no completó la descarga del GGUF desde Drive.")
            return

        # 6. Registrar carpeta en Magnitude, esperar fin de Assessing y aparición en /inference/v1/models
        print("\n🔍 [6/7] Registrando /content/local_models en Magnitude y esperando evaluación del modelo...")
        add_out = run_vm_shell(
            "/root/.magnitude/bin/magnitude models folders add /content/local_models/Qwen4-35B-A3B-Uncensored-GGUF 2>&1"
        )
        print(add_out.strip())

        inspect_py = """
import json, subprocess, urllib.request

def parse_full_json(raw_text):
    text = (raw_text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        start_obj = text.find("{")
        start_arr = text.find("[")
        starts = [i for i in (start_obj, start_arr) if i != -1]
        if not starts:
            return None
        s_idx = min(starts)
        end_char = "}" if text[s_idx] == "{" else "]"
        e_idx = text.rfind(end_char)
        if e_idx > s_idx:
            return json.loads(text[s_idx:e_idx + 1])
        return None

def extract_items(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("models") or data.get("data") or []
    return []

def matches_target(mid):
    low = (mid or "").lower()
    return ("qwen4" in low or "iq2" in low or "uncensored" in low)

proc = subprocess.run(
    ["/root/.magnitude/bin/magnitude", "models", "list", "--all", "--json"],
    capture_output=True,
    text=True,
    timeout=30,
)
list_raw = proc.stdout
list_err = proc.stderr
list_data = parse_full_json(list_raw)
list_items = extract_items(list_data)

target_item = None
for it in list_items:
    if not isinstance(it, dict):
        continue
    mid = it.get("id") or it.get("modelId") or it.get("name") or it.get("path") or ""
    if matches_target(mid):
        target_item = it
        break

http_raw = ""
http_err = ""
http_items = []
try:
    with urllib.request.urlopen("http://127.0.0.1:10100/inference/v1/models", timeout=10) as r:
        http_raw = r.read().decode("utf-8", "ignore")
    http_data = parse_full_json(http_raw)
    http_items = extract_items(http_data)
except Exception as e:
    http_err = str(e)

http_model_id = None
for it in http_items:
    if isinstance(it, dict):
        mid = it.get("id") or it.get("modelId") or it.get("name") or ""
        if matches_target(mid):
            http_model_id = mid
            break
    elif isinstance(it, str) and matches_target(it):
        http_model_id = it
        break

summary = {
    "list_rc": proc.returncode,
    "list_err": list_err.strip(),
    "list_count": len(list_items),
    "target_id": (target_item.get("id") or target_item.get("modelId") or target_item.get("name")) if target_item else None,
    "serving_state": target_item.get("servingState") if target_item else None,
    "target_item": target_item,
    "http_err": http_err,
    "http_count": len(http_items),
    "http_model_id": http_model_id,
    "http_raw": http_raw.strip(),
    "list_raw_preview": list_raw.strip()[:2500] if not target_item else "",
}
print("JSON_BEGIN")
print(json.dumps(summary))
print("JSON_END")
"""

        model_id = None
        last_summary = {}
        t_wait = time.time()
        max_wait = 90
        poll_interval = 4
        while True:
            try:
                poll_raw = run_vm_python(inspect_py, timeout=60)
                m = re.search(r"JSON_BEGIN\s*(\{.*?\})\s*JSON_END", poll_raw, re.DOTALL)
                if m:
                    last_summary = json.loads(m.group(1))
                else:
                    print(f"   ⚠️ Salida inesperada al inspeccionar modelos: {poll_raw.strip()}")
                    last_summary = {}
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                print(f"   ⚠️ Error transitorio al inspeccionar modelos: {e}", flush=True)
                last_summary = {}

            t_id = last_summary.get("target_id")
            s_state = last_summary.get("serving_state")
            h_id = last_summary.get("http_model_id")
            elapsed_wait = time.time() - t_wait
            print(
                f"   [assess @ {elapsed_wait:.1f}s] target_id={t_id} | servingState={s_state} | "
                f"http_model_id={h_id} | total_listed={last_summary.get('list_count')} | http_count={last_summary.get('http_count')}",
                flush=True,
            )

            if s_state != "Assessing" and h_id:
                model_id = h_id
                break

            if elapsed_wait >= max_wait:
                break

            time.sleep(poll_interval)

        print("RESUMEN_INSPECCION_MODELOS:", json.dumps(last_summary, indent=2, ensure_ascii=False))

        if not model_id:
            plain_list = run_vm_shell("/root/.magnitude/bin/magnitude models list --all 2>&1")
            print("---MODELS_LIST_TEXT---\n" + plain_list.strip())
            print("🛑 BLOQUEO ZERO-WASTE: El modelo no quedó listo / no apareció en /inference/v1/models dentro de 90s.")
            return

        print(f"\n🎯 Modelo detectado en Magnitude: {model_id}")
        print("⏳ Cargando modelo (`magnitude models load`)...")
        t_load = time.time()
        load_out = run_vm_shell(f"/root/.magnitude/bin/magnitude models load '{model_id}' 2>&1", timeout=600)
        print(f"⏱️ Tiempo carga modelo: {time.time() - t_load:.2f}s")
        print(load_out.strip())
        if "EXIT_CODE:" in load_out:
            print("🛑 BLOQUEO: Magnitude falló al cargar el GGUF en VRAM/RAM.")
            return

        # 7. Medir nvidia-smi y free -h post-carga + ejecutar prompt SWE
        print("\n📊 [7/7] Midiendo VRAM (nvidia-smi) y RAM (free -h) tras carga...")
        post_hw = run_vm_shell("nvidia-smi && echo '---FREE---' && free -h")
        print(post_hw.strip())

        print("\n⚡ Enviando prompt SWE (AsyncTokenBucket) a http://127.0.0.1:10100/inference/v1/chat/completions...")
        base_messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert Python engineer. Do not spend excessive tokens on thinking or reasoning. "
                    "Implement the requested Python module and pytest test suite in a single self-contained "
                    "```python block (do not import from separate local files). Output only executable Python code."
                ),
            },
            {"role": "user", "content": TASK_PROMPT},
        ]
        candidate_payloads = [
            (
                "reasoning_none+chat_template_kwargs",
                {
                    "model": model_id,
                    "messages": base_messages,
                    "temperature": 0.2,
                    "max_tokens": 8192,
                    "stream": False,
                    "reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            ),
            (
                "reasoning_low",
                {
                    "model": model_id,
                    "messages": base_messages,
                    "temperature": 0.2,
                    "max_tokens": 8192,
                    "stream": False,
                    "reasoning_effort": "low",
                },
            ),
            (
                "standard_max_tokens_8192",
                {
                    "model": model_id,
                    "messages": base_messages,
                    "temperature": 0.2,
                    "max_tokens": 8192,
                    "stream": False,
                },
            ),
        ]
        infer_py = f"""
import urllib.request, urllib.error, json, time

candidates = json.loads({repr(json.dumps(candidate_payloads))})
res = None
used_variant = None
variant_notes = []
t_total = 0.0

for variant_name, payload in candidates:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:10100/inference/v1/chat/completions",
        data=data,
        headers={{"Content-Type": "application/json"}},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        t_total = time.time() - t0
        used_variant = variant_name
        variant_notes.append(f"{{variant_name}}:HTTP_200")
        break
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "ignore")[:300]
        variant_notes.append(f"{{variant_name}}:HTTP_{{e.code}}:{{err_body}}")
        if e.code not in (400, 422):
            raise

if res is None:
    raise RuntimeError("Todos los payloads fallaron: " + " | ".join(variant_notes))

res["__client_timing"] = {{"total_sec": t_total}}
res["__payload_variant"] = used_variant
res["__variant_notes"] = variant_notes
with open("/content/magnitude_response.json", "w", encoding="utf-8") as f:
    json.dump(res, f)

msg = res["choices"][0].get("message", {{}})
timings = res.get("timings", {{}})
print(json.dumps({{
    "payload_variant": used_variant,
    "variant_notes": variant_notes,
    "total_sec": round(t_total, 3),
    "usage": res.get("usage", {{}}),
    "timings": timings,
    "finish_reason": res["choices"][0].get("finish_reason", ""),
    "content_chars": len(msg.get("content") or ""),
    "reasoning_chars": len(msg.get("reasoning_content") or ""),
}}))
"""
        infer_out = run_vm_python(infer_py, timeout=660)
        print("RESPUESTA INFERENCIA:", infer_out.strip())

        print("\n📊 Midiendo VRAM (nvidia-smi) y RAM (free -h) POST-INFERENCIA...")
        post_infer_hw = run_vm_shell(
            "nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu --format=csv && "
            "echo '---NVIDIA_SMI_FULL---' && nvidia-smi && "
            "echo '---FREE_POST_INFER---' && free -h"
        )
        print(post_infer_hw.strip())

        local_resp = OUTPUT_DIR / "response_magnitude_tier2.json"
        subprocess.run(["colab", "download", "-s", SESSION_NAME, "/content/magnitude_response.json", str(local_resp)], check=True)
        resp_full = json.loads(local_resp.read_text(encoding="utf-8"))
        msg_obj = resp_full["choices"][0]["message"]
        generated_text = msg_obj.get("content") or msg_obj.get("reasoning_content") or ""
        qual = evaluate_code_quality(generated_text)
        print("CALIDAD AST / PYTEST:", json.dumps(qual, indent=2))

    finally:
        print("\n" + "=" * 75)
        print("🧹 CIERRE ZERO-WASTE OBLIGATORIO")
        if provisioned:
            subprocess.run(["colab", "stop", "-s", SESSION_NAME], check=False)
            time.sleep(3)
        balance_fin, rate_fin, active_fin, usage_raw = get_colab_usage()
        spent = (balance_init - balance_fin) if (balance_init is not None and balance_fin is not None) else 0.0
        elapsed = time.time() - t0
        print(f"⏱️ Tiempo total: {elapsed:.1f}s | CUs consumidos: {spent:.2f}")
        print(usage_raw)
        print("=" * 75)


if __name__ == "__main__":
    main()
