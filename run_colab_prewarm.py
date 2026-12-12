#!/usr/bin/env python3
"""
Ejecutor de Pre-warm desatendido en Google Colab (CPU - Tier 0)
Descarga modelos pesados a Google Drive (5 TB) con costo de cómputo mínimo (~0.08 CU/hr)
y garantiza el apagado inmediato (Zero-Waste Policy).
"""

import os
import sys
import time
import subprocess
from pathlib import Path

SESSION_NAME = f"prewarm-heavy-{int(time.time())}"
SCRIPTS_DIR = Path("/home/ubuntu/Documentos/git/scripts-collab")
RCLONE_CONF = Path.home() / ".config/rclone/rclone.conf"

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

def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "heavy"
    print("=" * 75)
    print(f"🚀 INICIANDO PRE-WARM EN COLAB CPU (Tier 0): {target.upper()}")
    print(f"   Sesión: {SESSION_NAME}")
    print("=" * 75)

    initial_balance, _ = get_colab_balance()
    t_start = time.time()

    try:
        # 1. Crear sesión CPU
        high_mem = os.environ.get("COLAB_PREWARM_HIGH_MEM", "0").lower() in ("1", "true", "yes")
        new_cmd = ["colab", "new", "-s", SESSION_NAME]
        if high_mem:
            new_cmd.append("--high-mem")
        print(f"⏳ [1/5] Creando sesión CPU '{SESSION_NAME}' ({'High-Mem 0.26 CU/hr' if high_mem else 'Standard 0.00-0.08 CU/hr'})...")
        subprocess.run(new_cmd, check=True)
        print("   ✅ Sesión CPU lista.")

        # 2. Subir scripts y configuración (Drive API v3 sin rclone)
        print("📤 [2/5] Subiendo rclone.conf, drive_api_fast.py y prewarm_models.py...")
        subprocess.run(["colab", "upload", "-s", SESSION_NAME, str(RCLONE_CONF), "/content/rclone.conf"], check=True)
        subprocess.run(["colab", "upload", "-s", SESSION_NAME, str(SCRIPTS_DIR / "drive_api_fast.py"), "/content/drive_api_fast.py"], check=True)
        subprocess.run(["colab", "upload", "-s", SESSION_NAME, str(SCRIPTS_DIR / "prewarm_models.py"), "/content/prewarm_models.py"], check=True)
        print("   ✅ Archivos transferidos a la VM.")

        # 3-4. Ejecutar descarga y subida EN PRIMER PLANO dentro de colab exec
        # Mantiene el kernel constantemente BUSY (evita reason="pruned" por kernel IDLE)
        print(f"📥 [3/4] Ejecutando prewarm_models.py {target} en primer plano (kernel BUSY)...", flush=True)
        fg_code = f"""
import subprocess
import threading
import time
import queue

q = queue.Queue()
proc = subprocess.Popen(
    ["python3", "-u", "/content/prewarm_models.py", {target!r}],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

def _reader():
    for line in proc.stdout:
        q.put(line)
    q.put(None)

threading.Thread(target=_reader, daemon=True).start()

t0 = time.time()
done_reading = False
while not done_reading or proc.poll() is None:
    try:
        item = q.get(timeout=15)
        if item is None:
            done_reading = True
        else:
            print(item, end="", flush=True)
    except queue.Empty:
        if proc.poll() is None:
            print(f"[kernel-busy heartbeat @ {{int(time.time() - t0)}}s]", flush=True)

rc = proc.wait()
print(f"PREWARM_EXIT_CODE:{{rc}}", flush=True)
if rc != 0:
    raise RuntimeError(f"prewarm_models.py exited with code {{rc}}")
"""
        proc_exec = subprocess.run(
            ["colab", "exec", "-s", SESSION_NAME, "--timeout", "180"],
            input=fg_code,
            text=True,
            check=True,
        )
        print("   ✅ Ejecución en primer plano finalizada.", flush=True)

        # 5. Verificación final de archivos en Drive directamente vía Drive API v3
        print("\n🔍 [4/4] Verificando presencia de modelos en Google Drive vía Drive API v3...")
        try:
            if str(SCRIPTS_DIR) not in sys.path:
                sys.path.insert(0, str(SCRIPTS_DIR))
            import drive_api_fast

            repo_map = {
                "qwen4_t1": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                "qwen4-t1": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                "qwen4_t3": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                "qwen4-t3": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                "qwen4_cyber": "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
                "qwen4-cyber": "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
                "qwen4": "unsloth/Qwen4-35B-A3B-GGUF",
                "qwen4-35b": "unsloth/Qwen4-35B-A3B-GGUF",
            }
            repo_id = repo_map.get(target.lower())
            if repo_id is None and "qwen" in target.lower():
                repo_id = "unsloth/Qwen3.8-27B-GGUF"

            client = drive_api_fast.DriveAPIClient(conf_path=RCLONE_CONF)
            entries = client.list_model_files(repo_id=repo_id)
            print(f"   📁 Archivos confirmados en Caché Drive ({repo_id or 'all'}):")
            for entry in entries:
                rel_p = entry.get("rel_path", entry.get("name", ""))
                if any(ext in rel_p for ext in [".gguf", "refs", "blobs"]):
                    sz = int(entry.get("size") or 0)
                    print(f"      {sz:>13,d}  {rel_p}")
        except Exception as e:
            print(f"   ⚠️ No se pudo verificar directamente en Drive: {e}")

    except Exception as e:
        print(f"\n❌ Error durante el proceso de pre-warm: {e}")

    finally:
        # Zero-Waste: Apagar la sesión
        print(f"\n🛑 Apagando y liberando sesión CPU '{SESSION_NAME}' (Zero-Waste Policy)...")
        try:
            subprocess.run(["colab", "stop", "-s", SESSION_NAME], check=True)
            print("   ✅ Sesión detenida con éxito.")
        except Exception as e:
            print(f"   ⚠️ Error al detener sesión: {e}")

        final_balance, final_rate = get_colab_balance()
        t_total = time.time() - t_start
        print(f"⏱️ Tiempo total de ejecución: {t_total:.1f}s ({t_total/60:.2f} min)")
        if initial_balance is not None and final_balance is not None:
            spent = round(initial_balance - final_balance, 4)
            print(f"💰 CUs gastadas: {spent} CU (Consumo actual en reposo: {final_rate}/hr)")

if __name__ == "__main__":
    main()
