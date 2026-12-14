# ==============================================================================
# SERVIDOR LLAMA-SERVER EN GOOGLE COLAB - JARVIS (TIER 2: NVIDIA L4 24 GB VRAM)
# Especialidad: Desarrollo Agéntico Profesional (OpenCode), SWE Bench y Razonamiento
# ==============================================================================
import subprocess
import time
import re
import os
import sys
import glob
import shutil
from pathlib import Path

# Registro del instante exacto de inicio del script
T_SCRIPT_GLOBAL_START = time.time()

def _load_drive_api_fast():
    candidates = [
        Path("/content/drive_api_fast.py"),
        Path("/content/scripts-collab/drive_api_fast.py"),
    ]
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent / "drive_api_fast.py")
    spec_file = next((p for p in candidates if p.exists()), None)
    if spec_file and str(spec_file.parent) not in sys.path:
        sys.path.insert(0, str(spec_file.parent))
    try:
        import drive_api_fast
        return drive_api_fast
    except Exception:
        return None

# ------------------------------------------------------------------------------
# 0. Selector de Modelos Tier 2 (Optimizados para 24 GB VRAM)
# ------------------------------------------------------------------------------
MODELO_ELEGIDO = os.environ.get("COLAB_MODEL_TIER2", "1")

# Interruptor de Persistencia en Google Drive (Caché Permanente de Modelos GGUF)
# Si es True: descarga desde Drive API v3 (8 streams Range) si existe rclone.conf, o usa /content/drive en Colab interactivo
# Si es False: descarga directa desde Hugging Face a disco local efímero
USE_GOOGLE_DRIVE_CACHE = os.environ.get("USE_GOOGLE_DRIVE_CACHE", "1").lower() in ("1", "true", "yes")
_DRIVE_API_MOD = _load_drive_api_fast() if USE_GOOGLE_DRIVE_CACHE else None
_DRIVE_CONF_PATH = _DRIVE_API_MOD.find_rclone_conf() if _DRIVE_API_MOD else None

if USE_GOOGLE_DRIVE_CACHE:
    drive_mount_path = Path("/content/drive")
    my_drive = drive_mount_path / "MyDrive"

    if _DRIVE_API_MOD and _DRIVE_CONF_PATH:
        print(f"✅ Drive API v3 headless lista (8 streams HTTP Range, sin rclone/FUSE) usando {_DRIVE_CONF_PATH}")
    elif not my_drive.exists() and sys.stdin.isatty():
        try:
            from google.colab import drive
            print("\n💾 Intentando conectar Google Drive nativo...")
            drive.mount(str(drive_mount_path))
        except Exception:
            pass

    if my_drive.exists():
        hf_cache_dir = my_drive / "ColabModelsCache" / "huggingface"
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_cache_dir)
        print(f"✅ Google Drive conectado: Caché HF persistente en {hf_cache_dir}")
    elif not (_DRIVE_API_MOD and _DRIVE_CONF_PATH):
        print("⚠️ No se encontró rclone.conf ni montaje Drive. Usando fallback Hugging Face local.")
        USE_GOOGLE_DRIVE_CACHE = False



CATALOGO_MODELOS = {
    "1": {
        "repo": "Abiray/Huihui-Qwen3.6-35B-A3B-abliterated-GGUF",
        "file": "Huihui-Qwen3.6-35B-A3B-abliterated-Q3_K_M.gguf",
        "alias": "qwen3.6-35b-a3b:uncensored",
        "desc": "⚡ Huihui Qwen 3.6 35B-A3B MoE (Abliterated / Cero Filtros / 128k ctx - ~70 tok/s)",
        "context": "131072"
    },
    "2": {
        "repo": "mradermacher/Qwen3.8-35B-A3B-Distill-i1-GGUF",
        "file": "Qwen3.8-35B-A3B-Distill.i1-IQ4_XS.gguf",
        "alias": "qwen3.8-35b-a3b:moe",
        "desc": "⚡ Qwen 3.8 35B-A3B MoE Distill (2026 / Alta Velocidad ~70 tok/s - 32k ctx)",
        "context": "32768"
    },
    "3": {
        "repo": "Jackrong/Qwopus3.8-27B-Coder-Flash-GGUF:Q4_K_M",
        "file": None,
        "alias": "qwopus3.8-coder:27b",
        "desc": "💻 Qwopus 3.8 27B Coder Flash (Qwen + Claude Opus Merge - 64k ctx)",
        "context": "65536"
    },
    "4": {
        "repo": "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF:Q4_K_M",
        "file": None,
        "alias": "qwen3.8-uncensored-rvn:27b",
        "desc": "🛡️ Qwen 3.8 27B Heretic RVN (Doble Pasada Abliterated / Cero Filtros - 64k ctx)",
        "context": "65536"
    },
    "5": {
        "repo": "mradermacher/gemma-4-31B-it-ARA-heretic-GGUF",
        "file": "gemma-4-31B-it-ARA-heretic.Q4_K_M.gguf",
        "alias": "gemma4-abliterated:31b",
        "desc": "💎 Gemma 4 31B ARA Heretic (Abliterated / Cero Filtros / 32k ctx - ~52 tok/s)",
        "context": "32768"
    },
    "6": {
        "repo": "unsloth/Qwen3.8-27B-GGUF",
        "file": "Qwen3.8-27B-UD-Q4_K_M.gguf",
        "alias": "qwen3.8-27b:q4",
        "desc": "⚡ Qwen 3.8 27B UD Q4_K_M (SOTA High-Precision / 32k ctx - Tier 2 L4)",
        "context": "32768"
    },
    "7": {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "file": "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        "alias": "qwen4-35b-a3b:iq3",
        "desc": "⚡ Qwen 4 35B-A3B MoE UD-IQ3_S (Day-Zero b12977 / 32k ctx - Tier 2 L4)",
        "context": "32768",
        "extra_args": ["-ot", ".*per_layer.*=CPU"]
    },
    "8": {
        "repo": "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
        "file": "Qwen4-35B-A3B-Cyber-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "mmproj": "mmproj-Qwen4-35B-A3B-BF16.gguf",
        "alias": "qwen4-35b-a3b-cyber:iq3",
        "desc": "⚡ Qwen4 35B-A3B Cyber MoE GSQ-RCO-IQ3_XXS (b13132 / 262k ctx + Vision - Tier 2 L4)",
        "context": "262144",
        "extra_args": ["-ot", ".*per_layer.*=CPU"]
    }
}

CFG_MODELO = CATALOGO_MODELOS.get(MODELO_ELEGIDO, CATALOGO_MODELOS["1"])
REPO_MODELO = CFG_MODELO["repo"]
ARCHIVO_MODELO = CFG_MODELO["file"]
ALIAS_MODELO = CFG_MODELO["alias"]
DESCRIPCION = CFG_MODELO["desc"]
CONTEXT_TOKENS = os.environ.get("COLAB_CONTEXT_TOKENS", CFG_MODELO["context"])

print("=" * 75)
print("🚀 GOOGLE COLAB LLAMA-SERVER | JARVIS (TIER 2: NVIDIA L4 24 GB VRAM)")
print(f"🎯 Modelo activo:      {DESCRIPCION}")
print(f"📦 Repositorio GGUF:   {REPO_MODELO}")
if ARCHIVO_MODELO:
    print(f"📄 Archivo específico: {ARCHIVO_MODELO}")
print(f"📏 Ventana contexto:   {int(CONTEXT_TOKENS):,} tokens")
print("=" * 75)

# ------------------------------------------------------------------------------
# 1. Verificación de GPU NVIDIA
# ------------------------------------------------------------------------------
print("🔍 1/4 Verificando GPU NVIDIA...")
try:
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True
    ).strip()
    print(f"🎮 GPU Detectada: {gpu_info}")
except Exception:
    print("\n" + "!" * 75)
    print("❌ ERROR: No se detectó ninguna GPU NVIDIA activa.")
    print("En Colab ve a: Entorno de ejecución -> Cambiar tipo de entorno -> L4 GPU")
    print("!" * 75 + "\n")
    sys.exit(1)

# ------------------------------------------------------------------------------
# 2. Limpieza de Procesos Previos
# ------------------------------------------------------------------------------
print("🧹 Limpiando procesos previos y liberando VRAM...")
subprocess.run("pkill -9 -f llama-server || true", shell=True)
subprocess.run("pkill -9 cloudflared || true", shell=True)
time.sleep(1)

# ------------------------------------------------------------------------------
# 3. Descargar Túnel Cloudflared
# ------------------------------------------------------------------------------
if not Path("/usr/local/bin/cloudflared").exists():
    print("📦 2/4 Descargando cliente de túnel Cloudflare...")
    subprocess.run(
        "wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared",
        shell=True,
        check=True
    )

# ------------------------------------------------------------------------------
# 4. Descargar Binarios Precompilados Oficiales de llama-server + CUDA Runtime
# ------------------------------------------------------------------------------
print("📦 3/4 Verificando motor de inferencia llama.cpp con CUDA 12.8...")
LLAMA_TAG = os.environ.get("LLAMA_TAG", "b13132")
BIN_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"

subprocess.run("mkdir -p /opt/llama", shell=True, check=True)

if not Path("/opt/llama/llama-server").exists():
    print("   -> Descargando binarios llama-server...")
    subprocess.run(f"curl -sL {BIN_URL} | tar -xzf - -C /opt/llama --strip-components=1", shell=True, check=True)
    subprocess.run("chmod +x /opt/llama/llama-server", shell=True, check=True)

if not Path("/opt/llama/libcublas.so.12").exists():
    print("   -> Descargando runtime CUDA cuBLAS...")
    subprocess.run(f"curl -sL {CUDA_URL} | tar -xzf - -C /opt/llama --strip-components=1", shell=True, check=True)

# ------------------------------------------------------------------------------
# 5. Configurar Enlace Dinámico de Librerías CUDA
# ------------------------------------------------------------------------------
compat_dirs = glob.glob("/usr/local/cuda*/compat")
nvidia_dirs = ["/opt/llama", "/usr/lib64-nvidia", "/usr/local/cuda/lib64"] + compat_dirs
os.environ["LD_LIBRARY_PATH"] = ":".join(nvidia_dirs) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["PATH"] = f"/opt/llama:{os.environ.get('PATH', '')}"

# ------------------------------------------------------------------------------
# 6. Lanzar llama-server con Aceleración GPU Real (Puerto 8899)
# ------------------------------------------------------------------------------
Path("/tmp/llama_slots").mkdir(parents=True, exist_ok=True)

# Resolver modelo en Google Drive (vía Drive API v3 con 8 streams Range, sin rclone) o montaje nativo
model_local_path = None
if USE_GOOGLE_DRIVE_CACHE and ARCHIVO_MODELO:
    if _DRIVE_API_MOD and _DRIVE_CONF_PATH:
        model_local_path = _DRIVE_API_MOD.download_model_files(
            repo_id=REPO_MODELO,
            archivo_modelo=ARCHIVO_MODELO,
            local_base_dir="/content/local_models",
            conf_path=_DRIVE_CONF_PATH,
        )

    if not model_local_path and "HF_HOME" in os.environ:
        repo_base = REPO_MODELO.split(":")[0]
        repo_snapshots = Path(os.environ["HF_HOME"]) / "hub" / f"models--{repo_base.replace('/', '--')}" / "snapshots"
        if repo_snapshots.exists():
            for snap_dir in sorted(repo_snapshots.iterdir(), reverse=True):
                cand = snap_dir / ARCHIVO_MODELO
                if cand.exists() and cand.stat().st_size > 1024 * 1024:
                    m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", cand.name)
                    if m_split:
                        total_shards = int(m_split.group(2))
                        all_shards_ok = all(
                            (cand.parent / re.sub(r"-\d{5}-of-\d{5}\.gguf$", f"-{idx:05d}-of-{total_shards:05d}.gguf", cand.name)).exists()
                            for idx in range(1, total_shards + 1)
                        )
                        if all_shards_ok:
                            model_local_path = str(cand)
                            break
                    else:
                        model_local_path = str(cand)
                        break

    if model_local_path and model_local_path.startswith("/content/drive/MyDrive/"):
        cand_path = Path(model_local_path)
        local_stage_dir = Path("/content/local_models") / cand_path.parent.name
        local_stage_file = local_stage_dir / cand_path.name
        m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", cand_path.name)
        if m_split:
            total_shards = int(m_split.group(2))
            files_to_copy = [
                re.sub(r"-\d{5}-of-\d{5}\.gguf$", f"-{idx:05d}-of-{total_shards:05d}.gguf", cand_path.name)
                for idx in range(1, total_shards + 1)
            ]
        else:
            files_to_copy = [cand_path.name]

        if not all((local_stage_dir / fname).exists() for fname in files_to_copy):
            local_stage_dir.mkdir(parents=True, exist_ok=True)
            print(f"📥 Copiando {len(files_to_copy)} archivo(s) del modelo desde montaje Drive a NVMe local ({local_stage_dir})...", flush=True)
            t_cp = time.time()
            all_ok = True
            for fname in files_to_copy:
                dest_file = local_stage_dir / fname
                if dest_file.exists():
                    continue
                try:
                    shutil.copy2(cand_path.parent / fname, dest_file)
                except Exception:
                    all_ok = False
                    break
            if all_ok and local_stage_file.exists():
                print(f"   ✅ Copia a NVMe local completada en {time.time() - t_cp:.1f}s", flush=True)
                model_local_path = str(local_stage_file)
            else:
                print("   ⚠️ Falló copia a NVMe; usando montaje FUSE directo.", flush=True)
        else:
            model_local_path = str(local_stage_file)

# Fallback rápido a NVMe local vía huggingface_hub si no está en Drive (si falla, llama-server -hf)
if not model_local_path and ARCHIVO_MODELO:
    try:
        repo_base = REPO_MODELO.split(":")[0]
        local_dl_dir = Path("/content/local_models") / repo_base.replace("/", "--")
        local_dl_dir.mkdir(parents=True, exist_ok=True)
        m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", ARCHIVO_MODELO)
        if m_split:
            total_shards = int(m_split.group(2))
            files_to_dl = [
                re.sub(r"-\d{5}-of-\d{5}\.gguf$", f"-{idx:05d}-of-{total_shards:05d}.gguf", ARCHIVO_MODELO)
                for idx in range(1, total_shards + 1)
            ]
        else:
            files_to_dl = [ARCHIVO_MODELO]

        local_target_file = local_dl_dir / ARCHIVO_MODELO
        if not all((local_dl_dir / f).exists() for f in files_to_dl):
            print(f"📥 Descargando {len(files_to_dl)} archivo(s) directamente a NVMe local ({local_dl_dir})...", flush=True)
            try:
                from huggingface_hub import hf_hub_download
            except ImportError:
                subprocess.run("pip install -q huggingface_hub", shell=True, check=True)
                from huggingface_hub import hf_hub_download
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            for fname in files_to_dl:
                if not (local_dl_dir / fname).exists():
                    print(f"   ⬇️ Descargando {fname}...", flush=True)
                    hf_hub_download(repo_id=repo_base, filename=fname, local_dir=str(local_dl_dir))
        if all((local_dl_dir / f).exists() for f in files_to_dl):
            model_local_path = str(local_target_file)
    except Exception as exc_hf:
        print(f"⚠️ Fallback hf_hub_download falló ({exc_hf}); delegando descarga a llama-server -hf.", flush=True)

mmproj_local_path = None
mmproj_name = CFG_MODELO.get("mmproj")
if mmproj_name and os.environ.get("COLAB_DISABLE_MMPROJ", "0") != "1":
    repo_base = REPO_MODELO.split(":")[0]
    mmproj_dir = Path("/content/local_models") / repo_base.replace("/", "--")
    mmproj_dir.mkdir(parents=True, exist_ok=True)
    mmproj_target = mmproj_dir / mmproj_name
    if not mmproj_target.exists() and USE_GOOGLE_DRIVE_CACHE and _DRIVE_API_MOD and _DRIVE_CONF_PATH:
        try:
            _DRIVE_API_MOD.download_model_files(
                repo_id=repo_base,
                archivo_modelo=mmproj_name,
                local_base_dir="/content/local_models",
                conf_path=_DRIVE_CONF_PATH,
            )
        except Exception as exc_dm:
            print(f"⚠️ mmproj no encontrado en Drive ({exc_dm}); probando Hugging Face...", flush=True)
    if not mmproj_target.exists():
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            subprocess.run("pip install -q huggingface_hub", shell=True, check=True)
            from huggingface_hub import hf_hub_download
        try:
            hf_hub_download(repo_id=repo_base, filename=mmproj_name, local_dir=str(mmproj_dir))
        except Exception as exc_hm:
            print(f"⚠️ No se pudo descargar mmproj ({exc_hm}); continuando sin visión.", flush=True)
    if mmproj_target.exists():
        mmproj_local_path = str(mmproj_target)
        print(f"   👁️  Visión multimodal activada: {mmproj_local_path}")

print(f"\n⚙️  4/4 Iniciando llama-server ({ALIAS_MODELO}) con {CONTEXT_TOKENS} tokens...")
server_cmd = [
    "/opt/llama/llama-server",
    "--alias", ALIAS_MODELO,
    "--host", "0.0.0.0",
    "--port", "8899",
    "-ngl", "99",
    "-c", str(CONTEXT_TOKENS),
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--flash-attn", "on",
    *(["--mmproj", mmproj_local_path] if mmproj_local_path else ["--no-mmproj"]),
    "-np", "2",
    "--kv-unified",
    "--cont-batching",
    "--cache-reuse", "256",
    "--slot-save-path", "/tmp/llama_slots",
    "--jinja",
    "--chat-template-kwargs", '{"enable_thinking": false}'
]

if model_local_path:
    print(f"   💾 Cargando directamente desde caché Drive: {model_local_path}")
    server_cmd.extend(["-m", model_local_path])
else:
    server_cmd.extend(["-hf", REPO_MODELO])
    if ARCHIVO_MODELO:
        server_cmd.extend(["-hff", ARCHIVO_MODELO])

extra_args_env = os.environ.get("COLAB_LLAMA_EXTRA_ARGS", "").strip()
if extra_args_env:
    import shlex
    server_cmd.extend(shlex.split(extra_args_env))
elif CFG_MODELO.get("extra_args"):
    server_cmd.extend(CFG_MODELO["extra_args"])

t_deps_done = time.time()
t_inicio = t_deps_done
t_descarga_fin = None
t_carga_tensores = None
ready = False

def launch_and_wait(cmd):
    global t_descarga_fin, t_carga_tensores
    t_descarga_fin = None
    t_carga_tensores = None
    is_ready = False
    logs_tail = []

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    for line in proc.stdout:
        line_clean = line.strip()
        logs_tail.append(line_clean)
        if len(logs_tail) > 80:
            logs_tail.pop(0)

        # 1. Detección de progreso de descarga desde Hugging Face
        if any(k in line for k in ["downloading from", "common_download_file", "downloading"]):
            print(f"   📥 {line_clean}", flush=True)

        # 2. Detección de inicio de carga en memoria (fin de descarga o hit en caché)
        if any(k in line for k in ["llama_model_loader", "loaded meta data", "llm_load_vocab"]) and t_descarga_fin is None:
            t_descarga_fin = time.time()
            seg_descarga = t_descarga_fin - t_inicio
            if seg_descarga < 3.0:
                print(f"   📦 Modelo verificado en caché local ({seg_descarga:.2f}s - sin re-descarga)", flush=True)
            else:
                print(f"   ✅ Descarga completada desde Hugging Face en {seg_descarga:.1f}s", flush=True)

        # 3. Detección de carga de capas en GPU, buffers y KV Cache
        if any(k in line for k in ["ggml_cuda", "offloaded", "load_tensors", "compute buffer", "kv self size", "fit"]):
            print(f"   🚀 {line_clean}", flush=True)

        # 4. Extracción de métrica interna de carga de llama.cpp (ms)
        match_load = re.search(r"load time\s*=\s*([\d\.]+)\s*ms", line)
        if match_load:
            t_carga_tensores = float(match_load.group(1)) / 1000.0
            print(f"   ⚡ Carga pura de tensores (llama.cpp): {t_carga_tensores:.2f}s", flush=True)

        # 5. Detección de errores
        if "error" in line.lower() or "invalid" in line.lower() or "out of memory" in line.lower():
            print(f"   ⚠️ {line_clean}", flush=True)

        # 6. Detección de servidor activo
        if "HTTP server listening" in line or "listening on" in line:
            is_ready = True
            break

    return proc, is_ready, "\n".join(logs_tail)

server_proc, ready, startup_log = launch_and_wait(server_cmd)

if (not ready or server_proc.poll() is not None) and MODELO_ELEGIDO == "7":
    if any(k in startup_log.lower() for k in ["out of memory", "cudamalloc", "failed to allocate", "unrecognized", "invalid argument"]):
        print("\n⚠️ Reintentando arranque de Qwen4 con --fit on + override PLE a CPU RAM...", flush=True)
        subprocess.run("pkill -9 -f llama-server || true", shell=True)
        time.sleep(1)
        retry_cmd = list(server_cmd)
        if "--fit" not in retry_cmd:
            retry_cmd.extend(["--fit", "on"])
        t_inicio = time.time()
        server_proc, ready, startup_log = launch_and_wait(retry_cmd)

t_fin = time.time()
tiempo_total = t_fin - t_inicio

if not ready or server_proc.poll() is not None:
    print("\n❌ Error crítico: llama-server no pudo iniciar.")
    print(startup_log)
    sys.exit(1)

# Reporte estructurado de métricas de tiempo
t_vram = (t_fin - t_descarga_fin) if t_descarga_fin else tiempo_total
seg_descarga = (t_descarga_fin - t_inicio) if t_descarga_fin else 0.0

print("\n" + "─" * 75)
print("⏱️  MÉTRICAS DE TIEMPO DE CARGA:")
if seg_descarga < 3.0:
    print(f"   • 📦 Verificación en Caché:     {seg_descarga:.2f} s (Hit en caché)")
else:
    print(f"   • 📥 Descarga Hugging Face:     {seg_descarga:.1f} s")
print(f"   • 🧠 Carga a VRAM y KV Cache:   {t_vram:.1f} s")
if t_carga_tensores:
    print(f"   • ⚡ Lectura de Tensores GPU:   {t_carga_tensores:.2f} s")
print(f"   • 🏁 Tiempo Total Preparación:  {tiempo_total:.1f} s")
print("─" * 75)

# ------------------------------------------------------------------------------
# 7. Apertura de Túnel Cloudflare HTTPS
# ------------------------------------------------------------------------------
print("\n🌐 Abriendo túnel seguro Cloudflare hacia tu entorno local...")
tunnel = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://localhost:8899", "--http-host-header", "localhost:8899"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True
)

url_encontrada = None
t_tunnel_ready = None

for line in tunnel.stdout:
    match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
    if match:
        url_encontrada = match.group(0)
        t_tunnel_ready = time.time()
        break

if not url_encontrada:
    print("❌ No se pudo obtener la URL de Cloudflare.")
else:
    t_end = t_tunnel_ready if t_tunnel_ready else time.time()
    t_deps = t_deps_done - T_SCRIPT_GLOBAL_START
    t_descarga = (t_descarga_fin - t_deps_done) if t_descarga_fin else 0.0
    t_vram = (t_fin - t_descarga_fin) if t_descarga_fin else (t_fin - t_deps_done)
    t_tunnel = (t_end - t_fin)
    t_total_global = t_end - T_SCRIPT_GLOBAL_START

    mins, secs = divmod(t_total_global, 60)
    fmt_total = f"{int(mins)}m {secs:.1f}s" if mins > 0 else f"{secs:.1f}s"

    print("\n" + "=" * 75)
    print("✅ ¡SERVIDOR LISTO CON GPU NVIDIA L4!")
    print(f"🧠 Modelo:        {ALIAS_MODELO}")
    print(f"📏 Contexto:      {int(CONTEXT_TOKENS):,} tokens (Flash Attention + Q4 KV Cache)")
    print(f"🔗 URL del Túnel: {url_encontrada}")
    print("─" * 75)
    print("⏱️  TELEMETRÍA DE ARRANQUE COMPLETO (Script Start ➔ Conexión Lista):")
    print(f"   • ⚙️  Preparación y dependencias:        {t_deps:.1f} s")
    if t_descarga < 3.0:
        print(f"   • 📦 Verificación en Caché Local:      {t_descarga:.2f} s (Hit en caché)")
    else:
        print(f"   • 📥 Descarga Hugging Face:            {t_descarga:.1f} s")
    print(f"   • 🚀 Alocación en VRAM y KV Cache:     {t_vram:.1f} s")
    if t_carga_tensores:
        print(f"   • ⚡ Lectura de Tensores (llama.cpp):  {t_carga_tensores:.2f} s")
    print(f"   • 🌐 Negociación de Túnel Cloudflare:  {t_tunnel:.1f} s")
    print(f"   • 🏁 TIEMPO TOTAL HASTA DISPONIBILIDAD: {t_total_global:.1f} s ({fmt_total})")
    print("=" * 75)
    print("\n👉 EN LA TERMINAL DE TU WORKSTATION / LAPTOP, EJECUTA:\n")
    print(f"   colab-connect {url_encontrada}")
    print("\n" + "=" * 75)

# Drenar continuamente stdout/stderr de llama-server y cloudflared en segundo plano
# Evita que el buffer de 64 KB del pipe de Linux se llene tras ~70-85 turnos y bloquee write() en llama-server
import threading

def _drain_pipe(pipe, log_path):
    try:
        with open(log_path, "a", encoding="utf-8", errors="ignore") as f:
            for line in pipe:
                f.write(line)
    except Exception:
        pass

threading.Thread(target=_drain_pipe, args=(server_proc.stdout, "/tmp/llama-server.log"), daemon=True).start()
threading.Thread(target=_drain_pipe, args=(tunnel.stdout, "/tmp/cloudflared.log"), daemon=True).start()

try:
    while True:
        time.sleep(60)
except KeyboardInterrupt:
    print("\n🛑 Servidor detenido.")
