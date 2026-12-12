#!/usr/bin/env python3
"""
Lanzador interactivo de OpenCode conectado a Google Colab Tier 2 (NVIDIA L4).
Provisiona la L4, espera el túnel Cloudflare, escribe opencode.json en el directorio
objetivo, abre OpenCode TUI y garantiza el apagado Zero-Waste al salir.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from run_opencode_tier2_stress import (
    OPENCODE_BIN,
    get_colab_balance,
    provision_and_wait_tier2,
    write_opencode_project_config,
)


def main():
    parser = argparse.ArgumentParser(description="Lanzar OpenCode conectado a Colab Tier 2 (L4)")
    parser.add_argument("--dir", "-d", default=".", help="Directorio del proyecto (default: directorio actual)")
    parser.add_argument("--keep-session", action="store_true", help="No apagar la VM de Colab al cerrar OpenCode")
    args, extra_opencode_args = parser.parse_known_args()

    work_dir = Path(args.dir).resolve()
    if not work_dir.is_dir():
        print(f"❌ El directorio no existe: {work_dir}", file=sys.stderr)
        sys.exit(1)

    session_name = f"oc-t2-{int(time.time())}"
    init_bal, _ = get_colab_balance()
    oc_json = work_dir / "opencode.json"
    had_oc_json = oc_json.exists()
    prev_oc_json = oc_json.read_text(encoding="utf-8") if had_oc_json else None

    try:
        tunnel_url = provision_and_wait_tier2(session_name)
        write_opencode_project_config(work_dir, tunnel_url)
        print(f"🚀 Abriendo OpenCode en {work_dir} (modelo: colab-tier2/qwen4-35b-a3b-cyber:iq3)...")

        env = os.environ.copy()
        env["PATH"] = f"{Path.home() / '.opencode/bin'}:{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
        cmd = [OPENCODE_BIN, str(work_dir), "-m", "colab-tier2/qwen4-35b-a3b-cyber:iq3", *extra_opencode_args]
        subprocess.run(cmd, cwd=str(work_dir), env=env)
    except KeyboardInterrupt:
        print("\n⚠️ Interrumpido por el usuario.")
    finally:
        if prev_oc_json is not None:
            oc_json.write_text(prev_oc_json, encoding="utf-8")
        elif not had_oc_json and oc_json.exists():
            oc_json.unlink()

        if not args.keep_session:
            print(f"\n🛑 [Zero-Waste] Apagando sesión {session_name}...")
            subprocess.run(["colab", "stop", "-s", session_name], check=False)
            fin_bal, fin_rate = get_colab_balance()
            if init_bal is not None and fin_bal is not None:
                print(f"💰 CUs gastadas: {round(init_bal - fin_bal, 4)} | Balance: {fin_bal} CU | Rate: {fin_rate}/hr")
        else:
            print(f"\n⚠️ Sesión conservada activa: {session_name} (recuerda ejecutar: colab stop -s {session_name})")


if __name__ == "__main__":
    main()
