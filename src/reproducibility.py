"""
Manifesto de reprodutibilidade do projeto MISO-BR.

Grava `outputs/reproducibility_manifest.json` com:
1. **Ambiente**: versão do Python, sistema, GPU/CUDA (se houver) e versão de cada pacote de
   `requirements.txt` efetivamente instalada (com a fixada ao lado, para mostrar divergências).
2. **Dados**: SHA-256, número de linhas e de bytes dos arquivos brutos e dos splits congelados.
   Qualquer alteração em `data/splits/` muda o hash e é detectada pelos testes.
3. **Checkpoints**: para cada encoder salvo em `models/encoders/<modelo>/<seed>/`, o SHA-256 e o
   tamanho do `model.safetensors` e os metadados do treino (`training_run.json`). Os pesos não
   vão para o Git (`models/` está no .gitignore); o hash permite verificar se um checkpoint
   recebido ou regerado é o mesmo usado nas Fases 2 e 5. Os checkpoints da Fase 6
   (`models/encoders_aplicacao/`) entram à parte, em `app_recipe_checkpoints`.
4. **LLMs**: arquivos de respostas brutas (`outputs/llm_responses/*.jsonl`) com hash e contagem,
   modelo servido e temperatura efetivamente enviada.

Uso: `python -m src.reproducibility` (os hashes dos checkpoints grandes levam alguns segundos).
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from src.config import (
    APP_RECIPE_CHECKPOINTS_DIR,
    ENCODER_CHECKPOINTS_DIR,
    LLM_RESPONSES_DIR,
    OUTPUTS_DIR,
    RAW_MISO_BR_DIR,
    ROOT_DIR,
    SPLITS_DIR,
)

MANIFEST_FILE = OUTPUTS_DIR / "reproducibility_manifest.json"
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_entry(path: Path, count_lines: bool = True) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "path": path.relative_to(ROOT_DIR).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if count_lines:
        with open(path, "rb") as f:
            entry["lines"] = sum(1 for _ in f)
    return entry


def pinned_requirements(path: Path = REQUIREMENTS_FILE) -> dict[str, str]:
    """Pacotes fixados em `requirements.txt` (`nome==versão`)."""
    pins: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)==([^\s#]+)", line)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def environment_info() -> dict[str, Any]:
    packages = {}
    for name, pinned in pinned_requirements().items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        packages[name] = {
            "pinned": pinned,
            "installed": installed,
            "matches": installed is not None and installed.split("+")[0] == pinned.split("+")[0],
        }
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["cudnn_deterministic_note"] = (
            "o fine-tuning em GPU não é bit a bit determinístico mesmo com seed fixa; por isso os "
            "checkpoints e as predições são guardados e verificados por hash"
        )
    except ImportError:
        info["torch_cuda"] = None
    return info


def data_info() -> dict[str, Any]:
    files = sorted(RAW_MISO_BR_DIR.glob("*")) + sorted(SPLITS_DIR.glob("*"))
    return {p.name if p.parent == SPLITS_DIR else f"raw/{p.name}": _file_entry(p) for p in files if p.is_file()}


def checkpoints_info(base_dir: Path = ENCODER_CHECKPOINTS_DIR) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not base_dir.exists():
        return out
    for run_file in sorted(base_dir.glob("*/seed_*/training_run.json")):
        ckpt_dir = run_file.parent
        weights = ckpt_dir / "model.safetensors"
        entry: dict[str, Any] = {"training_run": json.loads(run_file.read_text(encoding="utf-8"))}
        if weights.exists():
            entry["weights"] = _file_entry(weights, count_lines=False)
        out[f"{ckpt_dir.parent.name}/{ckpt_dir.name}"] = entry
    return out


def llm_responses_info() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in sorted(LLM_RESPONSES_DIR.glob("*.jsonl")):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out[path.name] = {
            **_file_entry(path),
            "n_responses": len(records),
            "n_invalid": sum(r.get("label") is None for r in records),
            "served_model": dict(Counter(str(r.get("served_model")) for r in records)),
            "temperature_sent": dict(Counter(str(r.get("temperature_sent")) for r in records)),
        }
    return out


def build_manifest() -> dict[str, Any]:
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "data": data_info(),
        "encoder_checkpoints": checkpoints_info(),
        "app_recipe_checkpoints": checkpoints_info(APP_RECIPE_CHECKPOINTS_DIR),
        "llm_responses": llm_responses_info(),
    }


def save_manifest(path: Path = MANIFEST_FILE) -> dict[str, Any]:
    manifest = build_manifest()
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = save_manifest()
    env = m["environment"]
    mismatched = {k: v for k, v in env["packages"].items() if not v["matches"]}
    print(f"Manifesto gravado em {MANIFEST_FILE.relative_to(ROOT_DIR)}")
    print(f"Python {env['python']} | CUDA {env.get('torch_cuda')} | GPU {env.get('gpu')}")
    print(f"Pacotes fixados divergentes ou ausentes: {mismatched or 'nenhum'}")
    print(f"Checkpoints: {list(m['encoder_checkpoints'])}")
    print(f"Checkpoints da Fase 6: {list(m['app_recipe_checkpoints'])}")
