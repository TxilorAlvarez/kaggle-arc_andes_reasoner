import json
import os
from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class Grid:
    grid: List[List[int]]


def load_json(path: str) -> Dict[str, Any]:
    """Carga un archivo JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_grid(g: Any) -> Grid:
    """
    Convierte una lista de listas a Grid.
    Si el formato es inválido, devuelve Grid vacío.
    """
    if not isinstance(g, list):
        return Grid(grid=[])
    out = []
    for row in g:
        if not isinstance(row, list):
            return Grid(grid=[])
        try:
            out.append([int(x) for x in row])
        except Exception:
            return Grid(grid=[])
    return Grid(grid=out)


def parse_task(raw_task: Dict[str, Any]) -> Dict[str, List[dict]]:
    """
    Parsea una task ARC a estructura con objetos Grid.

    Retorna:
    {
        "train": [{"input": Grid, "output": Grid}, ...],
        "test": [{"input": Grid}, ...]
    }
    """
    parsed = {"train": [], "test": []}

    if not isinstance(raw_task, dict):
        return parsed

    if "train" in raw_task and isinstance(raw_task["train"], list):
        parsed["train"] = [
            {
                "input": _safe_grid(ex.get("input")),
                "output": _safe_grid(ex.get("output")),
            }
            for ex in raw_task["train"]
            if isinstance(ex, dict)
        ]

    if "test" in raw_task and isinstance(raw_task["test"], list):
        parsed["test"] = [
            {
                "input": _safe_grid(ex.get("input")),
            }
            for ex in raw_task["test"]
            if isinstance(ex, dict)
        ]

    return parsed


def load_challenges(folder: str) -> Dict[str, Dict[str, List[dict]]]:
    """
    Carga challenges desde un folder.
    Busca cualquier archivo que contenga 'challenges' en el nombre.
    """
    if not os.path.exists(folder):
        print(f"❌ Folder {folder} no existe")
        return {}

    if not os.path.isdir(folder):
        print(f"❌ {folder} no es un directorio")
        return {}

    files = sorted(os.listdir(folder))
    if not files:
        print(f"❌ Folder {folder} vacío")
        return {}

    challenges_file = None
    for file in files:
        if "challenges" in file.lower() and file.lower().endswith(".json"):
            challenges_file = os.path.join(folder, file)
            break

    if not challenges_file:
        print(f"❌ No se encontró archivo *_challenges.json en {folder}")
        print("Archivos:", files)
        return {}

    raw = load_json(challenges_file)
    if not isinstance(raw, dict):
        print(f"❌ JSON inválido en {challenges_file}")
        return {}

    dataset: Dict[str, Dict[str, List[dict]]] = {}
    for task_id, raw_task in raw.items():
        if isinstance(task_id, str):
            dataset[task_id] = parse_task(raw_task)

    print(f"✅ Cargados {len(dataset)} tasks de {challenges_file}")
    return dataset