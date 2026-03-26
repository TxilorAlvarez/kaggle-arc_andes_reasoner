import json
import os
from typing import Dict, Any, List
from dataclasses import dataclass

@dataclass
class Grid:
    grid: List[List[int]]

def load_json(path: str) -> Dict[str, Any]:
    """Carga JSON de ARC."""
    with open(path, 'r') as f:
        return json.load(f)

def parse_task(raw_task: Dict[str, Any]) -> Dict[str, List[dict]]:
    """Parsea task a Grids. Maneja con/sin 'train'."""
    def grid_from_list(g: List[List[int]]) -> Grid:
        return Grid(grid=g)
    
    parsed = {'train': [], 'test': []}
    
    # Train examples (si existen)
    if 'train' in raw_task:
        parsed['train'] = [
            {
                'input': grid_from_list(ex['input']),
                'output': grid_from_list(ex['output'])
            }
            for ex in raw_task['train']
        ]
    
    # Test inputs (siempre)
    if 'test' in raw_task:
        parsed['test'] = [
            grid_from_list(ex['input']) for ex in raw_task['test']
        ]
    
    return parsed

def load_challenges(folder: str) -> Dict[str, Dict[str, List[dict]]]:
    """Carga challenges del folder (busca cualquier *_challenges.json)."""
    if not os.path.exists(folder):
        print(f"❌ Folder {folder} no existe")
        return {}
    
    files = os.listdir(folder)
    if not files:
        print(f"❌ Folder {folder} vacío")
        return {}
    
    challenges_file = None
    for file in files:
        if 'challenges' in file.lower():
            challenges_file = os.path.join(folder, file)
            break
    
    if not challenges_file:
        print(f"❌ No *_challenges.json en {folder}")
        print("Archivos:", files)
        return {}
    
    raw = load_json(challenges_file)
    dataset = {}
    for task_id, raw_task in raw.items():
        dataset[task_id] = parse_task(raw_task)
    
    print(f"✅ Cargados {len(dataset)} tasks de {challenges_file}")
    return dataset