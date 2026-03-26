import json
import sys
sys.path.insert(0, 'src')
from src.io import load_challenges
from src.perceiver import SemanticPerceiver

print("🧠 INICIANDO SISTEMA DE PERCEPCIÓN SEMÁNTICA (FASE 5)...")

# 1. Cargar datos
train_dataset = load_challenges('data/train')
sub = json.load(open("local_submission.json"))
sol = json.load(open("data/train/arc-agi_training_solutions.json"))

# 2. Encontrar una tarea que fallamos (para dársela al LLM)
tarea_fallida_id = None
for task_id, truths in sol.items():
    if task_id not in sub: continue
    preds = sub[task_id]
    acerto = False
    for i, truth in enumerate(truths):
        if preds[i].get('attempt_1') == truth or preds[i].get('attempt_2') == truth:
            acerto = True
            break
    if not acerto:
        tarea_fallida_id = task_id
        break

if tarea_fallida_id:
    print(f"\n❌ Tarea fallida seleccionada para síntesis de LLM: {tarea_fallida_id}")
    task_data = train_dataset[tarea_fallida_id]
    
    # 3. Generar el Prompt Semántico
    perceiver = SemanticPerceiver()
    prompt = perceiver.generar_prompt_para_llm(task_data, tarea_fallida_id)
    
    print("\n" + "="*60)
    print("PROMPT GENERADO PARA EL LLM (LISTO PARA COPIAR Y PEGAR):")
    print("="*60)
    print(prompt)
    print("="*60)
    
    # Opcional: Guardar en un txt
    with open("prompt_actual.txt", "w") as f:
        f.write(prompt)
    print("\n📁 Prompt guardado en 'prompt_actual.txt'")