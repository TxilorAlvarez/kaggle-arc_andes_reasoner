import json
import sys

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def analyze_errors(submission_path, solutions_path):
    sub = load_json(submission_path)
    sol = load_json(solutions_path)
    
    total_failed = 0
    cat_dim_match = 0
    cat_should_resize = 0
    
    print("🔍 INICIANDO ANÁLISIS DE ERRORES (ANDES REASONER) 🔍")
    print("-" * 50)
    
    for task_id, truths in sol.items():
        if task_id not in sub: continue
        preds = sub[task_id]
        
        for i, truth in enumerate(truths):
            p1 = preds[i].get('attempt_1', [])
            
            # Si acertamos, la ignoramos en este análisis
            if p1 == truth:
                continue
                
            total_failed += 1
            
            # Análisis 1: ¿Acertamos al menos en el tamaño de la grilla?
            truth_h, truth_w = len(truth), len(truth[0]) if truth else 0
            pred_h, pred_w = len(p1), len(p1[0]) if p1 else 0
            
            if truth_h == pred_h and truth_w == pred_w:
                cat_dim_match += 1
            else:
                # El tamaño es incorrecto. 
                # ¿Era una tarea donde el input y output original tenían distinto tamaño?
                # Como p1 (fallback) suele copiar el tamaño del input, esto indica 
                # que nos faltó un solver de Crop o Resize.
                cat_should_resize += 1

    print(f"❌ Tareas falladas analizadas: {total_failed}")
    print(f"📐 1. Tamaño correcto, colores incorrectos (Near Miss): {cat_dim_match} tareas")
    print(f"✂️  2. Fallo de redimensionamiento (Necesita Crop/Scale): {cat_should_resize} tareas")
    print("-" * 50)
    
    pct_near_miss = (cat_dim_match / total_failed) * 100 if total_failed else 0
    print(f"💡 CONCLUSIÓN: El {pct_near_miss:.1f}% de tus fallos ya tienen el tamaño correcto.")
    print("   -> SUGERENCIA: Necesitamos componer solvers (ej. Rotar + Mapear Color).")

if __name__ == "__main__":
    analyze_errors("local_submission.json", "data/train/arc-agi_training_solutions.json")