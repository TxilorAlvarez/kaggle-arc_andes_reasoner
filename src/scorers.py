import json

def score_submission(submission_path: str, solutions_path: str):
    with open(submission_path, 'r') as f: sub = json.load(f)
    with open(solutions_path, 'r') as f: sol = json.load(f)
    
    correct = 0
    total = 0
    for task_id, task_sols in sol.items():
        if task_id not in sub: continue
        preds = sub[task_id]
        for i, truth in enumerate(task_sols):
            total += 1
            p1 = preds[i].get('attempt_1', [])
            p2 = preds[i].get('attempt_2', [])
            
            if p1 == truth or p2 == truth:
                correct += 1
                
    score_pct = (correct / total) * 100 if total > 0 else 0
    print(f"🏆 SCORE LOCAL ANDES REASONER: {correct}/{total} correctas ({score_pct:.2f}%)")