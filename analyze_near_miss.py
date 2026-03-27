import json

with open('submission_fase53.json') as f:
    sub = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    sol = json.load(f)

solved = set()
for tid, truth_list in sol.items():
    if tid not in sub:
        continue
    preds = sub[tid]
    for i, truth in enumerate(truth_list):
        p1 = preds[i].get('attempt_1', [])
        p2 = preds[i].get('attempt_2', [])
        if p1 == truth or p2 == truth:
            solved.add(tid)

# Analizar near-misses
near_miss = []
for tid, truth_list in sol.items():
    if tid in solved or tid not in sub:
        continue
    preds = sub[tid]
    for i, truth in enumerate(truth_list):
        p1 = preds[i].get('attempt_1', [])
        t_rows = len(truth)
        t_cols = len(truth[0]) if truth else 0
        p_rows = len(p1)
        p_cols = len(p1[0]) if p1 else 0
        if t_rows == p_rows and t_cols == p_cols and p1 != truth:
            diff = sum(1 for r in range(t_rows) for c in range(t_cols) if p1[r][c] != truth[r][c])
            total_px = t_rows * t_cols
            pct_diff = diff * 100 / total_px if total_px > 0 else 100
            near_miss.append((tid, diff, total_px, pct_diff))

near_miss.sort(key=lambda x: x[3])

print("TOP 30 NEAR-MISSES (mas cerca de resolver):")
print(f"{'Task':<12} {'Diff_px':<10} {'Total_px':<10} {'Pct_diff':<8}")
print("=" * 42)
for tid, diff, total, pct in near_miss[:30]:
    print(f"{tid:<12} {diff:<10} {total:<10} {pct:<8.1f}")

print("\nDistribucion:")
ranges = [(0, 5), (5, 10), (10, 25), (25, 50), (50, 100)]
for lo, hi in ranges:
    count = sum(1 for _, _, _, p in near_miss if lo <= p < hi)
    print(f"  {lo}-{hi}% diff: {count} tareas")
