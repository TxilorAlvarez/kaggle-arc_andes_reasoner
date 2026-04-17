from __future__ import annotations
import numpy as np

def solve_move_toward(task):
    train = task.get("train", [])
    
    for mover_idx in [0, 1]:
        ok = True
        t_preds = []
        for ex in train:
            inp = np.array(ex['input'], dtype=int)
            out = np.array(ex['output'])
            pts = {}
            for r in range(inp.shape[0]):
                for c in range(inp.shape[1]):
                    v = int(inp[r,c])
                    if v != 0:
                        if v not in pts: pts[v] = []
                        pts[v].append((r,c))
            if len(pts) != 2 or any(len(v)!=1 for v in pts.values()):
                ok = False; break
            colors = sorted(pts.keys())
            mover = colors[mover_idx]
            target = colors[1-mover_idx]
            pm, pt = pts[mover][0], pts[target][0]
            dr = 0 if pt[0]==pm[0] else (1 if pt[0]>pm[0] else -1)
            dc = 0 if pt[1]==pm[1] else (1 if pt[1]>pm[1] else -1)
            pred = inp.copy()
            pred[pm[0],pm[1]] = 0
            pred[pm[0]+dr, pm[1]+dc] = mover
            if not np.array_equal(pred, out):
                ok = False; break
            t_preds.append(pred.tolist())
        if not ok: continue
        test_preds = []
        for t in task.get("test", []):
            inp = np.array(t['input'], dtype=int)
            pts = {}
            for r in range(inp.shape[0]):
                for c in range(inp.shape[1]):
                    v = int(inp[r,c])
                    if v != 0:
                        if v not in pts: pts[v] = []
                        pts[v].append((r,c))
            if len(pts) != 2 or any(len(v)!=1 for v in pts.values()):
                return None
            colors = sorted(pts.keys())
            mover = colors[mover_idx]
            target = colors[1-mover_idx]
            pm, pt = pts[mover][0], pts[target][0]
            dr = 0 if pt[0]==pm[0] else (1 if pt[0]>pm[0] else -1)
            dc = 0 if pt[1]==pm[1] else (1 if pt[1]>pm[1] else -1)
            pred = inp.copy()
            pred[pm[0],pm[1]] = 0
            pred[pm[0]+dr, pm[1]+dc] = mover
            test_preds.append(pred.tolist())
        return {"train_predictions": t_preds, "test_predictions": test_preds}
    return None
