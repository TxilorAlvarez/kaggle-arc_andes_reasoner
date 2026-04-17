from __future__ import annotations
import numpy as np

def solve_arrow_opposite_first_non7(task):
    def predict(grid):
        arr = np.array(grid, dtype=int)

        pts2 = np.argwhere(arr == 2)
        pts6 = np.argwhere(arr == 6)

        if len(pts2) != 1 or len(pts6) == 0:
            return None

        mr, mc = map(int, pts2[0])
        avg_r = float(np.mean(pts6[:, 0]))
        avg_c = float(np.mean(pts6[:, 1]))

        dr = avg_r - mr
        dc = avg_c - mc

        sdr = 0 if dr == 0 else (1 if dr > 0 else -1)
        sdc = 0 if dc == 0 else (1 if dc > 0 else -1)

        sdr *= -1
        sdc *= -1

        if sdr == 0 and sdc == 0:
            return None

        out = arr.copy()
        r, c = mr, mc

        while True:
            r += sdr
            c += sdc
            if not (0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]):
                break
            if int(out[r, c]) != 7:
                out[r, c] = 7
                return out.tolist()

        return None

    # Validate on train
    train = task.get("train", [])
    train_preds = []
    for ex in train:
        pred = predict(ex["input"])
        if pred is None or pred != ex["output"]:
            return None
        train_preds.append(pred)

    # Generate test predictions
    test = task.get("test", [])
    test_preds = []
    for t in test:
        pred = predict(t["input"])
        if pred is None:
            return None
        test_preds.append(pred)

    return {
        "train_predictions": train_preds,
        "test_predictions": test_preds,
    }
