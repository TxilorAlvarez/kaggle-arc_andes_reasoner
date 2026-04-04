"""
src/neural/router_model.py

Neural Family Router (NFR)
--------------------------------------

Lightweight multi-class logistic regression
for guiding symbolic solver family routing.

Design goals:
- Tiny
- Deterministic
- JSON weight loading
- No heavy dependencies
- Kaggle-safe (CPU-only)
- Fully explainable

This model does NOT generate outputs.
It only estimates P(family | task_features).
"""

from __future__ import annotations

import json
import math
from typing import List, Dict, Any, Optional


# ============================================================
# Utility functions
# ============================================================

def _softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []
    max_logit = max(logits)
    exps = [math.exp(l - max_logit) for l in logits]
    total = sum(exps)
    if total == 0:
        return [0.0 for _ in exps]
    return [e / total for e in exps]


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ============================================================
# Router Model
# ============================================================

class NeuralFamilyRouter:
    """
    Multiclass logistic regression router.

    weights: matrix [num_families x num_features]
    bias: vector [num_families]
    """

    def __init__(
        self,
        weights: List[List[float]],
        bias: List[float],
        feature_names: List[str],
        family_names: List[str],
    ):
        self.weights = weights
        self.bias = bias
        self.feature_names = feature_names
        self.family_names = family_names

        self.num_families = len(family_names)
        self.num_features = len(feature_names)

        self._validate_dimensions()

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    def _validate_dimensions(self):
        if len(self.weights) != self.num_families:
            raise ValueError("Weights rows must equal number of families.")

        for row in self.weights:
            if len(row) != self.num_features:
                raise ValueError("Each weight row must match number of features.")

        if len(self.bias) != self.num_families:
            raise ValueError("Bias length must equal number of families.")

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    def predict_logits(self, features: List[float]) -> List[float]:
        if len(features) != self.num_features:
            raise ValueError(
                f"Feature length mismatch. "
                f"Expected {self.num_features}, got {len(features)}."
            )

        logits = []
        for w_row, b in zip(self.weights, self.bias):
            logits.append(_dot(w_row, features) + b)
        return logits

    def predict_proba(self, features: List[float]) -> Dict[str, float]:
        logits = self.predict_logits(features)
        probs = _softmax(logits)
        return {
            family: prob
            for family, prob in zip(self.family_names, probs)
        }

    def predict_top_k(self, features: List[float], k: int = 3) -> List[str]:
        probs = self.predict_proba(features)
        sorted_items = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        return [name for name, _ in sorted_items[:k]]

    # --------------------------------------------------------
    # Explainability
    # --------------------------------------------------------

    def feature_importance_for_family(
        self,
        family_name: str,
        features: List[float]
    ) -> Dict[str, float]:
        """
        Returns contribution per feature for a specific family.
        Useful for analysis / paper writeup.
        """
        if family_name not in self.family_names:
            raise ValueError(f"Unknown family: {family_name}")

        idx = self.family_names.index(family_name)
        w_row = self.weights[idx]

        contributions = {}
        for fname, weight, value in zip(self.feature_names, w_row, features):
            contributions[fname] = weight * value

        return contributions


# ============================================================
# Weight Loading
# ============================================================

def load_router_from_json(path: str) -> NeuralFamilyRouter:
    with open(path, "r") as f:
        data = json.load(f)

    required_keys = ["weights", "bias", "feature_names", "family_names"]
    for key in required_keys:
        if key not in data:
            raise ValueError(f"Missing key in router JSON: {key}")

    return NeuralFamilyRouter(
        weights=data["weights"],
        bias=data["bias"],
        feature_names=data["feature_names"],
        family_names=data["family_names"],
    )