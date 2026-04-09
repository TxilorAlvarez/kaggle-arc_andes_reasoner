"""
src/neural/router_model.py

Neural Router Model
-------------------

Lightweight multiclass logistic router for ARC-style symbolic guidance.

Design goals:
- Tiny
- Deterministic
- JSON weight loading
- No heavy dependencies
- Kaggle-safe (CPU-only)
- Fully explainable

This model does NOT generate outputs.
It only estimates probabilities over:
    - solver families
    - solver names
    - DSL primitives
    - optional symbolic parameter buckets

Recommended usage:
- route task -> family
- route task -> candidate solvers
- route task -> candidate DSL primitives
- use predictions to prune symbolic search
"""

from __future__ import annotations

import json
import math
from typing import List, Dict, Any, Optional, Tuple


# ============================================================
# Utility functions
# ============================================================

def _softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []

    max_logit = max(logits)
    exps = [math.exp(x - max_logit) for x in logits]
    total = sum(exps)

    if total <= 0.0:
        return [0.0 for _ in exps]

    return [x / total for x in exps]


def _dot(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Dot product dimension mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def _sorted_top_k(scores: Dict[str, float], k: int) -> List[Tuple[str, float]]:
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


# ============================================================
# Base linear head
# ============================================================

class LinearRouterHead:
    """
    Generic multiclass logistic regression head.

    weights: matrix [num_classes x num_features]
    bias: vector [num_classes]
    class_names: labels for classes
    feature_names: labels for features
    """

    def __init__(
        self,
        weights: List[List[float]],
        bias: List[float],
        feature_names: List[str],
        class_names: List[str],
        head_name: str = "router_head",
    ):
        self.weights = weights
        self.bias = bias
        self.feature_names = feature_names
        self.class_names = class_names
        self.head_name = head_name

        self.num_classes = len(class_names)
        self.num_features = len(feature_names)

        self._validate_dimensions()

    def _validate_dimensions(self) -> None:
        if len(self.weights) != self.num_classes:
            raise ValueError(
                f"[{self.head_name}] weights rows must equal number of classes "
                f"({len(self.weights)} != {self.num_classes})."
            )

        for row in self.weights:
            if len(row) != self.num_features:
                raise ValueError(
                    f"[{self.head_name}] each weight row must match number of features "
                    f"({len(row)} != {self.num_features})."
                )

        if len(self.bias) != self.num_classes:
            raise ValueError(
                f"[{self.head_name}] bias length must equal number of classes "
                f"({len(self.bias)} != {self.num_classes})."
            )

    def predict_logits(self, features: List[float]) -> List[float]:
        if len(features) != self.num_features:
            raise ValueError(
                f"[{self.head_name}] feature length mismatch. "
                f"Expected {self.num_features}, got {len(features)}."
            )

        return [
            _dot(weight_row, features) + bias_value
            for weight_row, bias_value in zip(self.weights, self.bias)
        ]

    def predict_proba(self, features: List[float]) -> Dict[str, float]:
        logits = self.predict_logits(features)
        probs = _softmax(logits)
        return {name: prob for name, prob in zip(self.class_names, probs)}

    def predict_top_k(self, features: List[float], k: int = 3) -> List[str]:
        probs = self.predict_proba(features)
        return [name for name, _ in _sorted_top_k(probs, k)]

    def predict_top_k_with_scores(
        self,
        features: List[float],
        k: int = 3,
    ) -> List[Tuple[str, float]]:
        probs = self.predict_proba(features)
        return _sorted_top_k(probs, k)

    def feature_contributions(
        self,
        class_name: str,
        features: List[float],
    ) -> Dict[str, float]:
        """
        Contribution per feature for a class.
        """
        if class_name not in self.class_names:
            raise ValueError(f"[{self.head_name}] unknown class: {class_name}")

        if len(features) != self.num_features:
            raise ValueError(
                f"[{self.head_name}] feature length mismatch. "
                f"Expected {self.num_features}, got {len(features)}."
            )

        idx = self.class_names.index(class_name)
        weights = self.weights[idx]

        return {
            fname: weight * value
            for fname, weight, value in zip(self.feature_names, weights, features)
        }

    def explain_prediction(
        self,
        features: List[float],
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Explain top-k prediction using class probabilities and feature contributions.
        """
        top_classes = self.predict_top_k_with_scores(features, k=top_k)
        explanation = []

        for class_name, prob in top_classes:
            contributions = self.feature_contributions(class_name, features)
            top_contribs = sorted(
                contributions.items(),
                key=lambda x: abs(x[1]),
                reverse=True,
            )[:10]

            explanation.append({
                "class_name": class_name,
                "probability": prob,
                "top_feature_contributions": top_contribs,
            })

        return {
            "head_name": self.head_name,
            "top_predictions": explanation,
        }


# ============================================================
# Multi-head router model
# ============================================================

class NeuralRouterModel:
    """
    Multi-head lightweight router.

    Heads can include:
    - family_head: predicts transformation family
    - solver_head: predicts solver names
    - primitive_head: predicts DSL primitives
    - parameter_head: predicts parameter buckets (optional)

    This is intentionally shallow and deterministic.
    """

    def __init__(
        self,
        feature_names: List[str],
        family_head: Optional[LinearRouterHead] = None,
        solver_head: Optional[LinearRouterHead] = None,
        primitive_head: Optional[LinearRouterHead] = None,
        parameter_head: Optional[LinearRouterHead] = None,
    ):
        self.feature_names = feature_names
        self.family_head = family_head
        self.solver_head = solver_head
        self.primitive_head = primitive_head
        self.parameter_head = parameter_head

        self._validate_feature_consistency()

    def _validate_feature_consistency(self) -> None:
        heads = [
            self.family_head,
            self.solver_head,
            self.primitive_head,
            self.parameter_head,
        ]

        for head in heads:
            if head is None:
                continue
            if head.feature_names != self.feature_names:
                raise ValueError(
                    f"Feature names mismatch between model and head '{head.head_name}'."
                )

    # --------------------------------------------------------
    # Family routing
    # --------------------------------------------------------

    def predict_family_proba(self, features: List[float]) -> Dict[str, float]:
        if self.family_head is None:
            return {}
        return self.family_head.predict_proba(features)

    def predict_top_families(
        self,
        features: List[float],
        k: int = 3,
    ) -> List[Tuple[str, float]]:
        if self.family_head is None:
            return []
        return self.family_head.predict_top_k_with_scores(features, k=k)

    # --------------------------------------------------------
    # Solver routing
    # --------------------------------------------------------

    def predict_solver_proba(self, features: List[float]) -> Dict[str, float]:
        if self.solver_head is None:
            return {}
        return self.solver_head.predict_proba(features)

    def predict_top_solvers(
        self,
        features: List[float],
        k: int = 5,
    ) -> List[Tuple[str, float]]:
        if self.solver_head is None:
            return []
        return self.solver_head.predict_top_k_with_scores(features, k=k)

    # --------------------------------------------------------
    # Primitive routing (IMPORTANT for DSL search guidance)
    # --------------------------------------------------------

    def predict_primitive_proba(self, features: List[float]) -> Dict[str, float]:
        if self.primitive_head is None:
            return {}
        return self.primitive_head.predict_proba(features)

    def predict_top_primitives(
        self,
        features: List[float],
        k: int = 8,
    ) -> List[Tuple[str, float]]:
        if self.primitive_head is None:
            return []
        return self.primitive_head.predict_top_k_with_scores(features, k=k)

    # --------------------------------------------------------
    # Parameter routing
    # --------------------------------------------------------

    def predict_parameter_proba(self, features: List[float]) -> Dict[str, float]:
        if self.parameter_head is None:
            return {}
        return self.parameter_head.predict_proba(features)

    def predict_top_parameters(
        self,
        features: List[float],
        k: int = 5,
    ) -> List[Tuple[str, float]]:
        if self.parameter_head is None:
            return []
        return self.parameter_head.predict_top_k_with_scores(features, k=k)

    # --------------------------------------------------------
    # Combined symbolic guidance
    # --------------------------------------------------------

    def build_search_guidance(
        self,
        features: List[float],
        family_k: int = 3,
        solver_k: int = 5,
        primitive_k: int = 8,
        parameter_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Build a compact guidance packet for family_router.py / dsl/search.py.

        Suggested use:
        - family_router uses top_families
        - solver_priority uses top_solvers
        - dsl/search.py prioritizes top_primitives
        - parameter prediction narrows candidate arguments
        """
        return {
            "top_families": self.predict_top_families(features, k=family_k),
            "top_solvers": self.predict_top_solvers(features, k=solver_k),
            "top_primitives": self.predict_top_primitives(features, k=primitive_k),
            "top_parameters": self.predict_top_parameters(features, k=parameter_k),
        }

    def explain(
        self,
        features: List[float],
        family_k: int = 3,
        solver_k: int = 5,
        primitive_k: int = 8,
        parameter_k: int = 5,
    ) -> Dict[str, Any]:
        explanation: Dict[str, Any] = {}

        if self.family_head is not None:
            explanation["family_head"] = self.family_head.explain_prediction(
                features, top_k=family_k
            )

        if self.solver_head is not None:
            explanation["solver_head"] = self.solver_head.explain_prediction(
                features, top_k=solver_k
            )

        if self.primitive_head is not None:
            explanation["primitive_head"] = self.primitive_head.explain_prediction(
                features, top_k=primitive_k
            )

        if self.parameter_head is not None:
            explanation["parameter_head"] = self.parameter_head.explain_prediction(
                features, top_k=parameter_k
            )

        return explanation


# ============================================================
# Backward-compatible wrapper
# ============================================================

class NeuralFamilyRouter(NeuralRouterModel):
    """
    Backward-compatible wrapper for old code expecting a family-only router.
    """

    def __init__(
        self,
        weights: List[List[float]],
        bias: List[float],
        feature_names: List[str],
        family_names: List[str],
    ):
        family_head = LinearRouterHead(
            weights=weights,
            bias=bias,
            feature_names=feature_names,
            class_names=family_names,
            head_name="family_head",
        )
        super().__init__(
            feature_names=feature_names,
            family_head=family_head,
            solver_head=None,
            primitive_head=None,
            parameter_head=None,
        )

        self.weights = weights
        self.bias = bias
        self.family_names = family_names
        self.num_families = len(family_names)
        self.num_features = len(feature_names)

    def predict_logits(self, features: List[float]) -> List[float]:
        return self.family_head.predict_logits(features)

    def predict_proba(self, features: List[float]) -> Dict[str, float]:
        return self.predict_family_proba(features)

    def predict_top_k(self, features: List[float], k: int = 3) -> List[str]:
        return [name for name, _ in self.predict_top_families(features, k=k)]

    def feature_importance_for_family(
        self,
        family_name: str,
        features: List[float],
    ) -> Dict[str, float]:
        return self.family_head.feature_contributions(family_name, features)


# ============================================================
# Weight loading
# ============================================================

def _build_head_from_dict(
    data: Dict[str, Any],
    shared_feature_names: List[str],
    key: str,
    default_head_name: str,
) -> Optional[LinearRouterHead]:
    head_data = data.get(key)
    if head_data is None:
        return None

    required_keys = ["weights", "bias", "class_names"]
    for req_key in required_keys:
        if req_key not in head_data:
            raise ValueError(f"Missing key '{req_key}' in head '{key}'.")

    feature_names = head_data.get("feature_names", shared_feature_names)

    return LinearRouterHead(
        weights=head_data["weights"],
        bias=head_data["bias"],
        feature_names=feature_names,
        class_names=head_data["class_names"],
        head_name=default_head_name,
    )


def load_router_from_json(path: str) -> NeuralRouterModel:
    """
    Supports two formats:

    1) Legacy family-only format:
        {
          "weights": ...,
          "bias": ...,
          "feature_names": [...],
          "family_names": [...]
        }

    2) Multi-head format:
        {
          "feature_names": [...],
          "family_head": {
              "weights": ...,
              "bias": ...,
              "class_names": [...]
          },
          "solver_head": {
              "weights": ...,
              "bias": ...,
              "class_names": [...]
          },
          "primitive_head": {
              "weights": ...,
              "bias": ...,
              "class_names": [...]
          },
          "parameter_head": {
              "weights": ...,
              "bias": ...,
              "class_names": [...]
          }
        }
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Legacy format
    legacy_keys = {"weights", "bias", "feature_names", "family_names"}
    if legacy_keys.issubset(data.keys()):
        return NeuralFamilyRouter(
            weights=data["weights"],
            bias=data["bias"],
            feature_names=data["feature_names"],
            family_names=data["family_names"],
        )

    # Multi-head format
    if "feature_names" not in data:
        raise ValueError("Missing 'feature_names' in router JSON.")

    shared_feature_names = data["feature_names"]

    family_head = _build_head_from_dict(
        data, shared_feature_names, "family_head", "family_head"
    )
    solver_head = _build_head_from_dict(
        data, shared_feature_names, "solver_head", "solver_head"
    )
    primitive_head = _build_head_from_dict(
        data, shared_feature_names, "primitive_head", "primitive_head"
    )
    parameter_head = _build_head_from_dict(
        data, shared_feature_names, "parameter_head", "parameter_head"
    )

    if not any([family_head, solver_head, primitive_head, parameter_head]):
        raise ValueError("Router JSON must contain at least one prediction head.")

    return NeuralRouterModel(
        feature_names=shared_feature_names,
        family_head=family_head,
        solver_head=solver_head,
        primitive_head=primitive_head,
        parameter_head=parameter_head,
    )