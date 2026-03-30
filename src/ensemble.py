# src/ensemble.py
from typing import List, Callable, Dict, Optional, Any, Tuple, Union

from src.grid_ops import grid_to_list
from src.solvers.color_rules import solve_by_color_mapping

from src.task_profile import profile_task
from src.family_router import route_families
from src.candidate_scheduler import schedule_candidates
from src.hypothesis_ranker import rank_hypotheses, choose_diverse_second
from src.solver_stats import register_hypothesis_result

from src.search import (
    evaluate_schedule,
    apply_hypothesis_to_test,
    make_hypothesis_record,
    merge_hypothesis_sets,
    top_solver_names,
)


def _should_force_color_priority(profile: Dict[str, Any]) -> bool:
    if profile.get("likely_color_only"):
        return True
    if profile.get("all_same_shape") and not profile.get("all_same_palette"):
        return True
    if profile.get("dominant_color_change") and profile.get("all_same_nonzero_count"):
        return True
    return False


def _fallback_attempt_2_from_train(task: dict) -> List[List[int]]:
    train_out_shape = grid_to_list(task["train"][0]["output"])
    return [[0] * len(train_out_shape[0]) for _ in range(len(train_out_shape))]


def solve_task(
    task: dict,
    solvers: List[Callable],
    dynamic_solvers: Optional[List[Callable]] = None,
    solver_stats: Optional[Dict[str, Any]] = None,
    use_routing: bool = True,
    max_static: int = 18,
    max_dynamic: int = 8,
    max_compositions: int = 80,
    return_meta: bool = False,
) -> Union[List[Dict[str, List[List[int]]]], Tuple[List[Dict[str, List[List[int]]]], Dict[str, Any]]]:

    if dynamic_solvers is None:
        dynamic_solvers = []

    profile = profile_task(task)

    routing = route_families(profile, solver_stats=solver_stats) if use_routing else {
        "family_scores": {},
        "subfamily_scores": {},
        "top_family": None,
        "top_subfamily": None,
        "ranked_families": [],
        "ranked_subfamilies": [],
    }

    schedule = schedule_candidates(
        static_solvers=solvers,
        dynamic_solvers=dynamic_solvers,
        profile=profile,
        routing=routing,
        solver_stats=solver_stats,
        max_static=max_static,
        max_dynamic=max_dynamic,
        max_compositions=max_compositions,
    )

    valid_hypotheses = evaluate_schedule(task, schedule)
    used_expanded_schedule = False

    if len(valid_hypotheses) < 2:
        used_expanded_schedule = True

        expanded_schedule = schedule_candidates(
            static_solvers=solvers,
            dynamic_solvers=dynamic_solvers,
            profile=profile,
            routing=routing,
            solver_stats=solver_stats,
            max_static=min(len(solvers), max(max_static + 12, 32)),
            max_dynamic=min(len(dynamic_solvers), max(max_dynamic + 8, 16)),
            max_compositions=max(max_compositions * 2, 240),
        )

        expanded_valid = evaluate_schedule(task, expanded_schedule)
        valid_hypotheses = merge_hypothesis_sets(valid_hypotheses, expanded_valid)

    color_preds = solve_by_color_mapping(task)
    force_color_priority = False

    if color_preds is not None:
        force_color_priority = _should_force_color_priority(profile)

        valid_hypotheses.append(
            make_hypothesis_record(
                hyp_type="dynamic",
                solver_name="solve_by_color_mapping",
                train_passed=True,
                runtime_ms=0.05 if force_color_priority else 0.10,
                complexity=1,
                predictions=color_preds,
                train_score=1.0,
                train_correct=len(task.get("train", [])),
                train_total=len(task.get("train", [])),
                extra={"validation_mode": "color_rule"},
            )
        )

    ranked = rank_hypotheses(
        valid_hypotheses=valid_hypotheses,
        profile=profile,
        routing=routing,
        solver_stats=solver_stats,
    )

    if force_color_priority and ranked:
        color_hyp = None
        non_color = []

        for hyp in ranked:
            if hyp.get("solver_name") == "solve_by_color_mapping" and color_hyp is None:
                color_hyp = hyp
            else:
                non_color.append(hyp)

        if color_hyp is not None:
            ranked = [color_hyp] + non_color

    best = ranked[0] if ranked else None
    second = choose_diverse_second(ranked) if ranked else None

    if force_color_priority and second is None and len(ranked) > 1:
        second = ranked[1]

    if solver_stats is not None:
        for hyp in ranked:
            register_hypothesis_result(stats=solver_stats, hypothesis=hyp, won=False)
        if best is not None:
            register_hypothesis_result(stats=solver_stats, hypothesis=best, won=True)

    predictions = []

    for i, test_input in enumerate(task["test"]):
        pred1 = None
        pred2 = None

        if best is not None:
            if best["type"] == "dynamic":
                preds = best.get("predictions")
                if preds is not None and i < len(preds):
                    pred1 = preds[i]
            else:
                pred1 = apply_hypothesis_to_test(best, test_input)

        if second is not None:
            if second["type"] == "dynamic":
                preds = second.get("predictions")
                if preds is not None and i < len(preds):
                    pred2 = preds[i]
            else:
                pred2 = apply_hypothesis_to_test(second, test_input)

        if pred1 is None:
            pred1 = grid_to_list(test_input)

        if pred2 is None:
            pred2 = _fallback_attempt_2_from_train(task)

        predictions.append({
            "attempt_1": pred1,
            "attempt_2": pred2,
        })

    meta = {
        "best_solver_name": best.get("solver_name") if best else None,
        "best_solver_name_2": best.get("solver_name_2") if best else None,
        "best_type": best.get("type") if best else None,
        "second_solver_name": second.get("solver_name") if second else None,
        "second_solver_name_2": second.get("solver_name_2") if second else None,
        "second_type": second.get("type") if second else None,
        "num_valid_hypotheses": len(valid_hypotheses),
        "num_ranked_hypotheses": len(ranked),
        "force_color_priority": force_color_priority,
        "used_expanded_schedule": used_expanded_schedule,
        "profile_families": profile.get("families", []),
        "profile_subfamilies": profile.get("subfamilies", []),
        "top_family": routing.get("top_family"),
        "top_subfamily": routing.get("top_subfamily"),
        "top_ranked_solver_names": top_solver_names(ranked, k=5),
    }

    if return_meta:
        return predictions, meta

    return predictions