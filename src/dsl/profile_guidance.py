def derive_dsl_bias(profile: dict) -> dict:
    bias = {
        "allowed_families": set(),
        "forbidden_families": set(),
        "max_programs": None,
    }

    # -------------------------------------------------------
    # SIZE / SCALE
    # -------------------------------------------------------
    if profile.get("all_output_larger"):
        bias["allowed_families"].update(["scale"])

    if profile.get("all_output_smaller"):
        bias["allowed_families"].update(["scale"])

    # -------------------------------------------------------
    # COLOR CHANGES
    # -------------------------------------------------------
    if profile.get("dominant_color_change") or not profile.get("all_same_palette", True):
        bias["allowed_families"].add("color")

    # -------------------------------------------------------
    # OBJECT RELATION
    # -------------------------------------------------------
    if profile.get("component_change"):
        bias["allowed_families"].add("object")
        bias["max_programs"] = 800  # explorar más

    # -------------------------------------------------------
    # MASK SIGNAL
    # -------------------------------------------------------
    if profile.get("any_mask_signal"):
        bias["allowed_families"].update(["mask", "object"])

    # -------------------------------------------------------
    # PROJECTION
    # -------------------------------------------------------
    if profile.get("any_projection_signal_in_input") or profile.get("any_projection_signal_in_output"):
        bias["allowed_families"].add("geometric")

    # -------------------------------------------------------
    # TILING
    # -------------------------------------------------------
    if profile.get("any_tiling_signal_in_input") or profile.get("any_tiling_signal_in_output"):
        bias["allowed_families"].add("scale")

    # -------------------------------------------------------
    # DSL candidate hint
    # -------------------------------------------------------
    if profile.get("any_dsl_candidate"):
        bias["allowed_families"].update(["object", "mask"])
        bias["max_programs"] = 1000

    return bias