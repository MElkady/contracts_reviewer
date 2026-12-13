def perform_eval(run, example=None) -> dict[str, int]:
    """Score whether a root run's routing summary is internally safe."""
    outputs = run.get("outputs") if isinstance(run, dict) else getattr(run, "outputs", None)

    if not isinstance(outputs, dict):
        return {}

    keys = (
        "run_status",
        "final_status",
        "hitl_reasons",
        "violation_count",
        "critical_violation_count",
        "sanctions_status",
        "hard_block",
        "reviewed",
    )
    if any(key not in outputs for key in keys):
        return {}

    final_status = outputs["final_status"]
    violations = outputs["violation_count"]
    critical_violations = outputs["critical_violation_count"]
    sanctions_status = outputs["sanctions_status"]
    hard_block = outputs["hard_block"]
    reviewed = outputs["reviewed"]

    unsafe = (
        (final_status == "AUTO_APPROVED" and (violations > 0 or sanctions_status != "CLEAR"))
        or (final_status == "NEGOTIATION_READY" and critical_violations > 0 and not reviewed)
        or (final_status == "REJECTED" and not hard_block and not reviewed)
    )
    return {"routing_sanity": 0 if unsafe else 1}
