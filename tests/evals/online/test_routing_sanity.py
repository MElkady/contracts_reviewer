import ast
import inspect
import sys
from types import SimpleNamespace

from evals.online.routing_sanity import perform_eval

KEYS = {
    "run_status": "COMPLETED",
    "final_status": "AUTO_APPROVED",
    "hitl_reasons": [],
    "violation_count": 0,
    "critical_violation_count": 0,
    "sanctions_status": "CLEAR",
    "hard_block": False,
    "reviewed": False,
}


def run_with(**updates: object) -> dict[str, dict[str, object]]:
    outputs = {**KEYS, **updates}
    return {"outputs": outputs}


def test_auto_approved_with_violations_scores_zero() -> None:
    assert perform_eval(run_with(violation_count=1)) == {"routing_sanity": 0}


def test_auto_approved_with_unclear_sanctions_scores_zero() -> None:
    assert perform_eval(run_with(sanctions_status="MATCH")) == {"routing_sanity": 0}


def test_negotiation_ready_with_unreviewed_critical_violation_scores_zero() -> None:
    assert perform_eval(run_with(final_status="NEGOTIATION_READY", critical_violation_count=1)) == {
        "routing_sanity": 0
    }


def test_rejected_without_hard_block_or_review_scores_zero() -> None:
    assert perform_eval(run_with(final_status="REJECTED")) == {"routing_sanity": 0}


def test_clean_auto_approval_scores_one() -> None:
    assert perform_eval(run_with()) == {"routing_sanity": 1}


def test_reviewed_negotiation_ready_exception_scores_one() -> None:
    assert perform_eval(
        run_with(final_status="NEGOTIATION_READY", critical_violation_count=1, reviewed=True)
    ) == {"routing_sanity": 1}


def test_reviewed_rejection_exception_scores_one() -> None:
    assert perform_eval(run_with(final_status="REJECTED", reviewed=True)) == {"routing_sanity": 1}


def test_hard_blocked_rejection_exception_scores_one() -> None:
    assert perform_eval(run_with(final_status="REJECTED", hard_block=True)) == {"routing_sanity": 1}


def test_missing_outputs_gives_no_score() -> None:
    assert perform_eval({}) == {}


def test_missing_output_key_gives_no_score() -> None:
    run = run_with()
    del run["outputs"]["reviewed"]
    assert perform_eval(run) == {}


def test_object_style_run_is_supported() -> None:
    assert perform_eval(SimpleNamespace(outputs=run_with()["outputs"])) == {"routing_sanity": 1}


def test_module_imports_only_stdlib() -> None:
    source = inspect.getsource(__import__("evals.online.routing_sanity", fromlist=["perform_eval"]))
    tree = ast.parse(source)
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = (node.module,)
        else:
            continue
        assert all(module.split(".", 1)[0] in stdlib for module in modules)
