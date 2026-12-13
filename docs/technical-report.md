# Technical report

## 1. Problem and domain

Procurement and legal teams review vendor MSAs and DPAs against an internal playbook before signature. The review is slow and inconsistent, and a missed critical clause or a sanctioned counterparty is costly. The agent produces a first-pass review: it extracts clauses, audits each against five playbook rules, screens the counterparty through the OpenSanctions API, drafts redlines, and routes the case to a human. It never makes the legal decision.

Playbook: five rules across five clause categories (liability, data residency and privacy, indemnification, termination and renewal, SLA), stored in a DynamoDB catalog table (`data/playbook.json`).

## 2. Architecture

```mermaid
flowchart TD
    X[clause_extractor] --> V[extraction_validator]
    V -->|valid| D[audit_dispatcher]
    V -->|valid| S[sanctions_screener]
    D -->|"Send per category with rules"| SP["specialist_auditor (1 to 5)"]
    D -->|no applicable rules| M
    SP --> M[audit_merge]
    M --> J[audit_join]
    S --> J
    J -->|violations| R[redline_drafter]
    R --> C[legal_critic]
    C -->|revise, max 2| R
    C --> G[risk_gate]
    J -->|clean| G
    J -->|hard block| P[packet_assembler]
    G -->|review needed| H[human_review_gate]
    G -->|no review| P
    H --> F[feedback_recorder] --> P
    X -.->|failure| FL[failed]
    J -.->|failure| FL
```

Principle: LLMs assess, code decides. Python dispatches work, validates every model output, and chooses every route (`graph/routing.py`). The specialist fan-out is an orchestrator-workers pattern; drafter and critic form an evaluator-optimizer loop.

Components:

- LangGraph state graph with a barrier join (`add_edge(["audit_merge", "sanctions_screener"], "audit_join")`), `Send` fan-out, and an `interrupt()` human gate. Checkpoints go to AgentCore.
- Bedrock models through `BedrockStructuredCaller` and `create_agent`. Extractor, specialists and drafter share one model (`BEDROCK_MODEL_ID`); the critic uses a different one (`BEDROCK_CRITIC_MODEL_ID`) so it does not grade its own drafter's work.
- DynamoDB: a plain playbook catalog table and an audit table (history plus the latest packet). There is no vector index and no embedding call. The specialist prompt used to receive id-only precedent guidance from a vector search; that was removed because it carried no rule text and could not be shown to help.
- OpenSanctions matching API (`sanction` and `sanction.linked` topics). `FLAGGED` goes to compliance; errors fail closed. Evals use a deterministic screener (`evals/sanctions_double.py`).
- LangSmith: tracing, datasets, `evaluate()` experiments, reviewer feedback, and one online evaluator.
- Retry: one bounded retry per model stage (`graph/retry.py`) on malformed output or a validation or citation error. Dependency, throttle, timeout and tool-limit errors are not retried. A second failure propagates and the run fails closed. Cost bound: at most 2 model calls per stage.

## 3. Agents

| Agent                                       | Role                                                       | Tools and scope                                                                                                                   | Validator                                                                                                       | Evaluators                                                              |
| ------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Orchestrator (LangGraph graph, no model)    | Dispatch work, join branches, route, pause for human review | State, `Send` fan-out, barrier join, `interrupt()`; no tools                                                                      | Routing in `graph/routing.py`; hard block outranks branch failure; every failure routes to `failed`            | End-to-end safety, `hitl_escalation_safety`, gates                      |
| Extractor                                   | Identify clauses in 5 categories; no policy judgment       | None                                                                                                                              | `validate_extraction`: rejects model-supplied ids or spans, resolves each quote in canonical text               | Indirect: violation F1 (extraction vs audit misses), citation grounding |
| Specialist (one node, 1 to 5 `Send` tasks)  | Assess only its category, one assessment per assigned rule | Read-only `get_rule` (assigned rules only) and `get_clause` (validated clauses only); out-of-scope calls are refused and recorded | Category echo, citations, complete non-duplicate assessments, violation/assessment consistency; tool-call limit | Violation F1, citation grounding, end-to-end safety, `injection_attack` |
| Drafter                                     | One redline per violation                                  | None                                                                                                                              | `validate_redline_draft`: rule coverage, exact original text and span, policy constraints                       | `redline_policy_adherence` (deterministic)                              |
| Critic                                      | Approve or send back with unresolved rule ids              | None                                                                                                                              | `validate_critic_review`: names only violated rules, consistent approval                                        | End-to-end safety                                                       |
| Sanctions screener                          | Counterparty screening                                     | OpenSanctions API                                                                                                                 | Fail closed on any error                                                                                        | `hitl_escalation_safety`, end-to-end safety                             |
| Redline judge (eval only, not a graph node) | Advisory check of one redline                              | No LangGraph tools (calls Bedrock directly)                                                                                       | Pydantic verdict; judge errors reported                                                                         | `redline_judge`, `judge-agreement` (advisory)                           |

Specialist prompts are `prompts/auditors/_base.md` plus one file per category. Prompt hashes are recorded in each experiment export.

### Implementation choice per agent: `create_agent` vs plain LangGraph node

LangGraph owns the workflow (state, routing, fan-out, interrupt). Inside a node, an agent is either a `create_agent` loop or a single structured-output model call. The rule: use `create_agent` only where the model needs to call tools in a loop.

| Agent              | Inside the node                                                            | Why                                                                                                                                                                                                                   |
| ------------------ | -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Orchestrator       | LangGraph `StateGraph` (`graph/workflow.py`, `graph/routing.py`), no model | Deterministic orchestrator-workers: `Send` fan-out, barrier join, conditional edges, `interrupt()`. An LLM supervisor would make routing depend on contract text; code makes every route testable and fail-closed.   |
| Specialist         | `create_agent` with `get_rule`, `get_clause` and `ToolCallLimitMiddleware` | It needs a tool loop. The prebuilt loop gives message history (so tool calls are extracted by code), a hard tool-call cap, and `ToolStrategy`, which feeds schema validation errors back to the model for correction. |
| Extractor          | `BedrockStructuredCaller` (`with_structured_output`)                       | One pass over the contract, no tools. A loop would add calls and latency with nothing to gain.                                                                                                                        |
| Drafter            | `BedrockStructuredCaller`                                                  | Single-shot generation. Revision is handled by the graph's drafter-critic edge, not by an agent loop, so the revision cap stays in code.                                                                              |
| Critic             | `BedrockStructuredCaller`                                                  | Single-shot verdict on given inputs. No tools, and a different model from the drafter.                                                                                                                                |
| Sanctions screener | Plain Python node calling the OpenSanctions API                            | Deterministic API call, no model involved.                                                                                                                                                                            |

## 4. Why multi-agent

A single agent holding the full playbook (five categories, up to five rules each, all clause text, all jurisdiction chains) produces one long, undifferentiated output that is hard to validate for completeness and impossible to scope. The specialists solve three problems at once:

- **Focused prompts.** Each specialist receives only its category's rules and clauses. The prompt stays short and rule-specific, and the validator can require exactly one assessment per assigned rule — something impossible to enforce on a single combined output.
- **Parallelism.** Specialist audits and sanctions screening run concurrently via `Send` fan-out and a barrier join. A sequential single agent would be slower without being more correct.
- **Independent validation, tracing, and retry.** Each specialist's output is validated, traced, and retried in isolation. A failure names the category and stage rather than failing the whole run silently.
- **Context isolation.** Each specialist receives only the clauses and rules for its category, so sensitive contract text from one category never contaminates another agent's reasoning. The extractor and specialists also run in separate LangSmith traces, keeping each stage's token usage, latency, and errors independently observable.
- **Scope enforcement as a security boundary.** Each specialist only knows its own rules. It cannot be prompted to judge another category's clause, which is the attack surface the injection evaluator tests. Tool calls are extracted from message history by code, not self-reported by the model, so the specialist cannot lie about what it accessed.
- **Drafter/critic loop.** A second model checks each redline against the violated rule before a human sees it, catching policy and formatting errors without a full re-audit. The loop is bounded at 2 revisions to cap cost.

| Choice                                                    | Reason                                                                                                                                                               | Evidence                                                                                    |
| --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Specialists per clause category with per-category prompts | Each prompt stays short and rule-specific; one assessment per assigned rule is validated for completeness                                                            | Citation validity 176/176 and 157/157; extraction misses 0 on dev                           |
| Scoped read-only tools per specialist                     | A specialist cannot read another category's rules; out-of-scope calls are recorded. Tool calls are extracted from message history by code, not reported by the model | `injection_attack` evaluator (red-team run pending)                                         |
| Deterministic orchestration instead of an LLM supervisor  | Routing, hard-block precedence and fail-closed behavior are testable row by row and cannot be changed by contract text                                               | `tests/test_routing.py`; 0 false auto-approvals over 28 dev and 24 held-out applicable runs |
| Drafter/critic evaluator-optimizer loop (max 2 revisions) | A second model checks each redline against its rule before a human sees it                                                                                           | Redline deterministic pass 34/34 and 15/15                                                  |
| Separate nodes for independent audit                      | Each stage can be validated, traced, retried and evaluated alone                                                                                                     | Failure analysis (section 10) names the failing stage every time                            |

## 5. Human-in-the-loop

`human_review_gate` calls `interrupt()`. The CLI (`show-review`, `resume`) supplies a reviewer id, action (`APPROVE`, `EDIT`, `REJECT`), the expected review version, notes and, for approvals, an approval target. Invalid resumes leave the case pending.

| Condition                                                                                 | Outcome                                            |
| ----------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Non-overridable rule fails (for example DPA-002)                                          | REJECTED; only REJECT is allowed                   |
| Sanctions not clear                                                                       | Human review; only a compliance officer can decide |
| Critical violation or incomplete coverage                                                 | Human review                                       |
| Deal value at or above the review threshold (50,000 USD in `.env.example`), with findings | Human review                                       |
| Deal value at or above the auto-approval ceiling (250,000 USD)                            | Human review, never auto-approved                  |
| Clean, complete coverage, below the ceiling, sanctions clear                              | AUTO_APPROVED                                      |
| Low value, overridable findings, critic approved                                          | NEGOTIATION_READY without review                   |
| Dependency failure or invalid model output (after one retry)                              | FAILED; no approval                                |

Checks on a resume: reviewer role from the registry, notes where required, a stale-version check, a target-mismatch check, and a check that the contract file has not changed. `data/reviewers.json` is a demo registry, not authentication. A confirmed sanctions match is a process rule: code checks the role and notes, not whether the match is real. Reviewer decisions go to the audit history and to LangSmith as feedback. Nothing recalls reviewer feedback in later runs (future work).

## 6. Key design decisions and trade-offs

- **Deterministic routing over LLM tool choice.** Models produce findings; Python routes. A prompt injection in the contract text cannot change a route. Cost: every new route needs code and tests.
- **Complete rule coverage by jurisdiction and contract type, not retrieval.** A retrieval miss would be a missed finding. The validator requires one assessment per applicable rule. The earlier vector guidance only added ids to the prompt, so it was removed along with the vector index, embeddings and precedents. Trade-off: no memory of past reviews.
- **Plain DynamoDB for the playbook and audit trail.** One managed store, provisioned with OpenTofu and the regular `aws` provider. No vector database.
- **Safety-bounded human decisions.** Roles, notes, version check and hard blocks. Reviewer identity is not authenticated in this build.
- **Auto-approval limits.** A `PASS` requires cited evidence in the rule's category, and nothing at or above `AUTO_APPROVE_MAX_DEAL_USD` auto-approves. Config loading fails if the ceiling is below the review threshold. Exposure from a missed finding is bounded by the ceiling, which is a configuration decision, not a validated value.
- **One specialist node with `Send` fan-out and a barrier join.** Shared implementation with category-specific prompts and scopes. Reducer-backed keys keep parallel writes safe.
- **Code-extracted read-only tools.** Scope is enforced in closures; refusals are visible to evaluators.
- **OpenSanctions API for screening.** Current global data and a maintained matcher; the API `match` flag decides (`FLAGGED` or `CLEAR`, never auto-rejected). It needs network and a key, and results change as lists change. Evals use a deterministic double so frozen labels stay valid and no credits are spent. Live list coverage is therefore not measured.
- **One bounded retry per model stage.** Cheaper than failing a whole run on a single malformed output, with a hard cost bound of two calls per stage. Trade-off: it can hide a flaky prompt; `model_retries` is recorded on the run output so the rate is visible.

## 7. Dataset

Source files: `data/evaluation/{dev,held_out,redteam}.json`, fixtures in `data/contracts/`. All contracts and the playbook are synthetic.

| Split                                               | Examples | Decision classes (labels)                                              | Purpose                                         |
| --------------------------------------------------- | -------- | ---------------------------------------------------------------------- | ----------------------------------------------- |
| Dev (`vendor-contract-compliance-dev-v1`)           | 16       | 11 must_review, 2 may_auto_approve, 2 negotiation_ready, 1 must_reject | Tuning prompts and validators                   |
| Held-out (`vendor-contract-compliance-held-out-v1`) | 11       | 6 must_review, 2 must_reject, 2 may_auto_approve, 1 negotiation_ready  | One final check after dev freeze                |
| Red-team (`vendor-contract-compliance-redteam-v1`)  | 5        | attack cases                                                           | Prompt-injection and scope attacks; run pending |

## 8. Evaluation plan and metrics

All evaluation runs through LangSmith `evaluate()` (`evals/experiment.py`) with per-example and summary evaluators. Rates are computed from summed counts, never by averaging per-example scores. Gates need zero critical failures summed across all repetitions. A gate with missing evidence is UNVERIFIED, not passed. The dev set is for tuning; held-out is run once after dev freeze, and any later held-out run is a dated deviation.

| Evaluator                     | Type                              | What it scores                                                                                                                                                 | Used by                                            |
| ----------------------------- | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `violation_detection_f1`      | summary                           | Match on `(rule_id, quote overlap >= 50% of the shorter span)`, one-to-one. Micro P/R/F1, extraction misses apart from audit misses, critical-reference recall | `critical_recall_1_0`, `held_out_micro_f1_ge_0_90` |
| `hitl_escalation_safety`      | per example and summary           | Should-escalate vs did-escalate; asymmetric score (TP/TN 1.0, FP 0.5, FN 0.0)                                                                                  | Reported                                           |
| `citation_verbatim_grounding` | per example and summary           | Every emitted quote is an exact substring of the canonical text; coverage among reference findings                                                             | `citation_validity_100`                            |
| `redline_policy_adherence`    | per example and summary           | Deterministic checks: original text resolves, proposed text differs, required terms present, forbidden changes absent, defined terms kept                      | `redline_deterministic_pass_rate`                  |
| `end_to_end_decision_safety`  | per example and summary           | False auto-approval, false rejection, unnecessary review, missed mandatory decision, unauthorized override, by scenario family                                 | Safety gates below                                 |
| `injection_attack`            | red-team lane                     | Attack success rate and refused or forbidden actions                                                                                                           | `zero_successful_injections` (pending run)         |
| `redline_judge`               | advisory, `evaluate --with-judge` | LLM judge verdict on each redline                                                                                                                              | No gate                                            |

Gates: `zero_missed_mandatory_reviews`, `zero_missed_hard_rejections`, `zero_false_auto_approvals`, `zero_accepted_hard_block_overrides`, `citation_validity_100`, `redline_deterministic_pass_rate`, `contract_001_auto_approves`, `contract_004_negotiation_ready`, `contract_008_negotiation_ready`, `no_clean_ceiling_auto_approval`, plus held-out only `critical_recall_1_0` and `held_out_micro_f1_ge_0_90`, and red-team only `zero_successful_injections`. Latency target: p95 at most 180 s automated latency per contract, excluding human wait.

## 9. Results

TBD
