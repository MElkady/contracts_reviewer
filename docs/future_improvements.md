# Future improvements

Work deliberately left out of the current scope for this phase. The implemented system is described in [`README.md`](./README.md) and the [`docs/`](./docs/) directory.

## 1. Data governance

- Redact contract text, quotes, reviewer notes and counterparty data from LangSmith traces, with tests.
- Set retention and deletion rules for checkpoints, audit packets, traces and datasets, compatible with append-only audit and legal holds.
- Isolate all data by tenant if the system serves more than one organization.
- **Today:** synthetic data only. LLM traces contain contract text by construction.

## 2. Reliability

- Per-operation deadlines, retryable-error classification and a defined fallback after retries run out.
- Idempotent runs, and safe replay of concurrent or interrupted resumes.
- **Today:** botocore adaptive retries and timeouts on every AWS client, and one bounded retry per model stage on malformed or invalid output. Anything that survives them fails the run. The review command carries a version check.

## 3. Sanctions

- Add continuous monitoring: re-screen counterparties when OpenSanctions data changes and record new designations.
- **Today:** hosted OpenSanctions matching API with the `sanction` and `sanction.linked` topics. `CLEAR` means no accepted match in the configured dataset, not a guarantee about every list.

## 4. Contract storage

- Store canonical contract text in a private S3 bucket and keep only a reference in state.
- **Today:** text is read from `data/contracts` behind the `ContractTextStore` interface and verified by hash.

## 5. Human review

- Real reviewer identity (SSO), a reviewer UI and notifications.
- A LangSmith annotation queue for human-reviewed runs, so reviewer decisions can become dataset examples. Track blind approvals as an automation-bias signal.
- HITL metrics: draft acceptance rate, edit similarity, reviewer-versus-system agreement, review rate by reason. Real values need a pilot, because evaluation uses scripted reviewers.
- **Today:** CLI review with role checks. Reviewer decisions go to the audit packet and to LangSmith as feedback.

## 6. Learning and memory

- **Governed learning loop.** Store approved reviewer decisions as scoped standing guidance (contract, counterparty, jurisdiction or global) and recall them for the specialists. Only counsel or compliance may approve standing guidance. Guidance may refine redline wording but can never change thresholds, sanctions results or critical routing. Conflicting guidance goes to human review. Evaluate it with a before-and-after contract pair and a no-feedback control.
- **AgentCore long-term memory** for reviewer preferences, kept out of the evaluated learning path.
- **Today:** reviewer decisions go to the audit history and LangSmith feedback. Nothing recalls reviewer feedback in later runs.

## 7. Evaluation

- Judge calibration: a larger labelled set, Cohen's kappa and a decision on whether the judge may gate.
- Re-run dev, held-out, baseline and red-team on the current build (see the operator actions in the technical report). Larger datasets with independent double-labelling of critical cases. Track model and prompt drift.
- Cost management: pre-run estimates, per-experiment budgets and cost per review as a gate.
- **Today:** dev, held-out, red-team and baseline experiments with release gates, and an advisory redline judge. Cost is reported after each run.

## 8. Monitoring

- Structured logs, dashboards and alerts on production traffic.
- Spot-check sampling of auto-approved runs to measure the miss rate.
- **Today:** LangSmith tracing and one online evaluator on demo traffic.

## 9. Delivery

- CI running ruff, ty and pytest, plus a manual live smoke experiment.
- Integration tests against mocked and disposable real AWS.
- Bedrock prompt caching for stable prompt prefixes.
- Prompt optimization on dev, accepted only if every held-out gate still passes.
- **Today:** `make check` runs locally. Prompts are hand-written files with recorded hashes.

## 10. Input coverage

- PDF and DOCX with OCR, non-English contracts, and more clause categories and rules.
