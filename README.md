# Vendor contract review agent

A first-pass compliance review for vendor MSAs and DPAs. The agent extracts clauses, audits them against a playbook, screens the counterparty through the OpenSanctions API, drafts redlines, and routes the case to a human. It does not make legal decisions. A qualified human stays accountable for every decision.

## Business problem and stakeholders

| Stakeholder        | Need                                                                   |
| ------------------ | ---------------------------------------------------------------------- |
| Procurement        | Fast, predictable turnaround on routine contracts                      |
| Legal counsel      | Evidence-backed findings with exact citations; control over exceptions |
| Compliance officer | Sanctions candidates and data-protection issues never slip through     |
| Executive sponsor  | Measurable time saved without added risk                               |

## Safety decision table

| Condition                                                                    | Outcome                                            |
| ---------------------------------------------------------------------------- | -------------------------------------------------- |
| Non-overridable rule fails (for example DPA-002)                             | REJECTED; only REJECT is allowed                   |
| Sanctions not clear                                                          | Human review; only a compliance officer can decide |
| Critical violation or incomplete coverage                                    | Human review                                       |
| Deal value at or above the review threshold, with findings                   | Human review                                       |
| Deal value at or above the auto-approval ceiling                             | Human review (never auto-approved)                 |
| Clean, complete coverage, below the ceiling, sanctions clear                 | AUTO_APPROVED                                      |
| Dependency failure or invalid model output (after one retry per model stage) | FAILED; no approval                                |

## Architecture

```mermaid
flowchart LR
    X[Extractor] --> AU[Specialist auditors]
    X --> S[Sanctions screener]
    AU --> RG{Risk gate}
    S --> RG
    RG -->|clean| AP[AUTO_APPROVED]
    RG -->|redlines| D[Drafter and critic]
    D --> HI[Human review interrupt]
    RG -->|hard block| RJ[REJECTED]
    HI --> NR[NEGOTIATION_READY, APPROVED or REJECTED]
```

LLMs assess, code decides: models extract, audit, draft and critique, while deterministic Python validates every output and chooses every route.

## More information

- [Executive brief](./docs/executive-brief.md)
- [Technical report](./docs/technical-report.md)
- [Future improvements](./docs/future_improvements.md)

# License

Copyright (c) 2026 Mohamed Elkady. All Rights Reserved. No use, copying, modification, distribution, or reuse of this repository or any of its code is permitted without prior written permission. See [LICENSE](LICENSE).
