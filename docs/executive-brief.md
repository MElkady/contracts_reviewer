# Executive brief: vendor contract review agent

## Problem

Procurement and legal teams review vendor MSAs and DPAs against an internal playbook before signature. The review is slow, inconsistent, and easy to rush when a deal is urgent.

## What the system does

It produces a first-pass compliance review with cited evidence. It checks each contract against the playbook rules, screens the counterparty against global sanctions lists, proposes redlines for violations, and routes the case to the right human. It does not approve or sign anything on its own when a human decision is needed.

## Workflow

```mermaid
flowchart LR
    A[Contract text] --> B[Extract clauses]
    B --> C[Audit against playbook rules]
    B --> D[Screen counterparty, global OpenSanctions list]
    C --> E{Risk gate}
    D --> E
    E -->|Clean and under ceiling| F[AUTO_APPROVED]
    E -->|Redlines needed| G[Draft and critic loop]
    G --> H[Human review]
    E -->|Hard block| R[REJECTED]
    H --> I[NEGOTIATION_READY, APPROVED or REJECTED]
```

## Guardrails

- Every finding cites an exact quote from the contract. A citation that does not match the text fails the run.
- A contract is auto-approved only when sanctions screening is clear, every rule is assessed, there are no violations, and the deal value is below the configured auto-approval ceiling.
- Deals at or above the configured review threshold with any findings go to a human.
- Non-overridable rules (for example, a DPA that fails the data-residency rule) reject the contract. Reviewers cannot override them.
- A sanctions candidate goes to a compliance officer. Legal counsel cannot decide it.
- A failed or empty screen never produces a clear result, and a failed model step produces no approval.

| Situation                                           | Who decides          |
| --------------------------------------------------- | -------------------- |
| Clean, low value                                    | Automated, no review |
| Findings, or value at or above the review threshold | Legal counsel        |
| Sanctions candidate                                 | Compliance officer   |
| Hard block                                          | Automated rejection  |

The reviewer registry in `data/reviewers.json` is a local file for this demo. It is not production authentication.

## KPIs

### Illustrative savings (assumptions, not measurements)

Nothing in this subsection is measured. It shows how the measured automation rate converts into hours and money once you supply your own inputs.

| Assumption                                         | Value used   | Basis                                                                |
| -------------------------------------------------- | ------------ | -------------------------------------------------------------------- |
| A1. Manual review time per contract                | 90 minutes   | Assumption                                                           |
| A2. Fully loaded analyst cost                      | $75 per hour | Assumption                                                           |
| A3. Share of contracts that need no human decision | 25% to 30%   | Measured on the test sets (above); a production mix may differ a lot |
| A4. Time saved on escalated contracts              | none         | Conservative assumption; reviewers still read the case               |

Formula: hours saved = contracts x automation rate x minutes per contract / 60; cost saved = hours saved x hourly cost; net of model cost = cost saved minus contracts x model cost per run.

Per 1000 contracts: at 25%, 1000 x 0.25 x 90 / 60 = 375 hours, or $28,125, less about $35 of model cost (1000 x $0.035); at 30%, 450 hours or $33,750, less about $30. Illustrative only: it ignores the review time that escalated cases still need, quality sampling of auto-approvals, and adoption costs. Escalated reviews may also get faster because findings arrive with exact quotes and drafted redlines, but this was not measured.

## Limitations

- It is a first-pass review. A qualified human stays accountable for every legal decision. The system demonstrates an architecture and makes no certification claim.
- Live screening uses the hosted OpenSanctions API. The evaluation set uses a deterministic screener, so live list coverage is not measured.
- The evaluation sets are small and the labels were checked by one person.
- Model output can fail validation for a single run. The system fails closed, so a failed run produces no approval.
- Red-team results and numbers for the current build are pending a live run.

Remaining work is in [`future_improvements.md`](./future_improvements.md).
