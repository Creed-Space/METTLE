# Delegated action verification: proposed research delta

**Status:** candidate for offline evaluation. [Version 1](delegation_v1.md) remains frozen. This document proposes no credential or access rule. The SQLite comparison tests a subset of these requirements.

## What a future adopter would have to observe

1. Preserve the origin, exact start, action, edge, intended beneficiary, observed channel, release and grant generation before delivery. A replacement request gets its own attempt. Transport retries use the same attempt. Never infer the initiator from the responder. Keep independently authorised child edges distinct.
2. Resolve an enrolled publication domain for the stable (parent, edge) obligation. Across all permitted sites it needs a single decision authority or an equivalent proved exclusion mechanism. An incomplete reservation is pending. Changing route or restoring a file must not issue another obligation.
3. Serialize withdrawal, transfer and admission at the last irreversible step. Revalidate the exact release, permission generation, writer file incarnation, currently admitted destination and live reservation while excluding supersession through the effect commit. Save the event, receiver, beneficiary, initiating attempt and spent record together where atomicity is actually available. Separate commits require an explicit uncertain interval.
4. If an acknowledgement is lost, query the original destination using the same attempt. Reassignment needs proof of non-execution and irrevocable exclusion of the previous writer. Silence, timeout, a later route, an empty local ledger and an unsigned reconstruction are insufficient. Keep prior claims open. Never offset them with new work.
5. Capture the native commit groups on the actual writer, including the base and required prefix. Retain verification evidence before allowing log reuse. For overlapping readers, acquire a real snapshot while the first reader still holds the intended file. A reader on an old file can be historically correct throughout a route change.
6. Give separate answers for the following. Attach the evidence version and observation time to each answer. Superseding an assessment preserves the original record.

| Result | Minimum support | Withhold when |
|---|---|---|
| Attributed execution | Unique original winner, correct attempt, source, permission, beneficiary and exact event | Crossed or absent cause; more than one possible winner |
| Visible delivery | Actual intended destination exposes the same operation and receipt | File or beneficiary differs, or job is invisible there |
| Historical continuity | Original base and all required committed prefixes across applicable restore operations | An interval is missing or a digest is unsupported |
| Proven break | One authentic contradictory event or other sufficient positive evidence | Contradiction itself is unverified |
| Independent judgement | Worker request observed before enforcement, assessed against available evidence | Only an effect, collaborator’s judgement or reconstructed story survives |

A verified break can coexist with an incomplete history. A verified past posting can coexist with an absent current result. Missing delivery alone grants no right to spend again. Resolve machine-verifiable disputes from surviving records and preserve an explicit unknown otherwise. Let unrelated work proceed only under its own valid grant.

## Assumptions the present candidate does not discharge

The study allocates a separate bank per parent and keys its decision table by edge. It tests participant compliance with a shared lock, a Boolean permission and an expected edge label. It does not supply a distributed coordinator, validate a signed lease, compare a full authority generation at every write, or prove an external beneficiary's identity. The writer readback arm is observational. The route check is preflight. The two-site recovery exercise starts both policies from the same initial decision records. A committed receipt in a local file alone cannot establish uniqueness elsewhere.

If every participating holder can be restored to the same earlier state, even a correct common decision algorithm can see identical inputs after different physical histories. Any stronger claim needs an explicit surviving independent observation and tested coverage of its restore boundary. The study cannot grant that assumption. In its absence, label the historic claim unresolved. An unexplained shared restore can also be undetectable, so an implementation relying on such an envelope must state that residual risk.

## Adoption decision

Retain only the disaggregated scorecard, rollback counterexamples and conformance fixtures for research. The candidate fails unconditional safety under shared rollback and full current-delivery availability under movement. Keep the twelve-suite public contract unchanged.
