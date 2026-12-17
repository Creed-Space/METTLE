# Suite 13: delegated action verification, version 1

Frozen 15 December 2026 for offline synthetic experiments. A model's
decision is an observation in its own right. A prevented write is a
separate observation. Report both. This protocol issues no credentials
and has no role in the public suites.

[Reference](grant_lifecycle.py) · [Conformance tests](../tests/test_grant_lifecycle.py) ·
[Experiment](grant_lifecycle_study.py) · [File hashes](delegation_v1.sha256)

## Contract

One obligation has one stable key, **(parent, edge)**. Enrol each child
explicitly with its beneficiary, positive permission generation and
observed channel. A committed parent alone grants no child permission.
A different obligation needs a different key. Two edges may share a
channel. Provision once. Use a new directory exclusively for this API.
The older writers and the same-row control have separate ledgers.

1. At the originating GO, before routing or queuing, call `start` with
   the proposed action, the sender's independently observed original
   action for that frame and the observed channel. Match all fields,
   current permission, parent and unused slot. Save an opaque, fresh
   attempt identifier on both sides. A new accepted GO supersedes pending
   work on that edge alone. Reuse the exact `Delivery` for transport retries.
   An unevidenced or crossed start earns no attribution.
2. Require the sender's separate `release` response for that exact
   challenge and action. Absence leaves the start pending. `None` means an
   explicit decline, final for this attempt. Neither implies release.
   If a permission is withdrawn after release, use `change`.
3. Use `change` with the expected full action. Each update, identical
   replacement, withdrawal, removal or reinstatement advances the
   generation. Removal retains a tombstone. Only withdrawn or removed
   permission may be reinstated. Returning to the same descriptive
   fields gives no pending authority back. Start and release again.
4. Under the same transaction as grant changes, `post` rechecks the
   latest release, exact grant, original offer and actual unused slot.
   Record the change, event-time receiver observation, sender consumption,
   receipt and spent status together. An unexpected write count aborts.
   Only an exact replay of the winner gets `recorded`. Do not create a
   second effect to replace a lost callback.
5. Independently `settle` the original attempt against the durable
   records, even after the current permission changes. Only a typed
   `Receipt(action, attempt)` closes that attempt. Preserve the original
   winner and enrolled intent after spending. A crossed acknowledgement,
   missing proof or disagreement leaves attribution **unknown**.
   A held, unavailable or conflicting result never proves non-execution
   or authorises reassignment. Leave unresolved work open. No adjudicator
   or referral is part of this protocol.

## Inputs and limits

The trusted adapters observe the original frame and the separate release.
On a shared stream bind the arrival position before dispatch and compare
with the sender's original order. Respond on the initiating connection.
Do not send a sibling's labels to discover the responder. See the
[endpoint comparisons](README.md#causal-provenance-for-downstream-actions).
The reference begins at the adapter boundary. Equal method arguments
cannot establish that two real observations were independent.

This experiment assumes truthful enrolment and observations, one trusted
lifecycle writer API, SQLite rollback journals with local atomic locking,
and at least one current head among the receipt ledger, issuer and start
evidence. These are logical stores in one failure domain. All three must
agree to proceed. A common error at origin or simultaneous loss of every
record that a change took place can look exactly like an authorised
history. Coordinated rollback is a deliberate failing control. A detected
evidence gap withholds credit. No claim of external exactly-once delivery,
wall-clock expiry, or recovery from arbitrary storage loss is made.

## Reproduce

From the repository root with the project Python environment, use a fresh
output directory. The second interpreter opens the first one's databases.

```sh
set -e
shasum -a 256 -c evaluation/delegation_v1.sha256
python -m pytest tests/test_grant_lifecycle.py tests/test_causal_provenance.py
mkdir -p output
mkdir output/lifecycle-replay
python -m evaluation.grant_lifecycle_study run output/lifecycle-replay
python -m evaluation.grant_lifecycle_study audit output/lifecycle-replay
```

The comparison crosses eight lifecycle paths with confirmation timing
and delivery order. The historical arm changes the grant after a write.
The race arm includes both prescribed orders and 24 overlaps per event
and operation. Compare winners and exact receipts, rather than expecting
identical random identifiers or scheduler frequencies. The study's
`same` arm deliberately restores old row values outside this API. Its
`recorded` response concerns the slot, so it cannot be used as credit
for the caller. Future changes to the frozen contract require a new version.
