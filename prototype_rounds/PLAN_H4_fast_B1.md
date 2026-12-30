# Plan: H4 = R2b core + H2 + a faster B1 that can reach full fidelity (draft, not yet frozen)

## Why
R2b core + H2 and A1+B1+B3 tie overall (59:61 pairs, seeds 0-9) but win on different tasks.
A1+B1+B3 wins where cheap levels mislead (mfh*_terrible); R2b core + H2 wins on categorical tasks (nb301).
Likely causes (from code, untested): new B1 reacts slowly (needs tau + SE < 0.3 over 12-36 pairs) and is capped at start level 2;
old B1 reacts after 9 pairs with tau < 0.3. Dataset 1067 shows the same weak spot.

## Change (one switch, fixed before the test)
1. Faster trigger: raise the start level when tau < 0.3 over the last 9+ pairs (old B1 rule); keep the new B1's way back down.
2. Start level may reach 3 (full fidelity): then BSES samples directly at full fidelity (swarm + ES, H2 still on).
3. Agreement also checked against full fidelity: promoted pairs give tau(start level, full fidelity); raise if either tau is low.
Exact rule to settle on DEVELOPMENT tasks only (seeds 0-9), then freeze code + hash.

## Step order
1. Implement as switches in a new module (round-3 code untouched); check that switches off reproduce R2b core + H2 exactly.
2. Develop on the 7 development tasks, seeds 0-9 only. Do not look at fresh, new or 1067 tasks while designing.
3. Write PROTOCOL_H4.md (timestamp + code hash) BEFORE any confirmation run.
4. Confirmation runs: H4, R2b core + H2, A1+B1+B3 on seeds 30-49 (never used).
5. Analyse exactly as the protocol says; figure + report like the H2 round.

## Draft protocol
- Primary (2 tests, Holm): H4 vs R2b core + H2, and H4 vs A1+B1+B3, paired Wilcoxon (zsplit), regret at B = 50.
  Confirmed only if H4 wins more pairs than it loses AND Holm p < 0.05 in BOTH tests.
- Tasks: open decision. Fresh + new tasks (12) were already looked at, and the 1067 weak spot was found on them,
  so a cleaner test adds task instances never used (e.g. more YAHPO iaml/rbv2 instances, picked by a fixed rule before any run).
- Secondary: per-task results; dataset 1067 and mfh*_terrible (descriptive); baselines on the new seeds for the ratio;
  check that H4 does not lose clearly on the categorical tasks (nb301, iaml_super).
- Mechanism: how often and when the start level rises, and how often it reaches full fidelity.
