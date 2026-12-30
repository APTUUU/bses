# H4 development phase: selection rule (written before any H4 run)

Code: bses_round4.py, sha256 8c5686b8ffbb85f3.

Candidates (all = R2b core + H2 with B1 changed): H4a fast B1; H4b fast B1 to full; H4c fast B1 to full + full check; H4d B1 to full.
Data: the 7 development tasks, seeds 0-9, B = 50 (the same task-seeds as the saved R2b core + H2 and A1+B1+B3 runs).
Eligible: wins more paired runs than it loses against R2b core + H2 AND against A1+B1+B3 (regret at 50 FFE, as in round 4).
Pick: the eligible candidate with the lowest geometric-mean ratio to the best baseline on the development tasks.
If no candidate is eligible: stop, report, and run no confirmation.
No fresh, new or never-used task is run or looked at in this phase.
