# prototype_rounds: how BSES was found

Reports and protocols of the five prototype rounds (Section 4.2 and Table 4.2 of the thesis), including the ideas that failed.

| File | Round |
| --- | --- |
| `REPORT_round1.md`, `proto_screening.png` | 1: which basic design works |
| `REPORT_round2.md`, `round2_all_versions.png`, `fresh_task_check.png` | 2: five planned changes |
| `REPORT_round3.md`, `es_hypotheses_b50.png`, `es_hypothesis_h3_b150.png` | 3: which job suits the evolution strategy |
| `PROTOCOL_H2_confirmation.md`, `REPORT_H2_confirmation.md`, `h2_confirmation.png` | 4: is the finisher confirmed |
| `PLAN_H4_fast_B1.md`, `DEV_SELECTION_H4.md`, `PROTOCOL_H4.md`, `REPORT_H4_confirmation.md`, `h4_confirmation.png` | 5: a faster fidelity control |

The code of the prototypes is in [reference/](../reference/README.md). The names in the reports (B1, B3, H1 to H4, R2b) are explained in the
reports of the round in which they first appear. The raw runs are in
[results/raw/prototype_runs/](../results/raw/prototype_runs/README.md). Its README explains the file names in the reports and every version
name.

Main command: `python results/raw/prototype_runs/rebuild_table_4_2.py` rebuilds the results of Table 4.2.
