# figures: figures of the thesis and the scripts behind them

The PDF files are the original figures of the thesis. The scripts can draw them again from the stored results. **A redrawn figure can have
another font**: the originals use TeX Gyre Heros, and the scripts take another font if it is not installed.
Letters of a wider font can be cut off at the edge of a figure.

| File | Figure | Script |
| --- | --- | --- |
| `fig_intro_ranks.pdf` | 1.1 | `fig_intro.py` |
| `fig_bg_race.pdf` | 2.1 | `fig_background.py` |
| `fig_generation.pdf`, `fig_generation.png` | 3.1 | `fig_generation.tex` (LaTeX). The PNG was made from the PDF |
| `fig_race.pdf` | 3.2 | `fig_race.tex` (LaTeX) |
| `fig_run.pdf` | 3.3 | `fig_run.py` |
| `fig_phases.pdf` | 4.1 | `fig_phases.tex` (LaTeX) |
| `fig_res_differences.pdf`, `fig_res_ranks.pdf`, `fig_res_rank_curve.pdf`, `fig_res_domains.pdf`, `fig_res_rl.pdf`, `fig_res_parts.pdf`, `fig_res_bayes.pdf` | 5.1 to 5.7 | `fig_results.py` |
| `fig_dis_selection.pdf` | 5.8 | `fig_discussion.py` |
| `fig_gpt_budget.pdf`, `fig_gpt_fidelity.pdf` | 6.1, 6.2 | `fig_gpt.py` |
| `fig_par_speedup.pdf`, `fig_par_waiting.pdf` | 7.1, 7.2 | `fig_par.py` |
| `fig_app_tasks_1.pdf` to `fig_app_tasks_4.pdf` | A.1 | `make_appendix.py` |

Shared files: `results_data.py` (regret, tests and ranks from the raw results, written separately from `analysis/`),
`short_trainings.py` (data of Sections 5.9 and 5.10), `make_appendix.py` (tables of the appendix and the supplementary tables),
`figure_style.tex` (look of the drawings).

Main command: `python results/rebuild_tables.py --figures`. The start of each script explains how to call it alone.
