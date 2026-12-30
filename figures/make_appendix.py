"""Tables and curves of the appendix. The program writes every table from the files of the study, so no number is typed.

It is used as a module: `Appendix(res, out_tables, out_figures, sources)` with
  res       results_data.Results of the raw test runs
  sources   folders: support (task_details.csv, dataset_map.csv, shared_datasets.csv), dev (wilcoxon_vs_S01.csv), and the ones
            named at the functions of Parts C to H
Every function writes tables/app_*.tex (only the rows of a table) or figures/fig_app_*.pdf.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_results as fr
import results_data as rd

LEARNER = {"aknn": "Nearest neighbors", "glmnet": "Elastic net", "rpart": "Decision tree", "ranger": "Random forest",
           "xgboost": "Gradient boosting (XGBoost)", "svm": "Support vector machine", "super": "Choice of the learner"}
FIXED = {"pd1/cifar100_wideresnet_2048": ("WideResNet", "CIFAR-100"), "pd1/imagenet_resnet_512": ("ResNet", "ImageNet"),
         "pd1/lm1b_transformer_2048": ("Transformer", "One Billion Word"), "pd1/translatewmt_xformer_64": ("Transformer", "WMT translation"),
         "jahs_bench_201/cifar10": ("Cell network", "CIFAR-10"), "jahs_bench_201/fashion_mnist": ("Cell network", "Fashion-MNIST"),
         "jahs_bench_201/colorectal_histology": ("Cell network", "Colorectal Histology"),
         "bolt/qwen3_8b_lora/tokens": ("Qwen3 with LoRA", "training tokens"), "bolt/qwen3_8b_lora/model_size": ("Qwen3 with LoRA", "model size")}
FIDELITY = {"repl": "R", "trainsize": "D", "epoch": "E", "tokens": "T", "model_size": "M", "eval_index": "C"}


def esc(s) -> str:
    return re.sub(r"([_%&#])", r"\\\1", str(s))


def num(x, digits=4) -> str:
    """0 stays 0, everything else gets a fixed number of decimals."""
    return "0" if x == 0 else f"{x:.{digits}f}"


def pval(p) -> str:
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}" if p < 0.995 else "1.000"


def two(x) -> str:
    """Two decimals, and a final 5 goes up (2.625 gives 2.63, as in Chapter 5)."""
    return f"{np.floor(abs(x) * 100 + 0.5 + 1e-9) / 100 * np.sign(x):.2f}"


def count(n) -> str:
    return f"{int(n):,}"


class Appendix:
    def __init__(self, res, tables, figures, sources):
        self.res, self.tables, self.figures = res, Path(tables), Path(figures)
        self.src = {k: Path(v) for k, v in sources.items()}
        d = pd.read_csv(self.src["support"] / "task_details.csv", keep_default_na=False)
        m = pd.read_csv(self.src["support"] / "dataset_map.csv", keep_default_na=False)
        self.details = {k: g.set_index("task") for k, g in d.groupby("list")}
        self.datasets = {k: g.set_index("task") for k, g in m.groupby("list")}
        learners = list(LEARNER.values())

        def key(t):
            a, b = self.name(t)
            return (rd.DOMAINS.index(rd.domain(t)), learners.index(a) if a in learners else 0, a, b.lower(), t)
        self.order = sorted(res.tasks, key=key)
        self.number = {t: i + 1 for i, t in enumerate(self.order)}
        assert len(self.order) == 47

    # ------------------------------------------------------------------------------------------ names
    def name(self, task, group="test"):
        """(learner or model, dataset)"""
        if task in FIXED:
            return FIXED[task]
        p = task.split("/")
        if p[0] == "hpo_rl_bench":
            return p[1], p[2].split("-")[0]
        if p[0] == "synthetic":
            return "Hartmann function", f"{p[1][-1]} dimensions, {p[2]} correlation"
        learner = "Fully connected network" if p[1] == "lcbench" else "Cell network" if p[1] == "nb301" else LEARNER[p[1].split("_")[1]]
        return learner, self.datasets[group].loc[task, "dataset_name"]

    def label(self, task, number=True):
        a, b = self.name(task)
        f = task.split("/")[-1]
        extra = f" ({FIDELITY[f]})" if f in ("repl", "trainsize") else ""
        a = {"Support vector machine": "SVM", "Fully connected network": "Network", "Choice of the learner": "Any learner",
             "Gradient boosting (XGBoost)": "XGBoost", "Cell network": "JAHS", "Qwen3 with LoRA": "Qwen3"}.get(a, a)
        b = {"LED-display-domain-7digit": "LED-display", "analcatdata_authorship": "authorship", "banknote-authentication": "banknote",
             "mfeat-morphological": "mfeat-morph."}.get(b, b)
        return (f"{self.number[task]} & " if number else "") + f"{a}, {esc(b)}{extra}"

    def write(self, name, rows):
        (self.tables / f"app_{name}.tex").write_text("% written by figures/make_appendix.py\n" + "\n".join(rows) + "\n", encoding="utf-8")

    def grouped(self, tasks, row, columns, head=lambda d, n: f"\\emph{{{d}}}"):
        """Rows in the order of the paper with one line per domain."""
        out, last = [], None
        for t in tasks:
            d = rd.domain(t)
            if d != last:
                if last:
                    out.append(r"\addlinespace[2pt]")
                out.append(f"\\multicolumn{{{columns}}}{{@{{}}l}}{{{head(d, sum(rd.domain(x) == d for x in tasks))}}} \\\\")
                last = d
            out.append(row(t) + r" \\")
        return out

    # ------------------------------------------------------------------------------------------ Part A
    def task_list(self):
        ids = self.datasets["test"].dataset_id

        def row(t):
            d = self.details["test"].loc[t]
            a, b = self.name(t)
            oml = ids[t] if t.startswith("yahpo") else ""
            numeric = int(d.real) + int(d.integer) + int(d.ordinal)
            assert numeric + int(d.categorical) == int(d.hyperparameters)
            return (f"{self.number[t]} & {a} & {esc(b)} & {oml} & {d.hyperparameters} & {numeric} & {d.categorical} & {d.n_conditional} & "
                    f"{FIDELITY[d.fidelity]}")
        bench = {"Classical learners": "YAHPO Gym", "Tabular deep learning": "LCBench, from YAHPO Gym",
                 "Vision": "33 to 35: JAHS-Bench-201; 36 and 37: PD1", "Language": "38 and 39: BoLT; 40 and 41: PD1",
                 "Reinforcement learning": "HPO-RL-Bench"}
        assert [self.number[t] for t in self.order if t.startswith("pd1")] == [36, 37, 40, 41]
        assert [self.number[t] for t in self.order if t.startswith("jahs")] == [33, 34, 35]
        self.write("tasks", self.grouped(self.order, row, 9, lambda d, n: f"\\emph{{{d}}} ({bench[d]})"))
        hp = self.details["test"].hyperparameters.astype(int)
        return dict(median=hp.median(), categorical=(self.details["test"].categorical.astype(int) > 0).sum(),
                    conditional=(self.details["test"].n_conditional.astype(int) > 0).sum())

    def results(self, budget):
        med = self.res.medians(budget)[rd.MAIN]
        place = med.rank(axis=1, method="min")

        def cell(t, m):
            x = num(med.loc[t, m])
            k = int(place.loc[t, m])
            return f"\\best{'abc'[k - 1]}{{{x}}}" if k <= 3 else f"\\nobest{{{x}}}"
        rows = self.grouped(self.order, lambda t: self.label(t) + " & " + " & ".join(cell(t, m) for m in rd.MAIN), 11)
        mean, _, _ = rd.rank_test(med)
        rows += [r"\midrule", " & Mean rank & " + " & ".join(f"\\nobest{{{two(mean[m])}}}" for m in rd.MAIN) + r" \\"]
        self.write(f"results_{int(budget)}", rows)
        return mean.round(2).to_dict()

    def curves(self, per_page=12):
        ticks = [0, 1e-4, 1e-3, 1e-2, 1e-1, 1]
        for page in range(0, 47, per_page):
            tasks = self.order[page:page + per_page]
            fig, axes = plt.subplots(4, 3, figsize=(6.3, 8.35), sharex=True, sharey=True)
            fig.subplots_adjust(left=0.083, right=0.985, bottom=0.048, top=0.945, hspace=0.235, wspace=0.07)
            for ax, t in zip(axes.flat, tasks):
                for m in rd.MAIN:
                    y = self.res.median_curves["main"][m, t].round(12)
                    show = rd.GRID >= 1
                    if m in ("bses", "smac_mf", "tpe"):
                        style = dict(color=fr.COLORS[m], ls=fr.DASHES.get(m, "-"), lw=1.7 if m == "bses" else 1.15, zorder=6 if m == "bses" else 5)
                    elif m == "random_search":
                        style = dict(color=fr.COLORS[m], ls=(0, (1, 1.1)), lw=1.3, zorder=4)
                    else:
                        style = dict(color="#B9B9B9", lw=0.75, zorder=2)
                    ax.plot(rd.GRID[show], y[show], drawstyle="steps-post", clip_on=False, solid_capstyle="butt", **style)
                a = self.label(t, number=False).replace("\\_", "_")
                ax.set_title(f"{self.number[t]}  {a}", fontsize=7.3, loc="left", pad=2.5, color=fr.INK)
                ax.set_yscale("symlog", linthresh=1e-4, linscale=0.6)
                ax.set(xlim=(0, 50), ylim=(0, 1.15))
                ax.set_yticks(ticks, ["0", "0.0001", "0.001", "0.01", "0.1", "1"])
                ax.yaxis.set_minor_locator(plt.NullLocator())
                ax.set_xticks([0, 10, 20, 30, 40, 50])
                ax.tick_params(labelsize=6.8, length=2.5, pad=2)
                ax.axvline(10, color=fr.LIGHT, lw=0.6, zorder=1)
            for ax in list(axes.flat)[len(tasks):]:
                ax.axis("off")
            if len(tasks) < per_page:                          # the column above the empty place gets its own axis labels
                axes[2, 2].tick_params(labelbottom=True)
            fig.supxlabel("Cost (FFE)", fontsize=8, y=0.004)
            fig.supylabel("Normalized regret (median of 20 runs)", fontsize=8, x=0.002)
            from matplotlib.lines import Line2D
            handles = [Line2D([], [], color=fr.COLORS["bses"], lw=1.7, label="BSES"),
                       Line2D([], [], color=fr.COLORS["smac_mf"], lw=1.15, label="SMAC with Hyperband"),
                       Line2D([], [], color=fr.COLORS["tpe"], lw=1.15, ls=fr.DASHES["tpe"], label="TPE"),
                       Line2D([], [], color=fr.COLORS["random_search"], lw=1.3, ls=(0, (1, 1.1)), label="Random search"),
                       Line2D([], [], color="#B9B9B9", lw=0.9, label="Hyperband, DEHB, CMA-ES, PSO, DE")]
            fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7.2, bbox_to_anchor=(0.53, 1.002), handlelength=2.0,
                       columnspacing=1.3, handletextpad=0.5)
            fig.savefig(self.figures / f"fig_app_tasks_{page // per_page + 1}.pdf")
            yield fig

    # ------------------------------------------------------------------------------------------ Part B
    def settings(self):
        text = ["Default setting",
                "Evolution strategy treats categories as numbers",
                "Fidelity control of round~1: no probes, never lowers the start level",
                "No fidelity control",
                "No shape learning",
                "Shape learning in every generation, without the gate",
                "Fixed split: at most 6 candidates from the swarm",
                "No finisher",
                "Design of round~1: settings 2, 3, 6, 7, and 8 together"]
        grid = [(a, b) for a in (0.2, 0.3, 0.4) for b in (60, 75, 90) if (a, b) != (0.3, 75)]
        text += [f"Step up below {a}, finisher after {b}\\%" for a, b in grid]
        w = pd.read_csv(self.src["dev"] / "wilcoxon_vs_S01.csv").set_index("setting")
        rows = [f"1 & {text[0]} & {w.median_regret_S01.iloc[0]:.4f} & -- & -- & -- & -- \\\\", r"\addlinespace[2pt]"]
        for i in range(2, 18):
            r = w.loc[f"bses_S{i:02d}"]
            assert r.p_holm == 1 and r.tasks_better + r.tasks_worse + r.tasks_equal == 31
            rows.append(f"{i} & {text[i - 1]} & {r.median_regret:.4f} & {r.tasks_better} & {r.tasks_worse} & {r.tasks_equal} & {r.p_raw:.3f} \\\\")
            if i in (8, 9):
                rows.append(r"\addlinespace[2pt]")
        self.write("settings", rows)
        return dict(lower=int((w.median_regret < w.median_regret_S01).sum()), smallest=float(w.p_raw.min()))

    def other_tasks(self, group):
        """Development or prototype tasks, one row per learner."""
        out, idx = {}, self.datasets[group].index
        for t in idx:
            a, b = self.name(t, group)
            f = t.split("/")[-1]
            out.setdefault(a, []).append(esc(b) + (f" ({FIDELITY[f]})" if f in ("repl", "trainsize") else ""))
        first = [*LEARNER.values(), "Fully connected network", "Cell network", "DQN", "PPO", "SAC", "Hartmann function"]
        rows = [f"{a} & {len(out[a])} & {'; '.join(sorted(out[a], key=str.lower))} \\\\" for a in first if a in out]
        assert sum(len(v) for v in out.values()) == len(idx) == 31 and set(out) <= set(first)
        self.write(f"tasks_{group}", rows)
        return len(idx)

    def shared(self):
        s = pd.read_csv(self.src["support"] / "shared_datasets.csv", keep_default_na=False)
        yes = {"yes": "yes", "no": "--"}
        s = s.assign(n=[self.number[t] for t in s.test_task]).sort_values("n")
        self.write("shared", [f"{self.label(r.test_task)} & {esc(r.dataset_name)} & {yes[r.shared_with_prototype]} & {yes[r.shared_with_development]} \\\\"
                              for r in s.itertuples()])
        return dict(all=len(s), prototype=int((s.shared_with_prototype == "yes").sum()), development=int((s.shared_with_development == "yes").sum()))

    # ------------------------------------------------------------------------------------------ Part C
    def subsets(self):
        s = pd.read_csv(self.src["support"] / "shared_datasets.csv", keep_default_na=False)
        proto = set(s[s.shared_with_prototype == "yes"].test_task)
        planned = {"yahpo/rbv2_ranger/40923/trainsize", "yahpo/rbv2_svm/40981/repl"}
        assert planned < proto and len(proto) == 6 and len(s) == 14
        deep = [t for t in self.res.tasks if rd.domain(t) != "Classical learners"]
        without = lambda x: [t for t in self.res.tasks if t not in x]
        return {45: without(planned), 41: without(proto), 33: without(set(s.test_task)), 23: deep}

    def checks(self):
        med, sets = self.res.medians(50), self.subsets()
        search = self.res.medians(50, "search")
        cases = [("Main analysis, 47 tasks", med), ("Without the 2 tasks named in the protocol, 45 tasks (planned)", med.loc[sets[45]]),
                 ("Without shared datasets with the prototype tasks, 41 tasks (post hoc)", med.loc[sets[41]]),
                 ("Without shared datasets with any earlier task, 33 tasks (post hoc)", med.loc[sets[33]]),
                 ("Search loss instead of the scoring value, 47 tasks (planned)", search),
                 ("Only deep learning, 23 tasks (post hoc)", med.loc[sets[23]])]
        out = {}
        for name, family in (("baselines", rd.BASELINES), ("parts", rd.PARTS)):
            rows = []
            for title, data in cases:
                if name == "parts" and title.startswith(("Search", "Only")):          # these two checks repeat the eight main tests
                    continue
                t = rd.paired_family(data, family)
                out[name, title] = t
                rows += ([r"\addlinespace[2.5pt]"] if rows else []) + [f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
                for m, r in t.iterrows():
                    p = pval(r.p_holm)
                    e = f"{r.effect:.2f}".replace("-0.00", "0.00")
                    rows.append(f"{rd.NAMES[m]} & {r.better:.0f} & {r.worse:.0f} & {r.equal:.0f} & ${e}$ & {pval(r.p)} & "
                                + (f"\\textbf{{{p}}}" if r.p_holm < 0.05 else p) + r" \\")
            self.write(f"checks_{name}", rows)
        return out

    def pairs(self):
        """Pairs of methods whose Nemenyi result changes when tasks with shared datasets are left out."""
        sets, rows, changed = self.subsets(), [], {41: 0, 33: 0}
        for b in (10, 50):
            med = self.res.medians(b)[rd.MAIN]
            r = {n: rd.rank_test(med if n == 47 else med.loc[sets[n]]) for n in (47, 41, 33)}
            for i, a in enumerate(rd.MAIN):
                for c in rd.MAIN[i + 1:]:
                    d = {n: abs(r[n][0][a] - r[n][0][c]) for n in r}
                    sig = {n: d[n] > r[n][1] for n in r}
                    for n in changed:
                        changed[n] += sig[n] != sig[47]
                    if len(set(sig.values())) > 1:
                        assert sig[47] and "bses" not in (a, c)
                        rows.append(f"{b} & {rd.NAMES[a]} and {rd.NAMES[c]} & " + " & ".join(
                            f"\\textbf{{{d[n]:.2f}}}" if sig[n] else f"{d[n]:.2f}" for n in (47, 41, 33)) + r" \\")
            rows.append(f" & Critical difference at {b}~FFE & " + " & ".join(f"{r[n][1]:.2f}" for n in (47, 41, 33)) + r" \\")
            if b == 10:
                rows.append(r"\addlinespace[3pt]")
        self.write("pairs", rows)
        return changed

    def test_metric(self):
        t = self.res.test_metrics()[rd.MAIN]
        t = t.loc[[x for x in self.order if x in t.index]]
        place, rows, ranks = t.rank(axis=1, method="min", ascending=False), [], {}
        for title, tasks, digits in (("Balanced accuracy on the test data, LCBench", [x for x in t.index if "lcbench" in x], 4),
                                     ("Test accuracy in percent, JAHS-Bench-201", [x for x in t.index if x.startswith("jahs")], 2)):
            rows += ([r"\addlinespace[3pt]"] if rows else []) + [f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
            for x in tasks:
                cells = []
                for m in rd.MAIN:
                    k, v = int(place.loc[x, m]), f"{t.loc[x, m]:.{digits}f}"
                    cells.append(f"\\best{'abc'[k - 1]}{{{v}}}" if k <= 3 else f"\\nobest{{{v}}}")
                rows.append(self.label(x) + " & " + " & ".join(cells) + r" \\")
            mean = t.loc[tasks].rank(axis=1, ascending=False).mean()
            ranks[title[:4]] = mean.round(2).to_dict()
            rows.append(" & Mean rank & " + " & ".join(f"\\nobest{{{two(mean[m])}}}" for m in rd.MAIN) + r" \\")
        self.write("test_metric", rows)
        return ranks

    def ended(self):
        e = pd.read_csv(self.src["test"] / "tables" / "exhausted_runs.csv")
        assert e.runs.sum() == 240 and set(e.runs) == {20}
        g = e.set_index(["task_id", "method"])
        rows = []
        for t in [x for x in self.order if x in set(e.task_id)]:
            rows.append(self.label(t) + "".join(f" & {g.loc[(t, m), 'lowest_cost']:.1f} to {g.loc[(t, m), 'highest_cost']:.1f}"
                                               for m in ("Hyperband", "SMAC with Hyperband")) + r" \\")
        self.write("ended", rows)
        return len(rows), e.lowest_cost.min(), e.highest_cost.max()

    def short(self):
        import short_trainings as st
        folder = self.src["short"]
        q = st.ranking_quality(folder, self.res.tasks)
        runs = st.parts_per_run(folder, self.res)
        search, sel, cand = (st.parts_per_task(runs, v) for v in ("search", "selection", "candidates"))
        s = pd.read_csv(folder / "summary_per_task.csv").set_index("task_id")

        def small(x):
            return "0" if abs(x) < 5e-13 else f"{x:.4f}" if x > 0 else f"$-${-x:.4f}"

        def row(t):
            assert abs(q.loc[t, "tau"] - s.loc[t, "tau_lowest"]) < 1e-9 and abs(q.loc[t, "passed"] - s.loc[t, "pass_share"]) < 1e-9
            n = cand.loc[t, "bses"]
            return (self.label(t) + f" & {q.loc[t, 'tau']:.2f}".replace("-", "$-$") + f" & {s.loc[t, 'tau_below_full']:.2f} & {100 * q.loc[t, 'passed']:.0f} & "
                    + (f"{n:.0f}" if n == int(n) else f"{n:.1f}") + " & "
                    + " & ".join(f"{small(search.loc[t, m])} & {small(sel.loc[t, m])}" for m in st.SHORT))
        rows = self.grouped(self.order, row, 14)
        rows += [r"\midrule", f" & Median of the 47 tasks & {q.tau.median():.2f} & {s.tau_below_full.median():.2f} & {100 * q.passed.median():.0f} & "
                 " & " + " & ".join(f"{small(search[m].median())} & {small(sel[m].median())}" for m in st.SHORT) + r" \\"]
        self.write("short", rows)
        return dict(below_half=int((q.passed < 0.5).sum()), n=sorted(q.n.astype(int).unique()), search=search.median().round(4).to_dict(),
                    selection=sel.median().round(4).to_dict(), candidates=cand.median().to_dict())

    # ------------------------------------------------------------------------------------------ Part D
    def bayes(self):
        b = pd.read_csv(self.src["test"] / "exploratory" / "tables" / "bayes_all_rope_widths.csv")
        text = {"BSES " + k: v for k, v in {"without the swarm (A1)": "Without the swarm", "without the ES (A2)": "Without the evolution strategy",
                "without B1 (A3)": "Without fidelity control", "without B3 (A4)": "Without gated shape learning",
                "without H2 (A5)": "Without the finisher"}.items()}
        rows = []
        for budget in (50, 10):
            rows += ([r"\addlinespace[3pt]"] if rows else []) + [f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{budget}~FFE}}}} \\\\"]
            for family in ("baselines", "ablations"):
                d = b[(b.data == f"budget_{budget}") & (b.family == family)]
                for m in d.method.unique():
                    x = d[d.method == m].set_index("rope")
                    v = [x.loc[w, c] for w in (0.001, 0.0025, 0.005) for c in x.columns[-3:]]
                    assert all(abs(sum(v[i:i + 3]) - 1) < 1e-6 for i in (0, 3, 6))
                    rows.append(f"{text.get(m, m)} & " + " & ".join(f"{y:.3f}" for y in v) + r" \\")
                if family == "baselines":
                    rows.append(r"\addlinespace[1.5pt]")
        self.write("bayes", rows)
        return len(rows)

    def targets(self):
        f = pd.read_csv(self.src["test"] / "exploratory" / "tables" / "fixed_targets.csv").set_index("method")
        tasks = [t for t in self.res.tasks if not rd.noisy(t)]
        rows = []
        for m in rd.MAIN:
            cells = []
            for x in (0.1, 0.05, 0.01):
                c = np.concatenate([self.res.curves["main"][m, t] for t in tasks])
                assert abs((c[:, 100] <= x + 1e-12).mean() - f.loc[rd.NAMES[m], f"regret {x:g}: reached by 10"]) < 0.0015, (m, x)
                assert abs((c[:, -1] <= x + 1e-12).mean() - f.loc[rd.NAMES[m], f"regret {x:g}: reached by 50"]) < 1e-9, (m, x)
                cells += [f"{100 * f.loc[rd.NAMES[m], f'regret {x:g}: reached by {b}']:.1f}" for b in (10, 50)]
                cells.append(f"{f.loc[rd.NAMES[m], f'regret {x:g}: median cost']:.1f}")
            rows.append(f"{rd.NAMES[m]} & " + " & ".join(cells) + r" \\")
        self.write("targets", rows)
        return len(tasks)

    # ------------------------------------------------------------------------------------------ Part E
    def published(self):
        c = pd.read_csv(self.src["carps"])
        c = c.rename(columns={c.columns[0]: "task"}).assign(task=lambda d: "yahpo/" + d.task).set_index("task")
        methods = ["Random search", "Hyperband", "DEHB", "SMAC with Hyperband"]
        final = pd.read_csv(self.src["test"] / "tables" / "final_search_values.csv").set_index("task_id")
        bounds = pd.read_csv(self.src["test"] / "tables" / "regret_bounds.csv").set_index("task_id")
        assert len(c) == 24 and set(c.index) == {t for t in self.res.tasks if rd.domain(t) == "Classical learners"}
        share = {}
        for m in methods:
            assert (c[f"{m} | ours"] - final.loc[c.index, m]).abs().max() < 1e-6
            share[m] = 100 * (c[f"{m} | ours"] - c[f"{m} | carps"]) / (bounds.worst - bounds.best).loc[c.index]
            assert (share[m] - 100 * c[f"{m} | difference / task range"]).abs().max() < 0.02     # the file holds six decimals
        share = pd.DataFrame(share)

        def signed(x):
            return "0.0" if abs(x) < 0.05 else f"{x:.1f}" if x > 0 else f"$-${-x:.1f}"
        rows = []
        for t in [x for x in self.order if x in c.index]:
            rows.append(self.label(t) + "".join(f" & {-c.loc[t, f'{m} | ours']:.4f} & {-c.loc[t, f'{m} | carps']:.4f} & {signed(share.loc[t, m])}"
                                               for m in methods) + r" \\")
        med = share.abs().median()
        rows += [r"\midrule", " & Median distance (\\%)" + "".join(f" & & & {med[m]:.2f}" for m in methods) + r" \\"]
        self.write("published", rows)
        a = np.sign(c["Random search | ours"] - c["SMAC with Hyperband | ours"])
        b = np.sign(c["Random search | carps"] - c["SMAC with Hyperband | carps"])
        both = (a != 0) & (b != 0)
        return dict(median=med.round(2).to_dict(), largest=share.abs().max().round(1).to_dict(), above5=(share.abs() > 5).sum().to_dict(),
                    same_order=(int((a[both] == b[both]).sum()), int(both.sum())))

    # ------------------------------------------------------------------------------------------ Part F
    def gpt(self):
        import json
        o, runs = self.src["gpt"], self.src["gpt_runs"]
        r = pd.read_csv(o / "o1_runs.csv").set_index(["method", "seed"])
        t1 = pd.read_csv(o / "t1_test_loss_per_run.csv").set_index(["method", "seed"])
        t2 = pd.read_csv(o / "t2_times_per_run.csv").set_index(["method", "seed"])
        folder = {"BSES": "bses", "Random search": "random_search", "DEHB": "dehb", "SMAC with Hyperband": "smac_mf"}
        a, b, rates = [], [], {}
        for m, f in folder.items():
            for s in range(4):
                lines = [json.loads(x) for x in open(runs / f / "o1__tinystories_gpt" / f"seed{s}" / "evals.jsonl", encoding="utf-8")]
                full = [e for e in lines if e["is_full_fidelity"]]
                best = min((e for e in full if e["cum_cost"] <= 50 + 1e-9), key=lambda e: e["value"])
                q = t1.loc[(m, s)]
                assert best["eval_index"] == q.eval_index and abs(best["value"] - q.half_A_loss) < 1e-12 and len(lines) == r.loc[(m, s), "n_evals"]
                assert len(full) == r.loc[(m, s), "n_full_fidelity_evals"]
                name = m if s == 0 else ""
                gap = [r"\addlinespace[2pt]"] if s == 0 and a else []
                a += gap + [f"{name} & {s} & {len(lines)} & {len(full)} & {r.loc[(m, s), 'total_cost']:.2f} & {q.half_A_loss:.4f} & {q.half_B_loss:.4f} & "
                            f"{t2.loc[(m, s), 'wall_clock_s']:,.0f} & {t2.loc[(m, s), 'optimizer_s']:.{3 if m != 'SMAC with Hyperband' else 1}f} \\\\"]
                c = best["config"]
                rates.setdefault(m, []).append(c["learning_rate"])
                b += gap + [f"{name} & {s} & {c['learning_rate']:.4f} & {c['weight_decay']:.5f} & {c['warmup_fraction']:.3f} & {c['beta2']:.3f} & "
                            f"{c['dropout']:.3f} & {c['lr_floor']:.3f} \\\\"]
        self.write("gpt_runs", a)
        self.write("gpt_configs", b)
        return {m: (round(min(v), 4), round(max(v), 4)) for m, v in rates.items()}

    def stories(self):
        s = pd.read_csv(self.src["gpt"] / "s1_stories.csv")
        special = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "\u20ac": r"\texteuro{}", "\u2122": r"\texttrademark{}", "\u00e2": r"\^{a}"}
        out, odd = [], 0
        for i, prompt in enumerate(dict.fromkeys(s.prompt), 1):
            out.append(f"\\storyprompt{{{i}}}{{{prompt}}}")
            for r in s[s.prompt == prompt].itertuples():
                text = r.text.split("<|endoftext|>")[0]
                assert "<|endoftext|>" in r.text and text.startswith(prompt)
                odd += "\u00e2\u20ac\u2122" in text
                text = "\\emph{" + esc(prompt) + "}" + "".join(special.get(x, x) for x in text[len(prompt):])
                assert text.isascii()
                body = "\\par ".join(x.strip() for x in text.split("\n") if x.strip())
                out.append(f"\\story{{{r.method}, seed {r.seed}}}{{{body}}}")
        self.write("stories", out)
        return len(s), odd

    # ------------------------------------------------------------------------------------------ Part G
    def parallel(self):
        d = pd.read_csv(self.src["parallel"] / "speedup.csv")
        g = pd.read_csv(self.src["parallel"] / "sensitivity.csv")
        kinds = [("BSES", "strict"), ("BSES", "merged, not tested"), ("Random search", "-")]
        rows = []
        for scenario in ("realistic", "ideal"):
            title = {"realistic": "Realistic: 30~s start-up per GPU and 1~s of waiting per training", "ideal": "Ideal: no delays"}[scenario]
            rows += ([r"\addlinespace[3pt]"] if rows else []) + [f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
            for n in (1, 2, 4, 8, 16, 27, 32, 64):
                cells = []
                for m, v in kinds:
                    x = d[(d.method == m) & (d.version == v) & (d.scenario == scenario) & (d.workers == n)]
                    assert len(x) == 1
                    x = x.iloc[0]
                    cells += [f"{x.minutes_median:.1f}", f"{x.vs_sequential_median:.2f}", f"{x.speedup_median:.2f}"]
                rows.append(f"{n} & " + " & ".join(cells) + r" \\")
        self.write("speedup", rows)
        rows, low = [], {}
        for up in (0, 30, 60):
            for wait in (0, 1, 5):
                cells = []
                for n in (4, 27):
                    for m, v in kinds:
                        x = g[(g.method == m) & (g.version == v) & (g.workers == n) & (g.startup_s == up) & (g.dispatch_s == wait)]
                        assert len(x) == 1
                        cells += [f"{x.iloc[0].vs_sequential_median:.2f}", f"{x.iloc[0].speedup_median:.2f}"]
                        low.setdefault((m, v, n), []).append(x.iloc[0].vs_sequential_median)
                rows.append(f"{up} & {wait} & " + " & ".join(cells) + r" \\")
            rows += [r"\addlinespace[2pt]"] if up < 60 else []
        self.write("delays", rows)
        return {k: (round(min(v), 2), round(max(v), 2)) for k, v in low.items()}

    # ------------------------------------------------------------------------------------------ Part H
    def versions(self):
        """Pinned versions from the lock files of the study."""
        def lock(name, folder="repo"):
            out = {}
            for line in open(self.src[folder] / "requirements" / f"{name}.lock", encoding="utf-8"):
                m = re.match(r"([A-Za-z0-9_.-]+)\s*(?:==\s*([^\s#]+)|@\s*git\+\S+@([0-9a-f]+))", line)
                if m:
                    out[m.group(1).lower()] = m.group(2) or "fork at commit " + m.group(3)[:7]
            return out
        main, jahs, llm, gpt = lock("main"), lock("jahs"), lock("llm"), lock("o1", "gpt_repo")
        groups = [
            ("Framework and optimizers", main, ["carps", "configspace", "smac", "dehb", "optuna", "nevergrad", "cma"]),
            ("Benchmarks", main, ["yahpo-gym", "onnxruntime", "mf-prior-bench", "xgboost-cpu"]),
            ("JAHS-Bench-201 (Python 3.10.22)", jahs, ["jahs-bench", "configspace", "xgboost", "scikit-learn", "pandas", "numpy"]),
            ("BoLT", llm, ["bolt-bench", "torch", "botorch", "gpytorch", "numpy"]),
            ("GPT study", gpt, ["torch", "tokenizers", "huggingface-hub"]),
            ("Analysis", main, ["numpy", "scipy", "pandas", "statsmodels", "autorank", "rliable", "baycomp", "matplotlib"]),
        ]
        names = {"configspace": "ConfigSpace", "smac": "SMAC", "dehb": "DEHB", "cma": "cma", "xgboost-cpu": "xgboost-cpu",
                 "huggingface-hub": "huggingface-hub"}
        rows = []
        for title, d, keys in groups:
            rows.append(f"{title} & " + ", ".join(f"{names.get(k, k)} {d[k]}" for k in keys) + r" \\")
        self.write("versions", rows)
        assert main["carps"] == "1.1.0" and gpt["torch"].startswith("2.10.0")
        return {k: main[k] for k in ("carps", "smac", "numpy", "scipy")}

    def gpt_timing(self):
        """The two timing runs before the GPT study, from the records written at the time."""
        def table(path, first):
            lines = [x.strip() for x in open(path, encoding="utf-8").read().splitlines() if x.strip().startswith("|")]
            i = next(k for k, x in enumerate(lines) if x.startswith(first))
            out = []
            for x in lines[i:]:
                if not x.startswith("|"):
                    break
                out.append([c.strip().replace("*", "") for c in x.strip("|").split("|")])
            return out
        size = table(self.src["gpt_repo"] / "docs" / "protocols" / "gpt_case_study.md", "| tokens per step")
        rows = []
        for r in size[2:5]:
            tokens = r[0].replace(" x ", r" $\times$ ")
            rows.append(f"{tokens} & {r[1]} & {r[3].replace(' s', '')} & {r[5]} & {r[6].replace(' M', '')} \\\\")
        self.write("gpt_size", rows)
        lr = table(self.src["gpt_repo"] / "docs" / "protocols" / "gpt_case_study.md", "| learning rate")
        rates, loss = lr[0][1:], lr[2][1:]
        assert len(rates) == len(loss) == 9 and lr[2][0] == "half-A loss"
        best = min(range(9), key=lambda k: float(loss[k]))
        self.write("gpt_rates", [" & ".join(["Rate"] + [(lambda m, e: f"${'' if m == '1' else m + r' \cdot '}10^{{-{e}}}$")(*x.split("e-")) if "e-" in x else x for x in rates]) + r" \\",
                                 r"\midrule",
                                 " & ".join(["Loss"] + [f"\\textbf{{{x}}}" if k == best else x for k, x in enumerate(loss)]) + r" \\"])
        return size[2:5], rates, loss, rates[best]

    def sources(self):
        """Source, version and address of every benchmark and of the data of the GPT study."""
        import csv, json

        def brk(x):                                   # long hashes may break after every eighth character
            return re.sub(r"([0-9a-f]{40})", lambda m: r"\allowbreak ".join(m.group(1)[i:i + 8] for i in range(0, 40, 8)), x)
        part = {("YAHPO Gym", "code (yahpo-gym)"): "Package yahpo-gym",
                ("YAHPO Gym", 0): "Surrogates of iaml\\_glmnet, iaml\\_ranger, lcbench, rbv2\\_glmnet, rbv2\\_rpart, rbv2\\_svm, rbv2\\_xgboost",
                ("YAHPO Gym", 1): "Surrogates of rbv2\\_aknn, rbv2\\_ranger, rbv2\\_super",
                ("LCBench", "original data behind the surrogate (data_2k_lw.zip)"): "Learning curves behind the surrogate",
                ("PD1", "original data behind the surrogates"): "Results behind the surrogates",
                ("PD1", "surrogates used"): "Surrogates", ("PD1", "code that queries them (mf-prior-bench)"): "Package mf-prior-bench",
                ("JAHS-Bench-201", "code (jahs-bench)"): "Package jahs-bench", ("JAHS-Bench-201", "surrogates used"): "Surrogates",
                ("BoLT", "code (bolt-bench)"): "Package bolt-bench", ("BoLT", "emulators used"): "Emulators of the 4B and the 8B model",
                ("HPO-RL-Bench", "data used"): "Stored learning curves",
                ("HPO-RL-Bench", "official code (not used; our loader follows it)"): "Code of the authors; our loader follows it",
                ("carps", "framework, task definitions and optimizer wrappers"): "Framework, tasks, and optimizers"}
        def link(u):                                  # the address without https://, with breaks after its slashes
            assert u.startswith("https://")
            shown = esc(u[8:]).replace("/", "/" + chr(92) + "allowbreak ")
            return chr(92) + "href{" + u.replace("#", chr(92) + "#") + "}{" + shown + "}"
        rows, k, last = [], 0, None
        for x in csv.DictReader(open(self.src["support"] / "benchmarks_licences.csv", encoding="utf-8")):
            if x["benchmark"] == "LCBench" and x["part"].startswith("surrogate used"):
                continue                               # the same folder as the YAHPO Gym row of tag v1.0
            key = (x["benchmark"], x["part"])
            if key not in part:
                key = ("YAHPO Gym", k); k += 1
            v = x["version or commit used"].replace("automl's fork at commit", "fork of automl at commit").replace("Hugging Face revision", "revision")
            v = "--" if v == "-" else v
            v = v.replace("(no version number)", "without a version number").replace("folder lcbench", "").replace("DOI ", "DOI\\allowbreak ")
            links = " ".join(link(u.strip()) for u in x["source link"].split(";"))
            rows.append(f"{x['benchmark'] if x['benchmark'] != last else ''} & {part[key]} & {brk(esc(v)).replace("/", "/" + chr(92) + "allowbreak ")} & {links} \\\\")
            last = x["benchmark"]
        d = json.load(open(self.src["gpt_repo"] / "case_study" / "frozen_data.json", encoding="utf-8"))
        nano = re.search(r"nanoGPT's model definition \(commit ([0-9a-f]+)", open(self.src["gpt_repo"] / "docs" / "protocols" / "gpt_case_study.md", encoding="utf-8").read()).group(1)
        rows += [r"\addlinespace[3pt]",
                 f"TinyStories & Stories of the GPT study & revision {brk(d['revision'])} & {link('https://huggingface.co/datasets/' + d['dataset'])} \\\\",
                 f"nanoGPT & Model code of the GPT study & commit {nano} & {link('https://github.com/karpathy/nanoGPT')} \\\\"]
        self.write("sources", rows)
        return len(rows)

    def hashes(self):
        """SHA-256 of the data files of the GPT study, as the protocol lists them."""
        text = open(self.src["gpt_repo"] / "docs" / "protocols" / "gpt_case_study.md", encoding="utf-8").read()
        h = re.findall(r"^([0-9a-f]{64})  (\S+)$", text, flags=re.M)
        assert len(h) == 18
        return pd.DataFrame(h, columns=["sha256", "file"])

    # ------------------------------------------------------------------------------------------ supplementary file
    def supplementary(self, folder):
        """The data file that goes with the paper: result tables and the regret of every run, as CSV, without code."""
        import shutil
        import zipfile
        out = Path(folder)
        if out.exists():
            shutil.rmtree(out)
        (out / "tables").mkdir(parents=True)
        name = {**rd.NAMES}
        number = pd.Series(self.number, name="number")

        def save(df, path):
            df.to_csv(out / path, index=False, float_format="%.10g")

        # every run: regret at every whole FFE, for both values of the noisy tasks
        grid = np.arange(0, 51)
        idx = [int(np.argmin(np.abs(rd.GRID - g))) for g in grid]
        parts = []
        for rule, label in (("main", "scoring value"), ("search", "search loss")):
            for (m, t), c in self.res.curves[rule].items():
                if rule == "search" and not rd.noisy(t):
                    continue
                d = pd.DataFrame(np.round(c[:, idx], 8), columns=[f"{g}" for g in grid])
                d.insert(0, "seed", range(len(c)))
                d.insert(0, "value", label if rd.noisy(t) else "the only value")
                d.insert(0, "method", name[m])
                d.insert(0, "task", t)
                d.insert(0, "number", self.number[t])
                parts.append(d)
        runs = pd.concat(parts).sort_values(["number", "method", "value", "seed"], kind="stable")
        assert len(runs[runs.value != "search loss"]) == 47 * 14 * 20
        runs.to_csv(out / "regret_of_every_run.csv.gz", index=False, compression="gzip", float_format="%.8g")
        # tasks and the medians of all 14 methods
        t = pd.DataFrame({"number": [self.number[x] for x in self.order], "task": self.order,
                          "domain": [rd.domain(x) for x in self.order], "learner or model": [self.name(x)[0] for x in self.order],
                          "dataset or environment": [self.name(x)[1] for x in self.order]})
        b = self.res.bounds["main"]
        t["best value"] = [b[x][0] for x in self.order]
        t["worst value"] = [b[x][1] for x in self.order]
        save(t, "tables/tasks.csv")
        for budget in (10, 50):
            for rule, label in (("main", ""), ("search", "_search_loss")):
                m = self.res.medians(budget, rule).loc[self.order].rename(columns=name)
                m.insert(0, "task", m.index)
                m.insert(0, "number", [self.number[x] for x in m.index])
                save(m, f"tables/median_regret_{budget}_FFE{label}.csv")
        tm = self.res.test_metrics()[rd.MAIN].rename(columns=name)
        tm = tm.loc[[x for x in self.order if x in tm.index]]
        tm.insert(0, "task", tm.index)
        tm.insert(0, "number", [self.number[x] for x in tm.index])
        save(tm, "tables/test_metric.csv")
        # tests, probabilities, targets
        sets = self.subsets()
        rows = []
        for title, data in (("main analysis, 47 tasks", self.res.medians(50)), ("45 tasks (planned)", self.res.medians(50).loc[sets[45]]),
                            ("41 tasks (post hoc)", self.res.medians(50).loc[sets[41]]), ("33 tasks (post hoc)", self.res.medians(50).loc[sets[33]]),
                            ("search loss, 47 tasks (planned)", self.res.medians(50, "search")), ("deep learning, 23 tasks (post hoc)", self.res.medians(50).loc[sets[23]])):
            for fam in (rd.BASELINES, rd.PARTS):
                if fam is rd.PARTS and title.startswith(("search", "deep")):
                    continue
                x = rd.paired_family(data, fam)
                x.insert(0, "BSES against", [name[k] for k in x.index])
                x.insert(0, "analysis", title)
                rows.append(x.rename(columns={"better": "tasks with lower regret of BSES", "worse": "tasks with higher regret of BSES",
                                              "equal": "tasks with the same regret", "effect": "effect size", "p": "raw p", "p_holm": "corrected p"}))
        save(pd.concat(rows), "tables/wilcoxon_tests_50_FFE.csv")
        bay = pd.read_csv(self.src["test"] / "exploratory" / "tables" / "bayes_all_rope_widths.csv")
        plain = {"BSES without the swarm (A1)": name["bses_A1"], "BSES without the ES (A2)": name["bses_A2"], "BSES without B1 (A3)": name["bses_A3"],
                 "BSES without B3 (A4)": name["bses_A4"], "BSES without H2 (A5)": name["bses_A5"]}
        bay = bay.assign(method=bay.method.replace(plain), family=bay.family.replace({"ablations": "versions without one part"}),
                         data=bay.data.replace({"budget_10": "10 FFE", "budget_50": "50 FFE", "search_value_budget_50": "50 FFE, search loss"}))
        save(bay.rename(columns={"data": "budget", "family": "group", "method": "BSES against", "rope": "width"}), "tables/bayes_all_widths.csv")
        save(pd.read_csv(self.src["test"] / "exploratory" / "tables" / "fixed_targets.csv"), "tables/fixed_targets.csv")
        e = pd.read_csv(self.src["test"] / "tables" / "exhausted_runs.csv")
        save(e.rename(columns={"task_id": "task", "lowest_cost": "lowest cost", "highest_cost": "highest cost"}), "tables/runs_that_ended_early.csv")
        w = pd.read_csv(self.src["dev"] / "wilcoxon_vs_S01.csv")
        w = w.assign(number=range(2, 18))[["number", *[c for c in w.columns if c != "setting"]]]
        save(w.rename(columns={"median_regret_S01": "median_regret_of_the_default_setting"}), "tables/development_settings.csv")
        s = pd.read_csv(self.src["short"] / "summary_per_task.csv")
        s.insert(0, "number", s.task_id.map(self.number))
        save(s.sort_values("number").rename(columns={"task_id": "task"}), "tables/short_trainings.csv")
        c = pd.read_csv(self.src["carps"])
        save(c.rename(columns={c.columns[0]: "task (minus the accuracy; lower is better)"}), "tables/published_results.csv")
        # GPT study and parallel check
        g = Path(self.src["gpt"])
        for f, new in (("o1_runs.csv", "gpt_runs.csv"), ("t1_test_loss_per_run.csv", "gpt_losses_per_run.csv"), ("t2_times_per_run.csv", "gpt_times_per_run.csv"),
                       ("t3_fidelity_reliability.csv", "gpt_fidelity_check.csv"), ("s1_stories.csv", "gpt_stories.csv"), ("diverged_counts.csv", "gpt_diverged.csv")):
            d = pd.read_csv(g / f)
            for col in d.columns.difference(d.select_dtypes("number").columns):
                d[col] = d[col].astype(str).str.replace("tuning runs: ", "tuning runs, ", regex=False).str.replace("T1 retraining", "retraining", regex=False)
            d = d.rename(columns={"half_A_loss": "validation loss", "half_B_loss": "test loss", "incumbent_changed_after_B": "incumbent changed after the budget",
                                  "eval_index": "training that made the incumbent"})
            save(d, f"tables/{new}")
        save(self.hashes(), "tables/gpt_data_hashes.csv")
        p = Path(self.src["parallel"])
        save(pd.read_csv(p / "speedup.csv").rename(columns={"vs_sequential_median": "speed-up median", "vs_sequential_min": "speed-up min",
                                                           "vs_sequential_max": "speed-up max", "speedup_median": "ratio to one GPU median",
                                                           "speedup_min": "ratio to one GPU min", "speedup_max": "ratio to one GPU max"}), "tables/parallel_speedup.csv")
        save(pd.read_csv(p / "sensitivity.csv").rename(columns={"vs_sequential_median": "speed-up median", "vs_sequential_min": "speed-up min",
                                                               "vs_sequential_max": "speed-up max", "speedup_median": "ratio to one GPU median",
                                                               "speedup_min": "ratio to one GPU min", "speedup_max": "ratio to one GPU max",
                                                               "startup_s": "start-up (s)", "dispatch_s": "waiting per training (s)"}), "tables/parallel_delays.csv")
        save(pd.read_csv(p / "design_ceiling.csv"), "tables/parallel_design_ceiling.csv")
        (out / "README.txt").write_text(README, encoding="utf-8")
        z = out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for x in sorted(out.rglob("*")):
                if x.is_file():
                    f.write(x, x.relative_to(out.parent))
        bad = [x.name for x in out.rglob("*") if x.suffix in (".py", ".ipynb", ".sh", ".tex")]
        return z.stat().st_size, len(runs), bad


README = """Supplementary data of the paper
Bio-Swarm-Evolution Strategy Optimizer: A Hybrid Approach for Hyperparameter Optimization in Deep Learning

All files are CSV. The numbers of the tasks are the ones of Table A.1 of the appendix. Regret is normalized: 0 is the best
and 1 the worst value of a task (Section 4.7). FFE means full-fidelity evaluations. This file contains no code.

regret_of_every_run.csv.gz
  The regret of the incumbent of every run of the test phase at every whole FFE from 0 to 50: 47 tasks, 14 methods, and
  20 seeds. On the 8 noisy tasks, the file has two rows per run: the scoring value of the main analysis and the search loss.
  Before its first full training, a run has the regret 1.

tables/
  tasks.csv                         the 47 test tasks with the best and the worst value that define the regret
  median_regret_*_FFE*.csv          median regret of every method on every task (Tables A.3 and A.4), also with the search loss
  test_metric.csv                   test metrics of 11 tasks (Table C.4)
  wilcoxon_tests_50_FFE.csv         the tests of Tables C.1 and C.2
  bayes_all_widths.csv              the Bayesian signed-rank test for all 41 widths (Table D.1)
  fixed_targets.csv                 Table D.2 (shares, not percent)
  runs_that_ended_early.csv         Table C.5
  development_settings.csv          settings 2 to 17 against the default setting on the 31 development tasks (Table B.1)
  short_trainings.csv               the measurement of Sections 5.9 and 5.10 for every task (Table C.7)
  published_results.csv             our values and the published results of carps on the 24 classical tasks (Table E.1)
  gpt_*.csv                         the GPT study: runs, losses, times, fidelity check, stories, diverged trainings, data hashes
  parallel_*.csv                    the parallel check: speed-up, delays, design ceiling (Appendix G)
"""
