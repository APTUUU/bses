"""What the analysis needs to know about each phase: how it was launched, and which method plays which part.

Roles. The analysis works with the 14 method ids of the test phase. In the dev phase BSES is the setting S01 (the
default, later frozen), and the settings S04 (b1=off), S05 (b3=off) and S08 (h2=off) are the ablations A3, A4 and A5. A1 and
A2 have no dev run. The other settings count in the bounds of the regret, as in the development phase, and nowhere else. The pilot had no
BSES run, only the dummy that tested its adapter path, so everything that compares BSES is left out there.
"""
from __future__ import annotations

from dataclasses import dataclass, field

BASELINES = ("random_search", "hyperband", "dehb", "smac_mf", "tpe", "cmaes", "pso", "de")
BSES = "bses"
ABLATIONS = ("bses_A1", "bses_A2", "bses_A3", "bses_A4", "bses_A5")
MAIN = (BSES,) + BASELINES  # the 9 main methods (protocol, section 6)
ALL = MAIN + ABLATIONS

BUDGETS = (10.0, 50.0)  # the small budget and B
SCORED_BENCHMARKS = ("hpo_rl_bench", "bolt")  # the regret uses the incumbent's scoring value (protocol, section 2)

DOMAINS = {  # the five domains of protocol section 8
    "classical_tabular_ml": "Classical tabular ML", "tabular_deep_learning": "Tabular deep learning",
    "vision": "Vision", "language": "Language and LLM", "llm_finetuning": "Language and LLM",
    "reinforcement_learning": "Reinforcement learning"}
DOMAIN_ORDER = ("Classical tabular ML", "Tabular deep learning", "Vision", "Language and LLM", "Reinforcement learning")
BOLT_PANEL = "BoLT only (part of Language and LLM)"


@dataclass(frozen=True)
class Phase:
    name: str
    launch_commit: str
    reference: str | None  # the commit or tag whose code must be the code that ran
    n_jobs: int
    roles: dict[str, str]  # method id in the result files -> role in the analysis
    example_tasks: tuple[str, ...]  # behavior plots
    dc_tasks: tuple[str, ...]  # left out in the check without the two tasks that share a learner and a data set with a prototype task ("D-c")
    allowed_changes: tuple[str, ...] = ()  # files that may differ from the reference
    sha256: dict[str, str] = field(default_factory=dict)  # files fixed by the protocol
    notes: tuple[str, ...] = ()


PHASES = {
    "pilot": Phase(
        "pilot", "3af258b45c5f774ad4f438f6cec5945928d558ff", None, 54, {m: m for m in BASELINES}, (), (),
        notes=("The pilot has 3 tasks, 2 seeds and no BSES run: only the parts that need none of these are shown.",)),
    "dev": Phase(
        "dev", "653926f5d76bb28bd8952657535c378a14abd11a", "42e764826f41ec632f06055174f8da64f0cfd860", 7750,
        {**{m: m for m in BASELINES}, "bses_S01": BSES, "bses_S04": "bses_A3", "bses_S05": "bses_A4",
         "bses_S08": "bses_A5"},
        ("yahpo/rbv2_super/29/trainsize", "yahpo/lcbench/167168/epoch"),
        ("yahpo/rbv2_ranger/41161/repl", "yahpo/rbv2_svm/24/repl"),
        notes=("Development tasks. These numbers test the pipeline; they are not results of the study.",
               "BSES = S01. S04, S05 and S08 stand in for the ablations A3, A4 and A5; A1 and A2 have no dev run.",
               "The D-c check leaves out two stand-in tasks (the first rbv2_ranger and the first rbv2_svm dev task), only to "
               "run the code: no dev task has the D-c property.",
               "The example tasks of the behaviour plots are the first rbv2_super and the first LCBench dev task.")),
    "test": Phase(
        "test", "0535d1c3211ad55c8cb190aa5c4b1d8dc61de588", "v1.0-freeze", 13160, {m: m for m in ALL},
        ("yahpo/rbv2_super/32/trainsize", "yahpo/lcbench/168910/epoch"),
        ("yahpo/rbv2_ranger/40923/trainsize", "yahpo/rbv2_svm/40981/repl"),
        allowed_changes=("experiments/jobs/test.jsonl",),
        sha256={"experiments/tasks/test.yaml": "c0282b2a6b92cc3b4fef4f3816de46fd3615804ae795e927e30078f0f6841ca6",
                "experiments/jobs/test.jsonl": "79917397ad667ff4854d9687b93de14f45104f7d9e7a283d30ef3a3be7ca5565"}),
}


def domain(entry: dict) -> str:
    return DOMAINS[entry["domain"]]
