"""experiments/methods.yaml: versions from package metadata, carps configs at package defaults."""
from __future__ import annotations

import inspect
from importlib.metadata import version

import pytest

from experiments.runner import _carps_optimizer_cfg, load_methods

METHODS = load_methods()


def test_recorded_versions_are_the_installed_ones():
    for pkg, v in METHODS["packages"].items():
        assert version(pkg) == v, pkg


def _defaults(f):
    return {k: p.default for k, p in inspect.signature(f).parameters.items() if p.default is not inspect._empty}


def test_dehb_config_is_package_default():
    import dehb
    cfg = _carps_optimizer_cfg("dehb/multifidelity.yaml")["optimizer"]["dehb_cfg"]
    d = _defaults(dehb.DEHB.__init__)
    for k in ("mutation_factor", "crossover_prob", "strategy", "eta"):
        assert cfg[k] == d[k], k


@pytest.mark.parametrize("rel, cls", [("nevergrad/DE.yaml", "DifferentialEvolution"), ("nevergrad/cmaes.yaml", "ParametrizedCMA")])
def test_nevergrad_configs_are_package_defaults(rel, cls):
    import nevergrad as ng
    f = getattr(ng.families, cls, None) or getattr(ng.optimization.optimizerlib, cls)
    d = _defaults(f.__init__)
    cfg = _carps_optimizer_cfg(rel)["optimizer"]["optimizer_cfg"]
    for k, v in cfg.items():
        assert d[k] == v, k


def test_smac_and_optuna_use_package_defaults():
    from smac.intensifier.hyperband import Hyperband
    hb = _carps_optimizer_cfg("smac20/hyperband.yaml")["optimizer"]["smac_cfg"]
    assert "smac_kwargs" not in hb or not hb.get("smac_kwargs", {}).get("intensifier")
    mf = _carps_optimizer_cfg("smac20/multifidelity.yaml")["optimizer"]["smac_cfg"]
    assert mf["smac_kwargs"]["intensifier"]["eta"] == _defaults(Hyperband.__init__)["eta"] == 3
    tpe = _carps_optimizer_cfg("optuna/SO_TPE.yaml")["optimizer"]["optuna_cfg"]["study"]["sampler"]
    assert set(tpe) == {"_target_", "seed"}


def test_pso_is_nevergrads_registry_optimizer():
    import nevergrad as ng
    pso = METHODS["methods"]["pso"]
    assert pso["overrides"]["optimizer"]["nevergrad_cfg"]["optimizer_name"] in ng.optimizers.registry
    assert pso["overrides"]["optimizer"]["optimizer_cfg"] is None
