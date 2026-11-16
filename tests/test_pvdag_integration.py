import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import torch

from environment import QUBO
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.diagnostics import diagnose_checkpoint
from utils.olco_utils import DAG_ARCHITECTURES as ARCHITECTURES


VALID_MODES = [("hybrid", "fixed"), ("hybrid", "learned"),
               ("dense-only", "fixed"), ("sparse-only", "fixed"), ("sparse-only", "learned")]


@pytest.mark.parametrize("arch", list(ARCHITECTURES))
@pytest.mark.parametrize("problem", ["qubo", "nk", "nk3"])
@pytest.mark.parametrize("optimizer", ["ppo", "reinforce"])
@pytest.mark.parametrize("mode,graph", VALID_MODES)
def test_architecture_training_matrix(tmp_path, arch, problem, optimizer, mode, graph):
    config = Config(policy_arch=arch, problem=problem, n=4, epistasis=1, optimizer=optimizer,
                    policy_mode=mode, graph_mode=graph, graph_edge_prob=.3, hidden=4, layers=1,
                    embedding_dim=2, dense_hidden=4, sparse_hidden=3, pervar_layers=1,
                    budget=11, batch_size=4, ppo_epochs=2, ppo_minibatch_size=3,
                    diag_every=1, diag_structures=3, device="cpu", out=str(tmp_path / "train"))
    summary = train(config)
    assert summary["fe"] == summary["objective_evaluations"] == 11
    assert summary["generator_updates"] == (10 if optimizer == "ppo" else 3)
    assert summary["graph_updates"] == (3 if graph == "learned" else 0)
    assert summary["architecture_id"] == ARCHITECTURES[arch]
    assert summary["policy_arch"] == arch
    counts = summary["parameter_counts"]
    assert counts["total"] == counts["dense"]+counts["sparse"]+counts["gate"]
    assert (counts["sparse"] == 0) == (mode == "dense-only")
    assert (counts["dense"] == 0) == (mode == "sparse-only")
    assert (counts["gate"] == 0) == (mode != "hybrid")
    frame = pd.read_csv(tmp_path / "train/metrics.csv")
    assert frame.fe.tolist() == [4, 8, 11]
    assert frame.gamma_grad_norm.notna().all()
    if arch == "pervar-dag":
        assert frame.mean_beta.isna().all()
        if mode == "hybrid":
            assert len(json.loads(frame.gamma_values.iloc[-1])) == 4
            assert frame.gamma_grad_norm.max() > 0
            assert frame.correction_to_dense_ratio.notna().all()
        else:
            assert frame.mean_gamma.isna().all()
    else:
        assert frame.mean_gamma.isna().all() and frame.mean_beta.notna().all()
    policy, payload = load_checkpoint(tmp_path / "train/checkpoint.pt")
    contexts = payload["structural_distribution"].sample(3)
    assert torch.isfinite(policy.log_prob(policy.sample(contexts), contexts)).all()
    assert payload["generator_optimizer"]
    assert (payload["graph_optimizer"] is None) == (graph == "fixed")
    assert pd.read_csv(tmp_path / "train/diagnostics.csv").diagnostic_objective_evaluations.sum() == 0
    for name in ("config.txt", "metrics.txt", "summary.txt"):
        assert (tmp_path / "train" / name).is_file()


@pytest.mark.parametrize("arch", list(ARCHITECTURES))
def test_seed_determinism_and_diagnostics_rng_isolation(tmp_path, arch):
    c = Config(n=4, policy_arch=arch, graph_mode="learned", hidden=4, layers=1, embedding_dim=2,
               dense_hidden=4, sparse_hidden=3, pervar_layers=1, seed=19, budget=9, batch_size=4,
               ppo_epochs=2, device="cpu", out=str(tmp_path / "first"))
    a = train(c)
    b = train(replace(c, diag_every=1, out=str(tmp_path / "second")))
    assert a["best_solution"] == b["best_solution"]
    left = pd.read_csv(tmp_path / "first/metrics.csv").drop(columns=["elapsed", "relabel_time"])
    right = pd.read_csv(tmp_path / "second/metrics.csv").drop(columns=["elapsed", "relabel_time"])
    pd.testing.assert_frame_equal(left, right)


def test_old_checkpoint_inference_diagnostics_and_strict_loading(tmp_path, monkeypatch):
    c = Config(n=4, policy_arch="shared-v1", hidden=4, layers=1, embedding_dim=2,
               budget=7, batch_size=4, ppo_epochs=2, device="cpu", out=str(tmp_path / "train"))
    train(c)
    source = tmp_path / "train/checkpoint.pt"
    data = torch.load(source, weights_only=False)
    # Recreate the old schema, which predates policy_arch and all PV-DAG fields.
    for field in ("policy_arch", "dense_hidden", "sparse_hidden", "pervar_layers", "gamma_mode", "gamma_init",
                  "gamma_fixed", "gamma_penalty", "sparse_bound", "legacy_encoding", "ppo_kl_coef", "adam_state", "reward", "cross_training",
                  "posterior_perm_moves", "posterior_dag_moves", "posterior_dag_block_size", "posterior_global_moves"):
        data["config"].pop(field)
    for field in ("architecture_id", "policy_arch", "dense_hidden", "sparse_hidden", "pervar_layers",
                  "parameter_counts", "parameter_count", "gate_type", "input_encoding", "combiner_type"):
        data.pop(field, None)
    old = tmp_path / "historical.pt"
    torch.save(data, old)
    before = hashlib.sha256(old.read_bytes()).hexdigest()
    policy, payload = load_checkpoint(old)
    assert policy.policy_arch == payload["resolved_config"].policy_arch == "shared-v1"
    assert payload["resolved_config"].ppo_kl_coef == 0
    assert payload["resolved_config"].adam_state == "persistent"
    assert payload["resolved_config"].reward == "raw"
    assert payload["resolved_config"].resolved_cross_training == "none"
    monkeypatch.setattr(QUBO, "evaluate", lambda *args: pytest.fail("Diagnostic queried objective"))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *args, **kwargs: pytest.fail("Diagnostic updated optimizer"))
    result = diagnose_checkpoint(Config(mode="diagnose-structure", checkpoint=str(old), diag_structures=2,
                                        diag_samples=3, device="cpu", out=str(tmp_path / "diagnostics")))
    assert result["policy_arch"] == "shared-v1"
    assert result["policy_unchanged"] and result["graph_prior_unchanged"]
    assert result["diagnostic_objective_evaluations"] == 0
    assert hashlib.sha256(old.read_bytes()).hexdigest() == before
    data["policy"].pop(next(iter(data["policy"])))
    broken = tmp_path / "broken.pt"
    torch.save(data, broken)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint(broken)
    data["config"]["policy_arch"] = "pervar-dag"
    torch.save(data, broken)
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(broken)


@pytest.mark.parametrize("arch", ["pervar-dag", "pervar-legacy"])
def test_v2_frozen_checkpoint_diagnostics(tmp_path, arch, monkeypatch):
    train(Config(n=4, policy_arch=arch, hidden=4, layers=1, embedding_dim=2,
                 dense_hidden=4, sparse_hidden=3, pervar_layers=1, budget=7, batch_size=4,
                 ppo_epochs=2, device="cpu", out=str(tmp_path / "train")))
    checkpoint = tmp_path / "train/checkpoint.pt"
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(QUBO, "evaluate", lambda *args: pytest.fail("Unexpected objective evaluation"))
    result = diagnose_checkpoint(Config(mode="diagnose-structure", checkpoint=str(checkpoint),
                                        diag_samples=3, diag_structures=2, device="cpu", out=str(tmp_path / "diag")))
    assert result["architecture_id"] == ARCHITECTURES[arch]
    assert result["diagnostic_objective_evaluations"] == 0
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("changes", [dict(policy_arch="unknown"), dict(dense_hidden=0), dict(sparse_hidden=-1),
    dict(pervar_layers=0), dict(gamma_init=0), dict(gamma_init=1), dict(gamma_fixed=1.1), dict(sparse_bound=0),
    dict(gamma_penalty=-1), dict(gamma_penalty=float("nan")), dict(policy_arch="shared-v1", gamma_penalty=.1),
    dict(beta_penalty=.1), dict(policy_mode="dense-only", graph_mode="learned")])
def test_pvdag_config_validation(changes):
    with pytest.raises(ValueError):
        Config(**changes).validate()


def test_target_cli_commands_and_sweep_protocol(tmp_path):
    base = "--problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --graph-mode fixed --optimizer ppo --budget 10000 --batch-size 10 --seed 0"
    for options in ("--policy-arch pervar-dag --policy-mode hybrid --dense-hidden 20 --sparse-hidden 8 --gamma-mode learned --gamma-init 0.5",
                    "--policy-arch shared-v1 --policy-mode hybrid", "--policy-arch pervar-legacy --policy-mode hybrid",
                    "--policy-arch pervar-dag --policy-mode dense-only"):
        Config(**vars(parser().parse_args((base+" "+options).split()))).validate()
    assert Config().policy_arch == "pervar-dag" and Config().graph_mode == "fixed"
    root = Path(__file__).resolve().parents[1]
    help_result = subprocess.run([sys.executable, str(root / "run.py"), "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0 and "--gamma-init" in help_result.stdout
    command = [sys.executable, str(root / "scripts/sweep_phase1.py"), "--dry-run", "--instances", "1", "--seeds", "0",
               "--n", "128", "--epistasis", "5", "--instance-source", "rl-eda", "--budget", "10000",
               "--batch-size", "10", "--ppo-epochs", "4", "--ppo-minibatch-size", "10", "--out", str(tmp_path / "sweep")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == 6 and all("--ppo-epochs 4" in line for line in lines)
    assert any("--policy-arch shared-v1" in line for line in lines)
    assert any("--policy-arch pervar-legacy" in line for line in lines)
    assert not (tmp_path / "sweep").exists()
    from scripts.sweep_phase1 import save_fe_checkpoints
    directory = tmp_path / "results"
    directory.mkdir()
    with (directory / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["fe", "best"])
        writer.writeheader()
        writer.writerows([{"fe": 500, "best": 10}, {"fe": 1000, "best": 20}])
    save_fe_checkpoints(directory, [500, 750, 1000, 2000])
    with (directory / "fe_checkpoints.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert [row["requested_fe"] for row in records] == ["500", "750", "1000"]
    assert records[1]["fe"] == "500"  # Never invent an unobserved FE checkpoint.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("arch", list(ARCHITECTURES))
@pytest.mark.parametrize("optimizer", ["ppo", "reinforce"])
def test_cuda_architectures(tmp_path, arch, optimizer):
    result = train(Config(n=4, problem="nk3", epistasis=1, policy_arch=arch, optimizer=optimizer,
                          hidden=4, layers=1, embedding_dim=2, dense_hidden=4, sparse_hidden=3, pervar_layers=1,
                          budget=7, batch_size=4, ppo_epochs=2, graph_mode="learned", device="cuda", out=str(tmp_path / "cuda")))
    assert result["fe"] == 7 and result["graph_updates"] == 2


def test_plotting_distinguishes_all_architectures(tmp_path):
    for arch in ARCHITECTURES:
        train(Config(n=4, policy_arch=arch, hidden=4, layers=1, embedding_dim=2,
                     dense_hidden=4, sparse_hidden=3, pervar_layers=1, budget=7, batch_size=4,
                     ppo_epochs=2, device="cpu", out=str(tmp_path / arch)))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "plot.py"), str(tmp_path), "--out", str(tmp_path / "figures"),
                             "--bootstrap-samples", "10"], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    manifest = json.loads((tmp_path / "figures/manifest.json").read_text())
    # Legacy defaults use no relabeling; PV-DAG defaults use posterior MH.
    # Different MH protocols must not be aggregated as identical controls.
    assert len(manifest["groups"]) == 2
    methods = [method for group in manifest["groups"] for method in group["methods"]]
    assert len(methods) == 3 and all(any(arch in method for method in methods) for arch in ARCHITECTURES)
    assert list((tmp_path / "figures").glob("*mean_gamma-vs-fe.png"))
    assert list((tmp_path / "figures").glob("*correction_to_dense_ratio-vs-fe.png"))
