"""Plotting helpers should not load the training/OpenMP runtime."""
import subprocess
import sys


def test_plot_and_run_naming_do_not_import_torch():
    result = subprocess.run([sys.executable,'-c',
        'import sys; from plot import read_runs,curves; '
        'from utils.run_naming import experiment_name; '
        'assert "torch" not in sys.modules; '
        'from utils import EvaluationCounter; '
        'assert EvaluationCounter.__name__=="EvaluationCounter"'],
        capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
