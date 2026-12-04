"""Apply portable output paths and CONFIG/TRAIN/DONE logs to upstream RL-EDA."""
import argparse
import ast
from pathlib import Path


MARKER = "# OLCO: portable output paths; algorithm and RNG behavior unchanged."
START = '    if not os.path.exists("results/results_Multivariate-RL-EDA/" + typeStrategy ):'
END = '    if (type_problem == "QUBO"):'
REPLACEMENT = '''    # OLCO: portable output paths; algorithm and RNG behavior unchanged.
    pathResult = os.path.join("results", "results_Multivariate-RL-EDA", typeStrategy,
                              type_problem, str(dim), str(type_instance)) + os.sep
    os.makedirs(pathResult, exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result_stem = f"{type_problem}_n{N}_t{type_instance}_s{seed}_{run_id}"
    name_file_result = result_stem + ".txt"
    # Preserve every original CLI setting in a short sidecar instead of the filename.
    with open(os.path.join(pathResult, result_stem + ".config.json"), "x", encoding="utf-8") as config_file:
        json.dump(vars(args), config_file, indent=2)
    print("RESULT_FILE=" + os.path.abspath(pathResult + name_file_result), flush=True)

'''


def patch(path):
    path = Path(path)
    original = path.read_bytes()
    source = original.decode("utf-8-sig")
    if MARKER in source:
        print(f"ALREADY_PATCHED file={path}")
        return
    if path.name != "main_rl_eda.py" or START not in source:
        raise ValueError("Expected the known upstream main_rl_eda.py output block; no files changed")
    start = source.index(START)
    end = source.index(END, start)
    if 'name_file_result = "Test_"' not in source[start:end]:
        raise ValueError("Unrecognized upstream output block; no files changed")
    updated = "import json\n" + source[:start] + REPLACEMENT + source[end:]
    ast.parse(updated)
    backup = path.with_suffix(".py.upstream")
    if backup.exists() and backup.read_bytes() != original:
        raise FileExistsError(f"A different upstream backup already exists: {backup}")
    if not backup.exists():
        backup.write_bytes(original)
    path.write_text(updated, encoding="utf-8", newline="\n")
    print(f"PATCHED file={path} backup={backup}")


def patch_logging(source_dir):
    """Versioned, repeatable instrumentation; no changes to learning expressions."""
    marker = "# OLCO structured logging v1"
    edits = {}
    main = source_dir / "main_rl_eda.py"
    text = main.read_text(encoding="utf-8-sig")
    if marker not in text:
        text = "from utils.olco_logging import BaselineLogger\n" + text
        text = text.replace("    args = parser.parse_args()", "    parser.add_argument('--log-every', type=int, default=1, help='Terminal interval in generations; CSV records every generation')\n    args = parser.parse_args()\n    if args.log_every < 1:\n        parser.error('--log-every must be positive')")
        anchor = "    if(knownIG):"
        if text.count(anchor) != 1:
            raise ValueError("Unknown baseline strategy construction block")
        text = text.replace(anchor, "    " + marker + "\n    run_logger = BaselineLogger(pathResult + name_file_result, vars(args))\n    strategy.run_logger = run_logger\n\n" + anchor)
        anchor = "    print(list_scores)"
        if text.count(anchor) != 1:
            raise ValueError("Unknown baseline final score block")
        text = text[:text.index(anchor)] + "    run_logger.finish()\n"
        edits[main] = text
    for filename, update_call in (("qubo.py", "strategy.updateDistribution( tensor_solution, tensor_score)"),
                                   ("nk.py", "strategy.updateDistribution(tensor_solution, tensor_score)"),
                                   ("nasbench.py", "strategy.updateDistribution(tensor_solution , tensor_score)")):
        path = source_dir / "environment" / filename
        text = path.read_text(encoding="utf-8-sig")
        if marker in text:
            if filename == "nk.py" and "    return -bestScore_np" in text:
                edits[path] = text.replace("    return -bestScore_np", "    return bestScore.cpu().numpy()")
            continue
        call = "    strategy.reset_learned_parameters("
        index = text.index(call)
        line_end = text.index("\n", index)
        text = text[:line_end] + "\n    " + marker + "\n    run_logger = getattr(strategy, 'run_logger', None)" + text[line_end:]
        text = text.replace("    if(verbose):\n        pbar = tqdm", "    if(verbose and run_logger is None):\n        pbar = tqdm")
        # Whitespace in upstream debug blocks varies between objectives.
        text = text.replace("        if(verbose):", "        if(verbose and run_logger is None):")
        if text.count(update_call) != 1:
            raise ValueError(f"Unknown baseline update block in {path}")
        text = text.replace(update_call, update_call + "\n        if run_logger is not None:\n            run_logger.record(epoch + 1, size_pop, bestScore, tensor_score, strategy)")
        if filename == "qubo.py":
            text = text.replace("    return bestScore_np", "    return -bestScore.cpu().numpy()")
        elif filename == "nk.py":
            text = text.replace("    return -bestScore_np", "    return bestScore.cpu().numpy()")
        edits[path] = text
    path = source_dir / "eda_strategies/RL_EDA.py"
    text = path.read_text(encoding="utf-8-sig")
    if marker not in text:
        # Add observations after the generator loop, without another forward/backward.
        text += "\n        " + marker + "\n        self.last_update_metrics = {'policy_loss': global_loss.detach().item(), 'kl': d_kl.detach().item()}\n"
        edits[path] = text
    for path, text in edits.items():
        ast.parse(text)
    for path, text in edits.items():
        backup = path.with_suffix(".py.upstream")
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"LOGGING_PATCHED file={path}")
    (source_dir / "utils/olco_logging.py").write_bytes(Path(__file__).with_name("rl_eda_logging.py").read_bytes())
    (source_dir / "utils/console_logging.py").write_bytes(
        (Path(__file__).resolve().parents[1] / "utils/console_logging.py").read_bytes())
    # Explicit local packages prevent collisions with OLCO packages of the same name.
    for name in ("utils", "environment", "eda_strategies"):
        path = source_dir / name / "__init__.py"
        if not path.exists():
            path.write_text('"""Upstream RL-EDA local package."""\n', encoding="utf-8")
    factory = source_dir / "eda_strategies/FactoryStrategyEA.py"
    text = factory.read_text(encoding="utf-8").replace('            print("OK")', '            # Strategy selection is reported by CONFIG logging.')
    factory.write_text(text, encoding="utf-8")


def patch_naming(source_dir):
    """Use the same algorithm_problem_start-time convention as OLCO."""
    target = source_dir / "utils/run_naming.py"
    target.write_bytes((Path(__file__).resolve().parents[1] / "utils/run_naming.py").read_bytes())
    main = source_dir / "main_rl_eda.py"
    text = main.read_text(encoding="utf-8-sig")
    if "# OLCO run naming v1" not in text:
        anchor = '    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")\n    result_stem = f"{type_problem}_n{N}_t{type_instance}_s{seed}_{run_id}"'
        if text.count(anchor) != 1:
            raise ValueError("Unrecognized baseline output naming block")
        replacement = '''    # OLCO run naming v1
    started_at = run_start_time()
    first_instance = 1 if type_problem == "QUBO" else 0
    instance_range = f"{first_instance}to{first_instance + nb_instances_test - 1}"
    problem_tag = problem_label(type_problem.lower(), N, type_instance, "rl-eda", instance_range, seed)
    result_stem = experiment_name("rl-eda", problem_tag + f"-r{nb_restarts}", started_at)'''
        text = text.replace(anchor, replacement)
        text = "from utils.run_naming import experiment_name, problem_label, run_start_time\n" + text
        text = text.replace('BaselineLogger(pathResult + name_file_result, vars(args))',
                            'BaselineLogger(pathResult + name_file_result, {**vars(args), "started_at": started_at.isoformat(), "time_zone": "Asia/Saigon"})')
        ast.parse(text)
        main.write_text(text, encoding="utf-8", newline="\n")
        print(f"NAMING_PATCHED file={main}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path(__file__).resolve().parents[1] / "baseline/RL-EDA/source_code/main_rl_eda.py")
    args = parser.parse_args()
    patch(args.file)
    patch_logging(args.file.resolve().parent)
    patch_naming(args.file.resolve().parent)
    if __package__:
        from .patch_rl_eda_pairing import patch_pairing
        from .patch_rl_eda_replay import patch_replay
        from .patch_rl_eda_bot import patch_bot
    else:
        from patch_rl_eda_pairing import patch_pairing
        from patch_rl_eda_replay import patch_replay
        from patch_rl_eda_bot import patch_bot
    patch_pairing(args.file.resolve().parent)
    patch_replay(args.file.resolve().parent)
    patch_bot(args.file.resolve().parent)


if __name__ == "__main__":
    main()
