"""Convert a local RL-EDA QUBO JSON directory to verified, readable TXT instances."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.loaders import format_puboi_txt, load_qubo, read_puboi_txt


def import_instances(source_dir, out, commit):
    source_dir, out = Path(source_dir), Path(out)
    files = sorted(source_dir.glob("puboi_evo_n_*_t_*_i_*.json"))
    if not files:
        raise ValueError("No RL-EDA QUBO JSON instances found")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be the complete upstream Git commit hash")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(13579)
    catalog = []
    for source in files:
        raw = source.read_bytes()
        problem = json.loads(raw)["problem"]
        match = re.fullmatch(r"puboi_evo_n_(\d+)_t_(\d+)_i_(\d+)\.json", source.name)
        n, kind, instance = map(int, match.groups())
        if n != problem["n"]:
            raise ValueError(f"Filename dimension differs from source metadata: {source}")
        upstream_path = f"source_code/instances/QUBO/{source.name}"
        provenance = {
            "source_url": f"https://github.com/GoudetOlivier/RL-EDA/blob/{commit}/{upstream_path}",
            "upstream_commit": commit, "source_sha256": hashlib.sha256(raw).hexdigest(),
            "source_git_blob_sha1": hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(),
        }
        destination = out / (source.stem + ".txt")
        text = format_puboi_txt(problem, provenance)
        if destination.exists() and destination.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Refusing to overwrite different instance: {destination}")
        if not destination.exists():
            destination.write_text(text, encoding="utf-8", newline="\n")
        restored, _ = read_puboi_txt(destination)
        if restored != problem:
            raise ValueError(f"TXT round trip lost upstream data: {destination}")
        # Independently reproduce the upstream WalshExpansion conversion.
        expansion = {}
        for term in problem["terms"]:
            key = tuple(term["ids"])
            expansion[key] = expansion.get(key, 0) + term["w"]
        reference_Q = torch.zeros(n, n)
        for indices, weight in expansion.items():
            if len(indices) == 1:
                reference_Q[indices[0], indices[0]] = weight
            elif len(indices) == 2:
                reference_Q[indices[0], indices[1]] = reference_Q[indices[1], indices[0]] = weight / 2
        benchmark = load_qubo(destination)
        torch.testing.assert_close(benchmark.Q, reference_Q, rtol=0, atol=0)
        X = torch.randint(2, (16, n), generator=generator)
        spins = X.float() * 2 - 1
        expected = -((spins @ reference_Q) * spins).sum(1)
        torch.testing.assert_close(benchmark.evaluate(X), expected)
        catalog.append({"file": destination.name, "n": n, "type_t": kind, "instance": instance,
                        "terms": len(problem["terms"]), "upstream_bound": problem.get("bound"),
                        **provenance, "txt_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()})
    with (out / "catalog.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)
    (out / "SOURCES.txt").write_text(
        "RL-EDA QUBO instances by Olivier Goudet and upstream contributors.\n"
        f"Repository: https://github.com/GoudetOlivier/RL-EDA\nCommit: {commit}\n"
        "Directory: source_code/instances/QUBO\n"
        "Converted losslessly from upstream JSON: metadata and every ordered term retained.\n"
        "catalog.csv records original SHA-256, Git blob SHA-1, and converted TXT SHA-256.\n"
        "PUBOI_TERMS_V1: n N; terms M; then M rows: weight degree zero_based_indices...\n"
        "Rows retain upstream coefficients, not matrix entries: pair weight w gives Qij=Qji=w/2.\n"
        "Evaluation matches RL-EDA: maximize -(2x-1)^T Q (2x-1), no normalization.\n"
        "Upstream bound/objective metadata are retained verbatim and are not used to transform rewards.\n"
        "Instance IDs are 1..10; t=0..5 is selected using --epistasis.\n",
        encoding="utf-8", newline="\n")
    print(f"IMPORTED instances={len(catalog)} matrices_verified={len(catalog)} random_solutions_verified={16*len(catalog)} out={out}")
    return catalog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("instances/QUBO"))
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    import_instances(args.source_dir, args.out, args.commit)


if __name__ == "__main__":
    main()
