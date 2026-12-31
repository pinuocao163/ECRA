"""Reliability-filter replay with paired cluster-bootstrap intervals.

Reads <run-dir>/<seed>/test_predictions.jsonl of the variant that fuses every valid turn, e.g.

    python scripts/filter_intervals.py --run-dir outputs/iemocap/ablations/all_records_xi
    python scripts/filter_intervals.py --run-dir outputs/m3ed/ablations/all_records_xi --cluster-key series

Each draw resamples whole dialogues (or series) and keeps all seeds of a cluster together,
because the seeds share the same test turns.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecra.cache import read_jsonl
from ecra.cli import _attach_self_consistency
from ecra.consensus import alternative_filters_replay, filter_replay_analysis


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cluster-key", default="vid")
    parser.add_argument("--delta-gamma", type=float, default=0.85)
    parser.add_argument("--delta-rho", type=float, default=0.60)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-consistency-file")
    parser.add_argument("--cache-file")
    parser.add_argument("--include-alternative-filters", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    paths = sorted(run_dir.glob("*/test_predictions.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no <seed>/test_predictions.jsonl under {args.run_dir}")
    runs = [read_jsonl(p) for p in paths]
    work_dir = run_dir.parents[1] if run_dir.parent.name == "ablations" else run_dir.parent
    runs = _attach_self_consistency(
        runs,
        work_dir,
        sc_file=args.self_consistency_file,
        cache_file=args.cache_file,
    )
    report = filter_replay_analysis(
        runs,
        delta_gamma=args.delta_gamma,
        delta_rho=args.delta_rho,
        cluster_key=args.cluster_key,
        draws=args.bootstrap_draws,
        seed=args.seed,
    )
    if args.include_alternative_filters:
        report["alternative_filters"] = alternative_filters_replay(
            runs,
            delta_gamma=args.delta_gamma,
            delta_rho=args.delta_rho,
            cluster_key=args.cluster_key,
            draws=args.bootstrap_draws,
            seed=args.seed,
        )
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
