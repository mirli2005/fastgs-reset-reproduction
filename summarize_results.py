"""Export run metrics and scene-balanced deltas against matched baselines."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from run_experiments import METRICS, read_metrics

METADATA = ("profile", "variant", "scene", "seed", "iterations")
DELTA_FIELDS = tuple("delta_" + key for key in METRICS)


def completed_runs(root):
    for path in sorted(root.glob("**/job.json")):
        settings = json.loads(path.read_text())
        for attempt in sorted(path.parent.glob("attempt_*"), reverse=True):
            if not (attempt / "complete").is_file():
                continue
            scores = read_metrics(attempt / "results.json", settings["iterations"])
            if len(scores) != len(METRICS):
                raise ValueError("Missing metrics in " + str(attempt))
            diagnostic = attempt / "diagnostics.json"
            final = json.loads(diagnostic.read_text()).get("final", {}) if diagnostic.is_file() else {}
            yield dict(
                {key: settings[key] for key in METADATA}, **scores,
                gaussians=final.get("num_gaussians"),
                training_seconds=final.get("training_time_sec"),
                dataset_scene=settings["source"], run=attempt.relative_to(root),
            )
            break


def comparable_key(row):
    return tuple(row[key] for key in ("profile", "scene", "seed", "iterations", "dataset_scene"))


def matched_deltas(runs):
    baseline = {comparable_key(row): row for row in runs if row["variant"] == "baseline"}
    by_scene = defaultdict(list)
    unpaired = 0
    for row in runs:
        if row["variant"] == "baseline":
            continue
        match = baseline.get(comparable_key(row))
        if match is None:
            unpaired += 1
            continue
        key = tuple(row[name] for name in ("profile", "variant", "iterations", "scene"))
        by_scene[key].append({column: row[metric] - match[metric]
                              for column, metric in zip(DELTA_FIELDS, METRICS)})
    scenes = []
    by_variant = defaultdict(list)
    for (profile, variant, iterations, scene), deltas in sorted(by_scene.items()):
        scores = {key: mean(d[key] for d in deltas) for key in DELTA_FIELDS}
        scenes.append(dict(profile=profile, variant=variant, iterations=iterations, scene=scene,
                           paired_seeds=len(deltas), **scores))
        by_variant[(profile, variant, iterations)].append(scores)
    summary = []
    for (profile, variant, iterations), scores in sorted(by_variant.items()):
        summary.append(dict(
            profile=profile, variant=variant, iterations=iterations, scenes=len(scores),
            psnr_wins=sum(score["delta_PSNR"] > 0 for score in scores),
            delta_PSNR_sd=stdev(score["delta_PSNR"] for score in scores) if len(scores) > 1 else None,
            **{key: mean(score[key] for score in scores) for key in DELTA_FIELDS},
        ))
    return scenes, summary, unpaired


def write_table(path, rows, columns):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("tables"))
    args = parser.parse_args()
    rows = list(completed_runs(args.runs))
    if not rows:
        parser.exit(1, "No completed runs found under {}\n".format(args.runs))
    scenes, variants, unpaired = matched_deltas(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "runs.csv", rows,
                (*METADATA, *METRICS, "gaussians", "training_seconds", "dataset_scene", "run"))
    write_table(args.output / "scene_deltas.csv", scenes,
                ("profile", "variant", "iterations", "scene", "paired_seeds", *DELTA_FIELDS))
    write_table(args.output / "summary.csv", variants,
                ("profile", "variant", "iterations", "scenes", "psnr_wins", *DELTA_FIELDS, "delta_PSNR_sd"))
    print("{} completed runs, {} matched scene comparisons, {} unpaired runs.".format(len(rows), len(scenes), unpaired))


if __name__ == "__main__":
    main()
