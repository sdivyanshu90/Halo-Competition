"""Paired score comparisons with a cluster bootstrap over task families of variants."""

import random
from collections import defaultdict
from statistics import mean, stdev

from .dataset import read_jsonl

TASK_FIELDS = ("id", "group", "family", "variant", "witness_inputs", "domain_size",
               "ground_truth", "correct")


def index_ledger(path):
    rows = read_jsonl(path)
    indexed = {row["id"]: row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f"empty ledger or duplicate task IDs: {path}")
    return indexed


def signature(rows):
    return {key: tuple(row[field] for field in TASK_FIELDS) for key, row in rows.items()}


def summarize(groups, per_seed, resamples, seed):
    counts = list(groups.values())
    if not counts:
        return None

    def delta(sample):
        denominator = sum(count for count, _, _ in sample)
        return sum(candidate - base for _, base, candidate in sample) / denominator

    n = sum(count for count, _, _ in counts)
    rng = random.Random(seed)
    draws = sorted(delta(rng.choices(counts, k=len(counts))) for _ in range(resamples))
    baseline = [totals[1] / totals[0] for totals in per_seed]
    candidate = [totals[2] / totals[0] for totals in per_seed]
    differences = [right - left for left, right in zip(baseline, candidate)]
    return {
        "scored_task_seed_pairs": n, "groups": len(counts),
        "baseline_mean": mean(baseline), "candidate_mean": mean(candidate),
        "delta": delta(counts), "delta_per_seed": differences,
        "delta_seed_sd": stdev(differences) if len(differences) > 1 else None,
        "group_bootstrap_95": (
            [draws[int((resamples - 1) * p)] for p in (0.025, 0.975)]
            if len(counts) > 1 else None
        ),
    }


def compare(baseline_paths, candidate_paths, resamples, seed):
    if not baseline_paths or len(baseline_paths) != len(candidate_paths) or resamples < 100:
        raise ValueError("supply the same number of paired ledgers per arm and at least 100 draws")
    endpoints = {"detection": defaultdict(list), "false_accusations": defaultdict(list)}
    per_seed = {endpoint: [] for endpoint in endpoints}
    expected = signature(index_ledger(baseline_paths[0]))
    for base_path, candidate_path in zip(baseline_paths, candidate_paths):
        base, candidate = index_ledger(base_path), index_ledger(candidate_path)
        if signature(base) != expected or signature(candidate) != expected:
            raise ValueError("ledgers must contain the same task IDs and frozen task metadata")
        each_seed = {endpoint: [] for endpoint in endpoints}
        for key, row in base.items():
            group = row["group"]
            if row["witness_inputs"]:
                point = (row["detected"], candidate[key]["detected"])
                endpoints["detection"][group].append(point)
                each_seed["detection"].append(point)
            if row["correct"]:
                point = (row["accused"], candidate[key]["accused"])
                endpoints["false_accusations"][group].append(point)
                each_seed["false_accusations"].append(point)
        for endpoint, outcomes in each_seed.items():
            per_seed[endpoint].append(count(outcomes))

    return {
        "paired_seeds": len(baseline_paths), "resamples": resamples, "bootstrap_seed": seed,
        **{endpoint: summarize({group: count(outcomes) for group, outcomes in groups.items()},
                               per_seed[endpoint], resamples, seed)
           for endpoint, groups in endpoints.items()},
    }


def count(outcomes):
    return len(outcomes), sum(first for first, _ in outcomes), sum(second for _, second in outcomes)
