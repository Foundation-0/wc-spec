"""Paired, descriptive R03 -> R04 changes on the same benchmark and decoding mode.

Run: python -I -B scripts/paired_round04_retention.py
Reads the sealed round summaries only; does not generate or execute proofs.
The union uses more attempts than a direct proof. Never pool modes or count
benchmark-generation seeds as independent training runs.
"""
import csv
import json
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'
ROUNDS = ('round_03_gemma31b_stage3', 'round_04_t2_recovery')
HEADLINES = {'pass1': 'pass1_passed', 'pass4': 'pass4_passed',
             'k2_repl': 'pass_k2_repl_passed', 'union': 'combined_pass4_or_k2_passed'}


def paired_results():
    old, new = [json.loads((EXPERIMENTS / r / 'results.json').read_text(encoding='utf-8')) for r in ROUNDS]
    meta = old['benchmark']
    if meta != new['benchmark'] or old['model_id'] != new['model_id']:
        raise ValueError('Different benchmark or model: cannot pair these receipts')
    # The fresh benchmark names tasks by seed, tier and zero-based within-tier index.
    seeds, tiers, n = meta['seeds'], meta['tiers'], meta['total_theorems']
    per_cell, remainder = divmod(n, len(seeds) * len(tiers))
    if remainder:
        raise ValueError('Expected balanced benchmark')
    population = {t: {f'fresh_s{s}_{t}_{j:02d}' for s in seeds for j in range(per_cell)} for t in tiers}
    population['all'] = set.union(*population.values())
    sets = []
    for result in (old, new):
        passed = {}
        for mode in ('pass1', 'pass4', 'k2_repl'):
            ids = result['passed_task_ids'][mode]
            passed[mode] = set(ids)
            if len(set(ids)) != len(ids) or not passed[mode] <= population['all']:
                raise ValueError(f'Duplicate or unrecognized task IDs in {mode}')
        passed['union'] = passed['pass4'] | passed['k2_repl']
        for tier, eligible in population.items():
            summary = result['headline'] if tier == 'all' else result['by_tier'][tier]
            if any(len(eligible & passed[m]) != summary[col] for m, col in HEADLINES.items()):
                raise ValueError(f'Counts do not reproduce published metrics in {tier}')
        sets.append(passed)
    for mode in HEADLINES:
        for tier in ('all', *tiers):
            eligible = population[tier]
            a, b = [s[mode] & eligible for s in sets]
            yield dict(mode=mode, tier=tier, n=len(eligible), r03=len(a), r04=len(b),
                       retained=len(a & b), newly_solved=len(b - a), lost=len(a - b),
                       neither=len(eligible - (a | b)), net=len(b) - len(a))


if __name__ == '__main__':
    rows = list(paired_results())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
