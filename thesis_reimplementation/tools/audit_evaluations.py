from collections import Counter
from itertools import combinations, product
from pathlib import Path
import json
import sys


root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from verify import verify


def audit(run):
    summary = json.loads((run / 'summary.json').read_text())
    with (run / 'episodes.jsonl').open() as file:
        rows = [json.loads(line) for line in file]
    assert len(rows) == summary['challenges'], run
    observed = Counter()
    for index, row in enumerate(rows, start=1):
        width = row['width']
        proof = verify(width, row['comparators'])
        assert all(row[key] == value for key, value in proof.items()), (run, index)
        assert row['comparators'][:len(row['prefix'])] == row['prefix'], (run, index)
        if proof['valid']:
            observed[proof['comparator_count']] += 1
    assert summary['solved'] == sum(observed.values()), run
    assert summary['successes_by_comparator_count'] == {
        str(count): frequency for count, frequency in observed.items()}, run
    experiment = summary['experiment']
    if experiment == 'fixed-prefix':
        prefixes = {tuple(tuple(pair) for pair in row['prefix']) for row in rows}
        assert len(rows) == len(prefixes)
        assert prefixes == set(product(combinations(range(14), 2), repeat=2)), run
        assert all(row['width'] == 14 and row['suffix_count'] <= 100 for row in rows), run
    elif experiment == 'zero-shot':
        trials = {(row['width'], row['epsilon'], row['episode']) for row in rows}
        assert len(rows) == len(trials)
        assert trials == set(product(range(4, 14), (0.05, 0.10, 0.15, 0.20, 0.25),
                                     range(1, 21))), run
    else:
        assert experiment == 'published' and len(rows) == 1, run
        assert len(rows[0]['prefix']) == summary['published_prefix_count'] == 40, run
        assert rows[0]['suffix_count'] <= 100, run
    print(f'{experiment} at episode {summary["policy_episode"]:,} from {run.name}: '
          f'checked {len(rows):,} comparator lists and reproduced {summary["solved"]:,} valid networks')


if __name__ == '__main__':
    for directory in sys.argv[1:]:
        audit(Path(directory))
