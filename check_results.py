import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent / 'labram_edge_20261220' / 'project'


def percentile99(values):
    return statistics.quantiles(values, n=100, method='inclusive')[-1]


def check_cpu():
    directory = ROOT.parents[1] / 'cpu'
    groups = {(model, order): [] for model in ('fp', 'pc') for order in ('forward', 'reverse')}
    with (directory / 'timings.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            values = groups[row['model'], row['order']]
            elapsed = float(row['wall_ms'])
            if int(row['iteration']) != len(values) or not 0 < elapsed < math.inf:
                raise ValueError('Invalid CPU timing record')
            values.append(elapsed)
    with (directory / 'summary.csv').open(newline='') as stream:
        remaining = set(groups)
        for row in csv.DictReader(stream):
            key = row['model'], row['order']
            if key not in remaining or len(groups[key]) != 128:
                raise ValueError('Incomplete CPU series')
            remaining.remove(key)
            values = groups[key]
            median, tail = statistics.median(values), percentile99(values)
            if not (math.isclose(median, float(row['p50_ms'])) and math.isclose(tail, float(row['p99_ms']))):
                raise ValueError('CPU percentiles do not match the recorded summary')
            print(f"CPU {row['model']} {row['order']}: P50 {median:.3f} ms, P99 {tail:.3f} ms")
    if remaining:
        raise ValueError('Missing CPU percentile summary')
    means = [statistics.mean(statistics.median(groups[model, order]) for order in ('forward', 'reverse'))
             for model in ('fp', 'pc')]
    print(f'CPU mean of P50s: {means[0]:.2f} -> {means[1]:.2f} ms ({100*(1-means[1]/means[0]):.2f}% lower)')


def main():
    check_cpu()
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    summary = json.loads((ROOT / 'summary.json').read_text())
    arms = protocol['arms']
    timings = {(engine, run): [] for engine in range(len(arms)) for run in range(5)}
    with (ROOT / 'repeat.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            group = timings[int(row['engine']), int(row['round'])]
            elapsed = float(row['wall_ms'])
            if int(row['request']) != len(group) or not 0 < elapsed < math.inf:
                raise ValueError(f'Invalid timing record: {row}')
            group.append(elapsed)
    medians = {}
    for engine, name in enumerate(arms):
        rounds = [timings[engine, run] for run in range(5)]
        if list(map(len, rounds)) != [240, 240, 240, 240, 2400]:
            raise ValueError(f'Incomplete timing series for {name}')
        continuous = rounds.pop()
        short = [value for run in rounds for value in run]
        measured = dict(p50=statistics.median(short), worst_p99=max(map(percentile99, rounds)),
                        long_p50=statistics.median(continuous), long_p99=percentile99(continuous),
                        short_over_4ms=sum(value > 4 for value in short),
                        long_over_4ms=sum(value > 4 for value in continuous))
        for field, value in measured.items():
            expected = summary['metrics'][name][field]
            if not math.isclose(value, expected, rel_tol=1e-10):
                raise ValueError(f'{name} {field}: {value} != {expected}')
        medians[name] = measured['p50']
        print(f'{name}: P50 {measured["p50"]:.3f} ms, worst P99 {measured["worst_p99"]:.3f} ms')
    for baseline in ('smooth', 'input80'):
        reduction = 100 * (1 - medians['norm'] / medians[baseline])
        if not math.isclose(reduction, summary['reduction_pct'][baseline]['p50']):
            raise ValueError(f'Incorrect reduction vs {baseline}')
        print(f'GPU norm vs {baseline}: {reduction:.2f}% lower P50')
    print(f'PASS: {sum(map(len, timings.values())):,} timings')
    disagreements = summary['metrics'][protocol['candidate']]['disagreements']
    if disagreements > 11:
        print(f'NO-GO: {disagreements} reported disagreements exceed the limit of 11')


if __name__ == '__main__':
    main()
