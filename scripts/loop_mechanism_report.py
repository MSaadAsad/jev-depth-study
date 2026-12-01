"""Markdown report (and optional figures) from one or more mechanism.json files (no GPU needed)."""
import argparse
import json
import os
from pathlib import Path
import tempfile

BUCKETS = ('0', '1', '2', '3+')

INTRO = [
    'Pass 0 is the state entering the looped region; pass p >= 1 is the mixed state h_p after pass p '
    '(after the gated update for p >= 2). Probes are trained on depth 1-3 rows of the other folds and scored on '
    'held-out graphs (graph-grouped 5-fold cross-validation, ridge penalty chosen by inner 3-fold CV). Probe '
    'numbers are point estimates for one checkpoint, without intervals; steering effects have per-depth 95% '
    'bootstrap intervals over rows.',
    '',
    'Entity (mention) states average the last token of each mention in the premises. Because the model is causal '
    'and the premises precede the question, mention states cannot depend on the query: the mention-site rank probe '
    'split by depth 1-3 versus 4-6 is not an extrapolation test, only a split by sampled graph. Early mentions '
    'also precede premises that fix the entity\'s position. Chain-end entities (end distance 0) are mentioned once, '
    'interior entities twice, so per-bucket differences mix position with mention count.',
    '',
    'Rank errors are given in chain steps (rank units, 23 steps from end to end) as MAE and RMSE. Buckets 0-2 hold '
    'only two ranks each (one near each end) while bucket 3+ spans ranks 3 to 20, so a within-bucket R2 is not '
    'comparable across buckets; it is shown only to compare passes within one bucket. The pooled-variance R2 uses '
    'the variance of all targets. For the question-name rank probe, query entities sit at least d+1 steps from '
    'either end, so its end-distance buckets are confounded with query depth.',
    '',
    'The pair target sign(rank X - rank Y) equals the gold answer by construction (checked on every row). The '
    'learned pair probe reads the X and Y question-name states; the Y token comes after X, so this probe may read '
    'an answer already formed at the Y token rather than two positions. The number-line readout instead orders X '
    'and Y by the out-of-fold question-name rank predictions, sign(pred X - pred Y), with no pair-specific '
    'training.',
]


def pct(v):
    return '' if v is None else f'{v * 100:.1f}'


def num(v, digits=3):
    return '' if v is None else f'{v:.{digits}f}'


def load(paths):
    out = []
    for path in paths:
        data = json.loads(Path(path).read_text())
        check = data['rank_check']
        if check['answer_agreement'] != 1 or check['structural_failures']:
            raise ValueError(f'{path}: entity-rank recovery did not agree on every row')
        out.append((Path(path), data))
    return sorted(out, key=lambda item: (item[1]['run']['arm'], item[1]['run']['seed'] or 0))


def title(data):
    run = data['run']
    return f"{run['arm']} seed {run['seed']} K={run['applications']}"


def summary(entries):
    lines = ['## Summary', '',
             '| Checkpoint | Model acc d1-3 | Model acc d4-6 | Rank MAE steps pass 1 | Rank MAE steps pass K | '
             'Interior (3+) MAE steps pass 1 | Interior (3+) MAE steps pass K | Number line d4-6 pass 1 | '
             'Number line d4-6 pass K | Pair probe d4-6 pass K | Answer probe d4-6 pass K |',
             '|---|' + '---:|' * 10]
    for _, data in entries:
        k = str(data['run']['applications'])
        p1, pk = data['passes']['1'], data['passes'][k]
        acc = data['model_accuracy']
        lines.append(f"| {title(data)} | {pct(acc.get('trained'))} | {pct(acc.get('extrapolation'))} | "
                     f"{num(p1['rank']['all']['mae_steps'], 2)} | {num(pk['rank']['all']['mae_steps'], 2)} | "
                     f"{num(p1['rank']['by_end_distance']['3+']['mae_steps'], 2)} | "
                     f"{num(pk['rank']['by_end_distance']['3+']['mae_steps'], 2)} | "
                     f"{pct(p1['number_line'].get('extrapolation'))} | {pct(pk['number_line'].get('extrapolation'))} | "
                     f"{pct(pk['pair'].get('extrapolation'))} | {pct(pk['answer'].get('extrapolation'))} |")
    return lines


def rank_table(states, key, label):
    lines = [f'| {label} | MAE steps | RMSE steps | R2 | Spearman | Within-graph Spearman | '
             + ' | '.join(f'MAE / RMSE steps, end {b}' for b in BUCKETS) + ' | '
             + ' | '.join(f'R2 pooled var, end {b}' for b in BUCKETS) + ' |',
             '|---|' + '---:|' * 13]
    for name, block in sorted(states.items(), key=lambda kv: int(kv[0])):
        m = block[key]
        b = m['by_end_distance']
        lines.append(f"| {name} | {num(m['all']['mae_steps'], 2)} | {num(m['all']['rmse_steps'], 2)} | "
                     f"{num(m['all']['r2'])} | {num(m['all']['spearman'])} | {num(m['all'].get('within_graph_spearman'))} | "
                     + ' | '.join(f"{num(b[e]['mae_steps'], 2)} / {num(b[e]['rmse_steps'], 2)}" for e in BUCKETS) + ' | '
                     + ' | '.join(num(b[e]['r2_pooled_variance']) for e in BUCKETS) + ' |')
    lines += ['', f'Within-bucket R2 ({label.lower()}s within one bucket only): ']
    lines += ['| ' + label + ' | ' + ' | '.join(f'end {b}' for b in BUCKETS) + ' |', '|---|' + '---:|' * 4]
    for name, block in sorted(states.items(), key=lambda kv: int(kv[0])):
        b = block[key]['by_end_distance']
        lines.append(f'| {name} | ' + ' | '.join(num(b[e]['r2_within_bucket']) for e in BUCKETS) + ' |')
    return lines


def class_table(states, key, label):
    depths = sorted({d for block in states.values() for d in block[key]['by_depth']}, key=int)
    lines = [f'| {label} | ' + ' | '.join(f'd{d}' for d in depths) + ' | d1-3 | d4-6 |',
             '|---|' + '---:|' * (len(depths) + 2)]
    for name, block in sorted(states.items(), key=lambda kv: int(kv[0])):
        m = block[key]
        lines.append(f'| {name} | ' + ' | '.join(pct(m['by_depth'].get(d)) for d in depths)
                     + f" | {pct(m.get('trained'))} | {pct(m.get('extrapolation'))} |")
    return lines


def layer_table(layers):
    lines = ['| Block | Rank MAE steps | Rank MAE steps end 3+ | Query-name rank MAE steps | Number line d4-6 | '
             'Pair probe d4-6 | Answer probe d1-3 | Answer probe d4-6 |', '|---|' + '---:|' * 7]
    for name, block in sorted(layers.items(), key=lambda kv: int(kv[0])):
        lines.append(f"| {name} | {num(block['rank']['all']['mae_steps'], 2)} | "
                     f"{num(block['rank']['by_end_distance']['3+']['mae_steps'], 2)} | "
                     f"{num(block['query_rank']['all']['mae_steps'], 2)} | {pct(block['number_line'].get('extrapolation'))} | "
                     f"{pct(block['pair'].get('extrapolation'))} | {pct(block['answer'].get('trained'))} | "
                     f"{pct(block['answer'].get('extrapolation'))} |")
    return lines


def ci(cell):
    if cell is None or cell.get('ci95') is None:
        return ''
    lo, hi = cell['ci95']
    return f"{cell['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def steering_section(steer):
    lines = [f"Rows: {len(steer['row_ids'])} held-out fold-0 dev questions (not used to fit the fold-0 probes); "
             f"baseline accuracy {pct(steer['baseline_accuracy'])}%. The edit is applied to the mixed state h_p at the "
             'question-name X token, in place, so for p < K the next pass and its gated residual both see the edited '
             'state. A step of +a adds a*w/|w|^2 along a fold-0 rank-probe gradient w of that pass, which changes that '
             "probe's predicted normalized height by a (+ = toward the greater end; one chain step is 1/23 = 0.043). "
             'Two directions are steered: the mention-site rank probe ("rank") and the question-name rank probe '
             '("query_rank"). Prediction: positive steps raise the "X greater" (true) margin. Transfer check: each '
             "probe's predicted height change for the applied vector. Random control: "
             f"{steer['passes'][next(iter(steer['passes']))]['random']['n_directions']} directions drawn isotropically "
             f"in each probe's standardized space, with the raw norm of the step of size {steer['random_step']:g}; "
             'their mean change is summarized across directions.', '',
             '| Pass | Direction | Step | Mean change in margin | Sign as predicted | Flip rate | Predicted change, rank probe | '
             'Predicted change, query probe | Step norm / X norm |', '|---|---|---:|' + '---:|' * 6]
    for p, entry in sorted(steer['passes'].items(), key=lambda kv: int(kv[0])):
        for name, steps in entry['directions'].items():
            for step, r in steps.items():
                lines.append(f"| {p} | {name} | {step} | {num(r['mean_delta_margin'])} | {pct(r['predicted_sign_rate'])} | "
                             f"{pct(r['flip_rate'])} | {num(r['predicted_change']['rank'])} | "
                             f"{num(r['predicted_change']['query_rank'])} | {num(r['relative_norm'])} |")
    lines += ['', 'Random controls (mean change in margin per random direction, summarized across directions) and '
              'direction diagnostics:', '',
              '| Pass | Matched to | Mean | SD | Min | Max | Mean flip rate | Cosine rank vs query_rank | '
              'Max achieved-vs-intended norm difference | Rounding flag |', '|---|---|' + '---:|' * 8]
    for p, entry in sorted(steer['passes'].items(), key=lambda kv: int(kv[0])):
        for name, c in entry['random']['matched_to'].items():
            lines.append(f"| {p} | {name} | {num(c['mean'])} | {num(c['sd'])} | {num(c['min'])} | {num(c['max'])} | "
                         f"{pct(c['flip_rate_mean'])} | {num(entry['cosine_rank_query_rank'])} | "
                         f"{pct(entry['rounding']['max_norm_difference'])}% | "
                         f"{'FLAG' if entry['rounding']['flag'] else 'ok'} |")
    flagged = [p for p, e in steer['passes'].items() if e['rounding']['flag']]
    if flagged:
        lines += ['', f"Rounding flag: at pass(es) {', '.join(flagged)} the change achieved at the X site differed from "
                  'the intended vector by more than 10% in norm (model-dtype rounding); treat those effects with care.']
    top = f"{max(steer['grid'], key=abs):+g}"
    lines += ['', f'Per-depth effect of the step {top} (mean change in margin, 95% bootstrap interval over rows):', '',
              '| Pass | Depth | rank | query_rank | random (matched to rank) | random (matched to query_rank) |',
              '|---|---:|---:|---:|---:|---:|']
    for p, entry in sorted(steer['passes'].items(), key=lambda kv: int(kv[0])):
        cells = entry['directions']
        for d in sorted(cells['rank'][top]['by_depth'], key=int):
            lines.append(f"| {p} | {d} | {ci(cells['rank'][top]['by_depth'].get(d))} | "
                         f"{ci(cells['query_rank'][top]['by_depth'].get(d))} | "
                         f"{ci(entry['random']['matched_to']['rank']['by_depth'].get(d))} | "
                         f"{ci(entry['random']['matched_to']['query_rank']['by_depth'].get(d))} |")
    return lines


def ablation_table(ablation):
    depths = sorted(ablation['full']['by_depth'], key=int)
    lines = ['| Condition | ' + ' | '.join(f'd{d}' for d in depths) + ' | d1-3 | d4-6 |',
             '|---|' + '---:|' * (len(depths) + 2)]
    rows = [('all banks', ablation['full'])] + [(f'skip bank {j}', v) for j, v in sorted(ablation['skipped'].items())]
    for name, block in rows:
        lines.append(f'| {name} | ' + ' | '.join(pct(block['by_depth'][d]) for d in depths)
                     + f" | {pct(block.get('trained'))} | {pct(block.get('extrapolation'))} |")
    return lines


def figures(entries, out):
    os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'jev-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    made = []
    fig, axes = plt.subplots(1, len(entries), figsize=(4 * len(entries), 3.2), squeeze=False, sharey=True)
    for ax, (_, data) in zip(axes[0], entries):
        passes = sorted(data['passes'], key=int)
        for bucket in BUCKETS:
            values = [data['passes'][p]['rank']['by_end_distance'][bucket]['mae_steps'] for p in passes]
            ax.plot([int(p) for p in passes], [float('nan') if v is None else v for v in values], marker='o',
                    label=f'end distance {bucket}')
        ax.set_title(title(data), fontsize=9)
        ax.set_xlabel('pass')
    axes[0][0].set_ylabel('held-out rank error (MAE, chain steps)')
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'rank-error-by-pass.png', dpi=150)
    plt.close(fig)
    made.append('rank-error-by-pass.png')
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for _, data in entries:
        blocks = sorted(data['layers'], key=int)
        values = [data['layers'][b]['rank']['all']['mae_steps'] for b in blocks]
        ax.plot([int(b) for b in blocks], [float('nan') if v is None else v for v in values], label=title(data))
    ax.set_xlabel('decoder block (one pass)')
    ax.set_ylabel('held-out rank error (MAE, chain steps)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'rank-error-by-layer.png', dpi=150)
    plt.close(fig)
    made.append('rank-error-by-layer.png')
    return made


def markdown(entries, made):
    lines = ['# Loop mechanism analysis (dev split)', ''] + INTRO + ['']
    lines += summary(entries) + ['']
    for name in made:
        lines += [f'![{name}]({name})', '']
    for path, data in entries:
        run = data['run']
        lines += [f'## {title(data)}', '',
                  f"Checkpoint sha256 {run['checkpoint_sha256']}; source {run['provenance']['source_sha256'][:12]}; "
                  f"data {run['data_sha256'][:12]}; dtype {run['dtype']}; file {path.name}.", '',
                  f"Entity-rank recovery: {data['rank_check']['answer_agree']}/{data['rank_check']['n']} rows agree "
                  'with the gold answer.', '',
                  'Model accuracy at K (this run): ' + ', '.join(
                      f'd{d} {pct(v)}' for d, v in sorted(data['model_accuracy']['by_depth'].items(), key=lambda kv: int(kv[0])))
                  + '. One pass: ' + ', '.join(
                      f'd{d} {pct(v)}' for d, v in sorted(data['one_pass_accuracy']['by_depth'].items(), key=lambda kv: int(kv[0])))
                  + '.', '',
                  '### Rank probe (entity mentions; errors in chain steps)', ''] + rank_table(data['passes'], 'rank', 'Pass') + [
                  '', '### Question-name rank probe (buckets confounded with depth)', ''] + \
                  rank_table(data['passes'], 'query_rank', 'Pass') + [
                  '', '### Number-line readout (sign of question-name rank predictions, accuracy %)', ''] + \
                  class_table(data['passes'], 'number_line', 'Pass') + [
                  '', '### Pair probe (learned on question-name states; may read an answer formed at Y, accuracy %)', ''] + \
                  class_table(data['passes'], 'pair', 'Pass') + [
                  '', '### Answer probe (decision state, accuracy %)', ''] + class_table(data['passes'], 'answer', 'Pass') + [
                  '', '### Layer profile (pass 1 only)', ''] + layer_table(data['layers']) + [
                  '', '### Steering', ''] + steering_section(data['steering']) + ['', '### Bank ablation', '']
        if data['bank_ablation'] is None:
            lines += ['Not applicable: this checkpoint has no independent banks. For a shared loop, skipping pass j '
                      'leaves K-1 identical passes, which is the same computation as running K-1 passes, so the '
                      'K sweep (scripts/loop_pass_report.py) already covers it.', '']
        else:
            lines += ['Accuracy (%) when pass j keeps its input state (bank j skipped).', ''] + \
                     ablation_table(data['bank_ablation']) + ['']
        timings = data.get('timings_seconds_measured', {})
        if timings:
            lines += ['Measured stage times (s): ' + ', '.join(f'{k} {v:.1f}' for k, v in timings.items()) + '.', '']
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', nargs='+', type=Path, help='mechanism.json files')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--no-figures', action='store_true')
    args = p.parse_args(argv)
    entries = load(args.inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    made = [] if args.no_figures else figures(entries, args.out)
    (args.out / 'REPORT.md').write_text(markdown(entries, made))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
