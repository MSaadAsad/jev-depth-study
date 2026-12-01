"""Render preliminary research figures from saved summaries; no model execution."""
import json
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/jev-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('output/figures')
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': '#26364a', 'text.color': '#15283c',
                     'xtick.color': '#43556a', 'ytick.color': '#43556a',
                     'axes.edgecolor': '#a5b0bb', 'savefig.facecolor': '#fafbfc'})


def canvas(title, subtitle):
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#fafbfc')
    ax.set_facecolor('#fafbfc')
    fig.subplots_adjust(left=.13, right=.94, top=.76, bottom=.24)
    fig.text(.08, .94, 'JEVK5 4B  /  PRELIMINARY RESULTS', fontsize=11, color='#52667c', weight='bold')
    fig.text(.08, .875, title, fontsize=25, weight='bold')
    fig.text(.08, .82, subtitle, fontsize=13)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=180)
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)


context = json.loads(Path('runs/context-sweep/summary.json').read_text())['conditions']
fig, ax = canvas('One stated fact. More context. More errors.', 'Same 300 one-hop questions; the answer-giving fact is always present.')
x = np.array([r['premises'] for r in context])
y = np.array([r['acc'] * 100 for r in context])
lo = np.array([r['acc_wilson_lo'] * 100 for r in context])
hi = np.array([r['acc_wilson_hi'] * 100 for r in context])
ax.errorbar(x, y, yerr=[np.maximum(0, y-lo), np.maximum(0, hi-y)], color='#147d92', lw=2.5,
            marker='o', markersize=9, capsize=5, elinewidth=1.5)
for a, b in zip(x, y):
    ax.annotate(f'{b:.1f}%', (a, b), xytext=(0, 13), textcoords='offset points', ha='center', weight='bold', fontsize=16)
ax.set(xlim=(-.5, 26.5), ylim=(0, 110), xticks=x, yticks=[0, 25, 50, 75, 100], xlabel='Number of premises in the prompt', ylabel='Accuracy (%)')
ax.axhline(50, color='#b4bdc6', ls='--', lw=1)
ax.text(24.8, 47, 'Chance', ha='right', fontsize=11, color='#69798a')
ax.grid(axis='y', alpha=.15)
fig.text(.08, .16, 'Error bars: 95% Wilson intervals. Balanced answers; JevK5 v0.3.', fontsize=11)
fig.text(.08, .095, 'Context length, entity count and fact position change together.\nThis is context sensitivity, not a measured reasoning-depth ceiling.', fontsize=11, color='#52667c', linespacing=1.5)
save(fig, '01-context-sensitivity')

summary = json.loads(Path('runs/query-confirmation/summary.json').read_text())
fig, ax = canvas('Patching fact-sensitive internal states.', '100 fresh one-hop questions, each with 25 premises. Baseline: 71%.')
kinds = ['same', 'neutral', 'opposite']
labels = ['Correct fact\n87% accuracy', 'Unrelated fact\n72% accuracy', 'Reversed fact\n50% accuracy']
colors = ['#147d92', '#75869a', '#c15d49']
for i, (kind, color) in enumerate(zip(kinds, colors)):
    row = summary['effects'][kind]
    val = row['accuracy_change'] * 100
    low, high = np.array(row['accuracy_change_ci95']) * 100
    ax.errorbar(val, 2-i, xerr=[[val-low], [high-val]], fmt='o', color=color, markersize=11, capsize=6, elinewidth=3)
    ax.annotate(f'{val:+.0f} pp', (val, 2-i), xytext=(0, 19), textcoords='offset points', ha='center', weight='bold', fontsize=16, color=color)
ax.axvline(0, color='#9aa6b2', ls='--', lw=1.5)
ax.set(yticks=[2, 1, 0], yticklabels=labels, ylim=(-.6, 2.7), xlim=(-35, 30),
       xlabel='Accuracy change vs. unpatched baseline (percentage points)')
ax.grid(axis='x', alpha=.15)
fig.subplots_adjust(left=.26)
fig.text(.08, .165, 'Donor prompt → layer-16 states at both question names → long-context run', fontsize=11, weight='bold')
fig.text(.08, .10, 'Points: paired changes; bars: pointwise 95% paired bootstrap intervals.\nCorrect-fact patch: 17 errors fixed, 1 correct answer broken. All self-controls passed.', fontsize=11, color='#52667c', linespacing=1.5)
fig.text(.08, .045, 'One model and task family. Donor content matters; the reasoning mechanism is not yet identified.', fontsize=10, color='#52667c')
save(fig, '02-fact-sensitive-patching')
print(OUT.resolve())
