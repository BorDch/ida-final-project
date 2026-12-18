"""Render the two supplementary statistical figures from saved summaries only.

Run: python statistical_analysis/plot.py
No fitting, new predictions, holdout rescoring, or network access.
"""
from pathlib import Path
import csv
import math
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, LogLocator, NullLocator
import numpy as np
from scipy.stats import t, hypergeom

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'figures'
OUT.mkdir(exist_ok=True)
B, O, D, M, L = '#225E87', '#B24A25', '#253746', '#607787', '#DDE6EA'
plt.rcParams.update({'font.size': 9.4, 'axes.titlesize': 10.3,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 8,
    'axes.labelsize': 9.3, 'font.family': 'DejaVu Sans', 'text.color': D,
    'axes.labelcolor': D, 'axes.edgecolor': M, 'axes.linewidth': .7,
    'xtick.color': D, 'ytick.color': D, 'xtick.labelsize': 8.6,
    'ytick.labelsize': 8.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'axes.axisbelow': True, 'grid.color': L,
    'grid.linewidth': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})

def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', metadata={'CreationDate': None, 'Creator': 'SECOM Team 29'})
    plt.close(fig)

with (ROOT / 'paired_ap.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 25 and len({(r['partition'], r['fold']) for r in rows}) == 25
subsets = [[r for r in rows if r['partition'].startswith('Seed')], rows]
assert [len(s) for s in subsets] == [15,25]
fig, ax = plt.subplots(figsize=(6.57, 2.25), layout='constrained')
fig.set_constrained_layout_pads(w_pad=.04, h_pad=.03)
ax.axvspan(-.06, 0, color=B, alpha=.045, zorder=0)
ax.axvline(0, color=M, linestyle='--', linewidth=1.1, zorder=1)
for y, subset, marker, color in zip([1,0], subsets, ['o','s'], [B,M]):
    diffs = [float(r['ap_200']) - float(r['ap_500']) for r in subset]
    n = len(diffs)
    mean = statistics.mean(diffs)
    width = t.ppf(.975, n-1)*statistics.stdev(diffs)*math.sqrt(1/n+1/4)
    ax.errorbar(mean,y,xerr=width,fmt=marker, color=color, markersize=6,
                markerfacecolor=color if y==1 else 'white', markeredgewidth=1.3,
                capsize=4, elinewidth=1.7, zorder=3)
    ax.annotate(f'{mean:+.4f}',(mean,y),xytext=(0,10),textcoords='offset points',
                ha='center',va='bottom',fontsize=9,color=D)
ax.set(yticks=[1,0],yticklabels=['Three stability partitions\n15 paired folds','All five partitions\n25 paired folds'],
       xlim=(-.06,.03),ylim=(-.45,1.60),xticks=[-.06,-.04,-.02,0,.02],
       xlabel='Mean AP difference (200 minus 500 trees)')
ax.tick_params(axis='y',length=0,pad=6)
ax.spines['left'].set_visible(False)
ax.grid(axis='x',alpha=.7)
ax.text(-.03,1.46,'Favors 500 trees',ha='center',va='center',fontsize=8.8,color=D)
ax.text(.015,1.46,'Favors 200 trees',ha='center',va='center',fontsize=8.8,color=D)
save(fig,'stat_intervals')

# Fixed holdout population and nominal 10% inspection queue from Table 6.
N,F,k,h = 314,21,32,8
rv=hypergeom(N,F,k)
p=float(rv.sf(h-1))
assert abs(p-0.00038607115637047477)<1e-14
fig,(a,b)=plt.subplots(1,2,figsize=(6.57,2.62),layout='constrained',width_ratios=[1.12,1])
fig.set_constrained_layout_pads(w_pad=.04,h_pad=.035,wspace=.08)
x=np.arange(0,12)
a.bar(x,rv.pmf(x),width=.72,color=[B if i<h else O for i in x],zorder=3)
a.axvline(k*F/N,ls='--',color=M,lw=1.1)
a.axvline(h,ls=':',color=O,lw=1.3)
a.text(3.0,.302,'Expected: 2.14',color=D,fontsize=8.4,ha='left')
a.annotate('Observed: 8',xy=(h,.004),xytext=(7.8,.105),ha='center',fontsize=8.7,color=O,
           arrowprops=dict(arrowstyle='-',color=O,lw=.9))
a.set(xlim=(-.6,11.6),ylim=(0,.335),xticks=[0,2,4,6,8,10],
      xlabel='Failures found ($x$)',ylabel='Probability $P(X=x)$')
a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
a.set_title('A   Random-review distribution')
a.grid(axis='y')
x2=np.arange(5,13)
q=rv.sf(x2-1)
b.scatter(x2,q,c=[O if i==h else B for i in x2],s=[40 if i==h else 21 for i in x2],zorder=3)
b.axvline(h,ls=':',color=O,lw=1)
b.axhline(p,ls=':',color=O,lw=.8)
b.annotate('At least 8:\n0.0386%',xy=(h,p),xytext=(8.65,0.005),ha='left',va='center',fontsize=8.6,color=O,
           arrowprops=dict(arrowstyle='-',color=O,lw=.9))
b.set(yscale='log',ylim=(1e-9,.15),xlim=(4.6,12.4),xticks=[5,6,7,8,9,10,11,12],
      xlabel='Failure count threshold ($x$)',ylabel='Upper tail $P(X\\geq x)$')
b.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
b.yaxis.set_minor_locator(NullLocator())
b.set_title('B   Rare-event tail (log scale)')
b.grid(axis='y')
save(fig,'stat_random_yield')
print('Wrote stat_intervals.pdf and stat_random_yield.pdf')
