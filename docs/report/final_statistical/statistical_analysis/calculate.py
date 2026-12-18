"""Retrospective statistical assessment. No fitting or holdout rescoring."""
from pathlib import Path
import csv
import math
import statistics
from scipy.stats import t, hypergeom

with Path(__file__).with_name("paired_ap.csv").open() as f:
    rows = list(csv.DictReader(f))
for name, selected in [("Three stability splits", [r for r in rows if r["partition"].startswith("Seed")]), ("All five splits", rows)]:
    d = [float(r["ap_200"]) - float(r["ap_500"]) for r in selected]
    n = len(d)
    mean = statistics.mean(d)
    sd = statistics.stdev(d)
    se = sd * math.sqrt(1/n + 1/4)
    statistic = mean/se
    width = t.ppf(.975, n-1)*se
    print(name, {"m":n,"mean":mean,"sd":sd,"t":statistic,"ci":(mean-width,mean+width),"p":2*t.sf(abs(statistic),n-1)})

capacities = [(16,5),(32,8),(63,10)]
probabilities = [float(hypergeom.sf(h-1,314,21,k)) for k,h in capacities]
order = sorted(range(len(probabilities)), key=probabilities.__getitem__)
adjusted = [0.0]*len(order)
previous = 0.0
for rank,i in enumerate(order):
    previous = max(previous, min(1.0, (len(order)-rank)*probabilities[i]))
    adjusted[i] = previous
for (k,h),raw,adj in zip(capacities,probabilities,adjusted):
    print({"k":k,"h":h,"expected":k*21/314,"p":raw,"holm":adj})
