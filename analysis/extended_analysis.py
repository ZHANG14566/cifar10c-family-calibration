"""Compute supplementary metrics and export CSV files from the formal prediction archive.

From the project root: python analysis/extended_analysis.py
"""
import argparse
import csv
import json
from pathlib import Path


import numpy as np

OUT = Path(__file__).resolve().parent
FAMILIES = ("noise", "blur", "weather", "digital")

def scores(logits, labels):
    z = logits.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    denom = np.exp(z).sum(axis=1)
    p = np.exp(z) / denom[:, None]
    row = np.arange(len(labels))
    return dict(conf=p.max(axis=1), hit=(p.argmax(axis=1) == labels),
                nll=np.log(denom) - z[row, labels],
                brier=(p*p).sum(axis=1) - 2*p[row, labels] + 1)

def bins(score, mask, k):
    conf = score["conf"][mask]
    hit = score["hit"][mask]
    idx = np.digitize(conf, np.linspace(0, 1, k+1)[1:-1])
    count = np.bincount(idx, minlength=k)
    conf_sum = np.bincount(idx, weights=conf, minlength=k)
    hit_sum = np.bincount(idx, weights=hit, minlength=k)
    return count, conf_sum, hit_sum

def metrics(score, mask):
    count, conf_sum, hit_sum = bins(score, mask, 15)
    return dict(acc=score["hit"][mask].mean(), conf=score["conf"][mask].mean(),
                nll=score["nll"][mask].mean(), brier=score["brier"][mask].mean(),
                ece=np.abs(conf_sum-hit_sum).sum()/count.sum())

def save_csv(name, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main(project):
    d = np.load(project/"results/predictions/formal_logits.npz")
    formal = json.loads((project/"results/formal_results.json").read_text())
    meta = formal["meta"]
    ids, y, family, sev, op = (d[k] for k in ("image_ids","labels","families","sev","corruptions"))
    sealed = np.load(project/"splits/eval_ids.npy")
    fit = np.load(project/"splits/fit_ids.npy")
    val = np.load(project/"splits/val_ids.npy")
    assert len(np.unique(np.concatenate([sealed, fit, val]))) == 10000
    assert (len(sealed), len(fit), len(val)) == (8000, 1500, 500)
    assert set(np.unique(op)) == set(meta["corruptions"]) and set(sev) == {2,4}
    for c in meta["corruptions"]:
        for s in (2,4):
            assert np.array_equal(np.sort(ids[(op==c)&(sev==s)]),np.sort(sealed))
    scores_by = {k:scores(d[key],y) for k,key in zip("ABCD",("raw","B","C","D"))}
    for k in "BCD":
        assert np.array_equal(d["raw"].argmax(1), d[k].argmax(1))
    all_rows = np.ones(len(y),dtype=bool)
    masks = [("all","all",all_rows)]
    masks += [("severity",str(s),sev==s) for s in (2,4)]
    masks += [("family",f,family==f) for f in FAMILIES]
    masks += [("corruption",c,op==c) for c in meta["corruptions"]]
    masks += [("cell",f"{c}/{s}",(op==c)&(sev==s)) for c in meta["corruptions"] for s in (2,4)]
    summary=[]
    for level, group,mask in masks:
        for k,score in scores_by.items():
            m=metrics(score,mask)
            if level=="all":
                for field in ("nll","ece","acc"):
                    assert abs(m[field]-formal[k][field]) < 2e-7
            summary.append(dict(level=level,group=group,setting=k,n=int(mask.sum()),**m))
    save_csv("extended_scores",summary)
    sweep=[]
    for k in (5,10,15,20,30,50):
        row={"bins":k}
        for a,score in scores_by.items():
            n,c,h=bins(score,all_rows,k)
            row[a]=np.abs(c-h).sum()/n.sum()
        sweep.append(row)
    save_csv("bin_sensitivity",sweep)
    route=[]
    for source in FAMILIES:
        mask=(family==source)
        for choice in ("global",)+FAMILIES:
            t=meta["T_C"] if choice=="global" else meta["per_family_T"][choice]
            m=metrics(scores(d["raw"][mask].astype(float)/t,y[mask]),np.ones(mask.sum(),bool))
            route.append(dict(family=source,route=choice,temperature=t,**m))
    save_csv("routing",route)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",type=Path,default=OUT.parent)
    main(ap.parse_args().project.resolve())
