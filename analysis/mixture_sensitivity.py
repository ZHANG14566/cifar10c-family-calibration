"""Reweight the reference predictions while keeping the two fitted routing rules fixed."""
import argparse
import json
from pathlib import Path
import numpy as np
from review_controls import centered, entropy, scores

HERE = Path(__file__).resolve().parent


def analyze(project):
    with np.load(project / "results/predictions/formal_logits.npz") as f:
        z, d, labels, groups = centered(f["raw"]), f["D"], f["labels"], f["families"]
    e = json.loads((HERE / "review_controls.json").read_text())["entropy"]
    scale = np.array(e["temperatures"])[np.searchsorted(e["cuts"], entropy(z))]
    profiles = {}
    by_predicted_class = {}
    for rule, logits in {"D": d, "E": z/scale[:, None]}.items():
        sc = scores(logits, labels)
        bins = np.digitize(sc["conf"], np.linspace(0, 1, 16)[1:-1])
        residual = sc["conf"] - sc["hit"]
        cells = 15*np.argmax(logits, axis=1) + bins
        by_predicted_class[rule] = np.abs(np.bincount(cells, weights=residual)).sum()/len(labels)
        profiles[rule] = {}
        for group in np.unique(groups):
            m = groups == group
            profiles[rule][str(group)] = np.bincount(bins[m], weights=residual[m], minlength=15)/m.sum()
    def evaluate(rule, share):
        profile = profiles[rule]
        g = [share*profile["noise"]] + [
            (1-share)/3*profile[name] for name in ("blur", "weather", "digital")]
        return {"pooled": np.abs(np.sum(g, axis=0)).sum(), "within": np.abs(g).sum()}
    out = {str(p): {r: evaluate(r, p) for r in profiles} for p in (0., .1, .2, .3, .4, .5, 1.)}
    for r, expected in [("D",.02109574), ("E",.00954740)]:
        assert abs(out["0.2"][r]["pooled"] - expected) < 1e-6
    for p, res in out.items():
        print(p, " ".join(f"{k} {v['pooled']*100:.2f}/{v['within']*100:.2f}" for k,v in res.items()))
    print("Predicted-class conditional ECE", by_predicted_class)
    out["predicted_class_ece_reference"] = by_predicted_class
    (HERE / "mixture_scores.json").write_text(json.dumps(out, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    analyze(parser.parse_args().project)

