"""Run once with --infer and the original project data, or rescore the included cache."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from review_controls import centered, entropy, summary, scores

HERE = Path(__file__).resolve().parent
OPERATORS = {"speckle_noise": "noise", "gaussian_blur": "blur",
             "spatter": "weather", "saturate": "digital"}
LEVELS = (2, 4)
CACHE = HERE / "extra_operator_logits.npz"


def infer(project, ids):
    import torch
    sys.path.insert(0, str(project))
    from src import config
    from src.model import load_model
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device).to(memory_format=torch.channels_last)
    mean = torch.tensor(config.CIFAR_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(config.CIFAR_STD, dtype=torch.float32).view(1, 3, 1, 1)
    labels = np.load(config.CIFAR10_C_DIR / "labels.npy").reshape(5, 10000)
    assert np.all(labels == labels[0])
    assert set(OPERATORS).isdisjoint(config.STANDARD_15)
    with np.load(project / "results/predictions/formal_allcorr_logits.npz") as full:
        assert np.array_equal(labels[0], full["clean_labels"])

    @torch.inference_mode()
    def predict(operator, level, selection):
        data = np.load(config.CIFAR10_C_DIR / (operator + ".npy"), mmap_mode="r")
        assert data.shape == (50000, 32, 32, 3)
        batches = []
        for start in range(0, len(selection), 128):
            rows = (level-1)*10000 + selection[start:start+128]
            x = torch.from_numpy(data[rows]).permute(0, 3, 1, 2).float().div_(255)
            batches.append(model(((x-mean)/std).to(device)).cpu().numpy())
        return np.concatenate(batches)

    # Check the independent inference path against raw logits used for the main table.
    anchor_ids = ids[:1024]
    anchor = predict("gaussian_noise", 2, anchor_ids)
    with np.load(project / "results/predictions/formal_logits.npz") as original:
        mask = (original["corruptions"] == "gaussian_noise") & (original["sev"] == 2)
        order = dict(zip(original["image_ids"][mask], original["raw"][mask]))
        reference = np.stack([order[i] for i in anchor_ids])
        differences = np.abs(anchor-reference)
        agreement = np.mean(anchor.argmax(1) == reference.argmax(1))
        print("Anchor mean/max absolute logit difference and class agreement:",
              differences.mean(), differences.max(), agreement, flush=True)
        assert differences.mean() < 0.01 and agreement > 0.995
    arrays = dict(ids=ids, labels=labels[0, ids], levels=np.array(LEVELS),
                  anchor_ids=anchor_ids, anchor_logits=anchor, device=device)
    for name in OPERATORS:
        arrays[name] = np.stack([predict(name, s, ids) for s in LEVELS])
        print("Computed", name, flush=True)
    np.savez_compressed(CACHE, **arrays)


def run(project, fresh):
    ids = np.load(project / "splits/eval_ids.npy")
    assert len(np.unique(ids)) == len(ids) == 8000
    if fresh:
        infer(project, ids)
    formal = json.loads((project / "results/formal_results.json").read_text())["meta"]
    assert set(OPERATORS).isdisjoint(formal["corruptions"])
    route = json.loads((HERE / "review_controls.json").read_text())["entropy"]
    out = {}
    with np.load(CACHE) as cache:
        assert np.array_equal(cache["ids"], ids) and tuple(cache["levels"]) == LEVELS
        y = np.tile(cache["labels"], len(LEVELS))
        pooled = {rule: [] for rule in "CDE"}
        for op, family in OPERATORS.items():
            assert cache[op].shape == (2, len(ids), 10)
            z = centered(cache[op].reshape(-1, 10))
            bins = np.searchsorted(route["cuts"], entropy(z))
            temps = {"C": formal["T_C"], "D": formal["per_family_T"][family],
                     "E": np.array(route["temperatures"])[bins, None]}
            out[op] = {}
            for rule, t in temps.items():
                scaled = z / t
                pooled[rule].append(scaled)
                out[op][rule] = summary(scaled, y, 1)
        out["pooled"] = {r: summary(np.concatenate(rows), np.tile(y, 4), 1)
                         for r, rows in pooled.items()}
        # Each operator contributes two views of each ID, in the identical ID order.
        n = len(ids)
        id_index = np.tile(np.arange(n), 8)
        standard = set(formal["corruptions"])
        freq = np.repeat([len(standard.intersection(formal["corruptions_by_family"][f]))/15
                          for f in OPERATORS.values()], 2*n)/(2*n)
        assert np.isclose(freq.sum(), 1)
        weighted, replicates = {}, {}
        draws = np.random.default_rng(817).integers(n, size=(500, n))
        for rule, rows in pooled.items():
            s = scores(np.concatenate(rows), np.tile(y, 4))
            bins = np.digitize(s["conf"], np.linspace(0, 1, 16)[1:-1])
            gap = s["conf"] - s["hit"]
            weighted[rule] = dict(nll=np.sum(freq*s["nll"]),
                                  ece=np.abs(np.bincount(bins, weights=freq*gap)).sum())
            gaps = np.bincount(15*id_index+bins, weights=gap, minlength=n*15).reshape(n, 15)
            losses = s["nll"].reshape(8,n).mean(axis=0)
            replicates[rule] = np.array([[losses[dd].mean(), np.abs(gaps[dd].sum(0)).sum()/(8*n)]
                                         for dd in draws])
        out["standard_family_weights"] = weighted
        out["intervals"] = {left+"-"+right: np.quantile(replicates[left]-replicates[right],
                            [.025,.975], axis=0).tolist() for left,right in (("D","C"),("E","D"))}
    (HERE / "extra_operator_results.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    for name in [*OPERATORS, "pooled", "standard_family_weights"]:
        row = out[name]
        print(name, [(r, round(v["nll"], 5), round(100*v["ece"], 3)) for r, v in row.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=HERE.parent)
    p.add_argument("--infer", action="store_true")
    args = p.parse_args()
    run(args.project.resolve(), args.infer)

