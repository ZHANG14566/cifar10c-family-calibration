"""Recompute C/D/E and hard predicted-family routing on both checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from review_controls import centered, entropy, loss, minimize, scores

HERE = Path(__file__).resolve().parent
NAMES = ["noise","blur","weather","digital"]
EXTRA = ["speckle_noise","gaussian_blur","spatter","saturate"]


def load_logits(project, name, ops, fit, test):
    pred = project/"results/predictions"
    if name == "resnet20":
        with np.load(HERE/"resnet20_logits.npz") as a:
            assert np.array_equal(fit,a["fit_ids"]) and np.array_equal(test,a["test_ids"])
            assert ops == a["standard"].tolist() and EXTRA == a["extra"].tolist()
            train = [a["fit_"+op] for op in ops]
            standard = [a["test_"+op] for op in ops]
            extra = [a["test_"+op] for op in EXTRA]
            y = a["clean_labels"]
            clean_acc = np.mean(a["clean_logits"].argmax(1)==y)
    else:
        with np.load(pred/"formal_allcorr_logits.npz") as a:
            train = [a[op][[0,2,4]][:,fit].reshape(-1,10) for op in ops]
            y = a["clean_labels"]
            clean_acc = np.mean(a["clean_logits"].argmax(1)==y)
        with np.load(pred/"formal_logits.npz") as a:
            z,op_name,s,ids,labels = [a[k] for k in ("raw","corruptions","sev","image_ids","labels")]
            standard = []
            for op in ops:
                both = []
                for level in (2,4):
                    indexes = np.flatnonzero((op_name==op)&(s==level))
                    pos = indexes[np.argsort(ids[indexes])][np.searchsorted(np.sort(ids[indexes]),test)]
                    assert np.array_equal(ids[pos],test) and np.array_equal(labels[pos],y[test])
                    both.append(z[pos])
                standard.append(np.concatenate(both))
        with np.load(HERE/"extra_operator_logits.npz") as a:
            assert np.array_equal(a["ids"],test) and np.array_equal(a["labels"],y[test])
            extra = [a[op].reshape(-1,10) for op in EXTRA]
    return tuple(centered(np.concatenate(blocks)) for blocks in (train,standard,extra)), y, float(clean_acc)


def features(z):
    # Nine logit gaps relative to the maximum, ordered by rank.
    return np.sort(z,axis=1)[:,:-1]


def evaluate(z, y, fam, n_ids, fits, router):
    beta, fb, cuts, eb = fits
    inferred = router.predict(features(z))
    cm = np.bincount(4*fam+inferred,minlength=16).reshape(4,4)
    routes = dict(C=beta,D=fb[fam],E=eb[np.searchsorted(cuts,entropy(z))],F=fb[inferred])
    outputs, residuals, losses = {}, {}, {}
    n = len(z)
    index = np.tile(np.arange(n_ids), n//n_ids)
    for rule,b in routes.items():
        sc = scores(z*np.broadcast_to(b,(n,))[:,None], y)
        bins = np.digitize(sc["conf"],np.linspace(0,1,16)[1:-1])
        gap = sc["conf"]-sc["hit"]
        per_id = np.bincount(15*index+bins,weights=gap,minlength=15*n_ids).reshape(n_ids,15)
        residuals[rule] = per_id
        losses[rule] = sc["nll"].reshape(-1,n_ids).mean(axis=0)
        outputs[rule] = dict(nll=float(sc["nll"].mean()),ece=float(np.abs(per_id.sum(0)).sum()/n),
                             family_ece=float(np.abs(np.bincount(15*fam+bins,weights=gap)).sum()/n),
                             acc=float(sc["hit"].mean()))
    # Reuse the same evaluation-ID draws for all rules.
    rng = np.random.default_rng(331)
    diffs = {k:[] for k in ("D-C","E-D","F-C","F-D")}
    for _ in range(500):
        draw = rng.integers(n_ids,size=n_ids)
        ece = {k:np.abs(v[draw].sum(0)).sum()/n for k,v in residuals.items()}
        for contrast, rows in diffs.items():
            a,b = contrast.split("-")
            rows.append([(losses[a][draw]-losses[b][draw]).mean(),ece[a]-ece[b]])
    report = dict(scores=outputs, predicted_family_accuracy=float(cm.trace()/n),
                majority_accuracy=float(cm.sum(1).max()/n), confusion_true_by_predicted=cm.tolist(),
                intervals={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in diffs.items()})
    return report, {k:np.asarray(v) for k,v in diffs.items()}


def run(project, name):
    meta = json.loads((project/"results/formal_results.json").read_text())["meta"]
    ops = meta["corruptions"]
    fit,test = [np.load(project/f"splits/{key}_ids.npy") for key in ("fit","eval")]
    assert (len(fit),len(test)) == (1500,8000) and not np.intersect1d(fit,test).size
    (train,standard,extra),labels,clean_acc = load_logits(project,name,ops,fit,test)
    families = [next(i for i,f in enumerate(NAMES) if op in meta["corruptions_by_family"][f]) for op in ops]
    fy = np.tile(labels[fit],45)
    ff = np.repeat(families,3*len(fit))
    def fit_scale(z,y):
        return minimize(lambda b:loss(z,y,b))
    beta = fit_scale(train,fy)
    fb = np.array([fit_scale(train[ff==i],fy[ff==i]) for i in range(4)])
    h = entropy(train)
    cuts = np.quantile(h,[.25,.5,.75])
    hg = np.searchsorted(cuts,h)
    eb = np.array([fit_scale(train[hg==i],fy[hg==i]) for i in range(4)])
    router = make_pipeline(StandardScaler(),LogisticRegression(C=1,solver="lbfgs",max_iter=1000))
    router.fit(features(train),ff)
    scaler, classifier = router.steps[0][1], router.steps[1][1]
    exported = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                    weights=classifier.coef_.tolist(), bias=classifier.intercept_.tolist(),
                    classes=classifier.classes_.tolist())
    probe = features(standard[::53])
    decision = ((probe-exported["mean"])/exported["scale"]) @ np.asarray(exported["weights"]).T
    predicted = np.asarray(exported["classes"])[(decision+exported["bias"]).argmax(axis=1)]
    assert np.array_equal(predicted,router.predict(probe))
    fits = beta,fb,cuts,eb
    result = dict(clean_accuracy=clean_acc,T_C=1/beta,T_D=(1/fb).tolist(),entropy_thresholds=cuts.tolist(),
                  T_E=(1/eb).tolist(),family_order=NAMES,router=exported)
    draws = {}
    for key,z,ff_test in (("standard",standard,families),("extra",extra,range(4))):
        y = np.tile(labels[test],len(ff_test)*2)
        result[key],draws[key] = evaluate(z,y,np.repeat(ff_test,2*len(test)),len(test),fits,router)
    if name=="mobilenetv2":
        prev=json.loads((HERE/"review_controls.json").read_text())
        for route,tag in (("C","global"),("D","family"),("E","entropy")):
            for k in ("nll","ece"):
                assert abs(result["standard"]["scores"][route][k]-prev[tag][k]) < 3e-5
    (HERE/(name+"_routing.json")).write_text(json.dumps(result,indent=2),encoding="utf8")
    for suite in ("standard","extra"):
        print(name,suite,result[suite]["predicted_family_accuracy"],result[suite]["scores"],flush=True)
    return draws


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=HERE.parent)
    p.add_argument("--model",choices=["mobilenetv2","resnet20","both"],default="both")
    a=p.parse_args()
    with threadpool_limits(limits=2):
        draws = {m:run(a.project,m) for m in (["mobilenetv2","resnet20"] if a.model=="both" else [a.model])}
        if a.model=="both":
            interaction = {s:{k:np.quantile(v-draws["mobilenetv2"][s][k],[.025,.975],axis=0).tolist()
                              for k,v in draws["resnet20"][s].items()} for s in ("standard","extra")}
            (HERE/"between_checkpoint_intervals.json").write_text(json.dumps(interaction,indent=2),encoding="utf8")

