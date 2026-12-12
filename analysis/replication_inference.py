"""Generate the ResNet-20 fit/test logits. Use --project and --weights as needed."""
import argparse
import hashlib
from pathlib import Path
import pickle
import json

import numpy as np
import torch

from cifar_resnet_vendor import cifar10_resnet20

HERE = Path(__file__).resolve().parent
EXTRA = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]


def run(project, checkpoint):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8":
        raise ValueError("Checkpoint differs from the verified ResNet-20 release asset")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    model = cifar10_resnet20(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval().to(device=device, memory_format=torch.channels_last)
    meta = json.loads((project/"results/formal_results.json").read_text())["meta"]
    ops = meta["corruptions"]
    fit, test = [np.load(project/f"splits/{key}_ids.npy") for key in ("fit", "eval")]
    assert (len(fit), len(test)) == (1500,8000) and not np.intersect1d(fit,test).size
    data = project/"data/CIFAR-10-C/CIFAR-10-C"
    with (project/"data/cifar-10-batches-py/test_batch").open("rb") as f:
        clean = pickle.load(f, encoding="bytes")
    clean_y = np.asarray(clean[b"labels"])
    assert np.array_equal(np.load(data/"labels.npy"), np.tile(clean_y,5))
    norm = meta["normalization"]
    mean,std = [torch.tensor(norm[k], dtype=torch.float32).view(1,3,1,1) for k in ("mean","std")]

    @torch.inference_mode()
    def predict(images, indices):
        batches = []
        for start in range(0,len(indices),256):
            x = torch.from_numpy(images[indices[start:start+256]]).permute(0,3,1,2).float().div_(255)
            batches.append(model(((x-mean)/std).to(device)).cpu().numpy())
        return np.concatenate(batches)

    clean_images = clean[b"data"].reshape(-1,3,32,32).transpose(0,2,3,1)
    clean_logits = predict(clean_images, np.arange(10000))
    clean_acc = np.mean(clean_logits.argmax(1)==clean_y)
    print("Clean accuracy:",clean_acc,flush=True)
    assert clean_acc > .89
    arrays = dict(clean_labels=clean_y, clean_logits=clean_logits, fit_ids=fit, test_ids=test,
                  weight_sha256=digest, standard=np.array(ops), extra=np.array(EXTRA))
    for operator in ops + EXTRA:
        images = np.load(data/(operator+".npy"),mmap_mode="r")
        assert images.shape == (50000,32,32,3)
        if operator in ops:
            rows = np.concatenate([fit+(s-1)*10000 for s in (1,3,5)])
            arrays["fit_"+operator] = predict(images, rows)
        rows = np.concatenate([test+(s-1)*10000 for s in (2,4)])
        arrays["test_"+operator] = predict(images, rows)
        print("Computed",operator,flush=True)
    np.savez_compressed(HERE/"resnet20_logits.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=HERE.parent)
    p.add_argument("--weights",type=Path,required=True)
    args = p.parse_args()
    run(args.project,args.weights)

