CIFAR-10-C temperature scaling experiments
==========================================

Extract the entire archive and run all commands from the directory containing
this README. Keep the weights/ directory alongside src/, scripts/ and analysis/.
Both pretrained CIFAR-10 checkpoints are included. The first run needs internet
access for CIFAR-10-C and clean CIFAR-10. The scripts create the data splits,
prediction caches and result files locally.

1. Set up the environment
-------------------------
Use Python 3.11 in a virtual environment. Install the dependencies with

    python -m pip install -r requirements.txt

For a CPU run, set USE_CUDA before running the MobileNetV2 experiments.
In Windows PowerShell, run

    $env:USE_CUDA = "0"

On Linux or macOS, run

    export USE_CUDA=0

For GPU runs, use a compatible CUDA build of PyTorch and torchvision.
The additional-operator and ResNet-20 inference scripts select CUDA automatically
when available and use the CPU otherwise.

2. Prepare the data and run MobileNetV2
---------------------------------------
Run these commands in order.

    python scripts/00_download_data.py
    python scripts/01_pilot.py
    python scripts/03_formal.py

The first command verifies the included MobileNetV2 weights and downloads
and extracts the CIFAR-10-C archive (about 2.92 GB). Allow disk space for both
the archive and its extracted files. The pilot obtains clean CIFAR-10 through
torchvision and saves the fixed image-ID splits under splits/. The formal run
reads those splits and writes results/formal_results.json and the prediction
archives under results/predictions/.

To recompute the main table and paired confidence intervals, run

    python scripts/04_formal_recompute.py

Optional checks for pilot scores, clean accuracy and severity indexing

    python scripts/02_result_table.py --recompute
    python scripts/verify_clean_acc.py
    python scripts/verify_severity_index.py

3. Run the supplementary analyses
----------------------------------
After the formal run, execute these commands in order.

    python analysis/extended_analysis.py
    python analysis/family_ece_statistics.py
    python analysis/review_controls.py
    python analysis/extra_operators.py --infer
    python analysis/mixture_sensitivity.py
    python analysis/refit_uncertainty.py

The family-level ECE table is saved to results/family_ece_delta.csv.
The control analysis fits the global, family and entropy rules and writes
analysis/review_controls.json. Use --infer on the first extra-operator run
to generate analysis/extra_operator_logits.npz. To rescore this cache later,
run python analysis/extra_operators.py without the flag.

4. Run ResNet-20 and compare both checkpoints
---------------------------------------------
Complete the formal run, review_controls.py and extra_operators.py --infer
first. Use the ResNet-20 checkpoint included in weights/.

    python analysis/replication_inference.py --weights weights/cifar10_resnet20-4118986f.pt
    python analysis/architecture_check.py

The first command verifies the ResNet-20 checkpoint and generates the fit and
evaluation logits. The second evaluates the routing rules for both models.
Read the results in analysis/mobilenetv2_routing.json,
analysis/resnet20_routing.json and analysis/between_checkpoint_intervals.json.
ECE values in the JSON files are fractions. Multiply differences by 100 to
express them in percentage points.

5. Checkpoint provenance and integrity
--------------------------------------
Source: https://github.com/chenyaofo/pytorch-cifar-models
SHA-256 checksums for the bundled files

    weights/cifar10_mobilenetv2_x1_0-fe6a5b48.pt
    fe6a5b4808c9b1b7a440c02fa19a10dc3d8ea5c63e38381b2f60b1937958735e

    weights/cifar10_resnet20-4118986f.pt
    4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8
