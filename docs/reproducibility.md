# Reproducibility

## Check the published records

From the repository root, run `python scripts/verify_results.py` with Python 3.10 or later. It checks the experimental grid, recorded geometry identity, stage-to-chain totals, matched savings and agreement with aggregate manuscript tables. No GPU or dataset download is required for these checks.

## Prepare the codec environment

1. Obtain the original RENO implementation and dataset-specific weights from [upstream](https://github.com/NJUVISION/RENO), and the scans listed in [the scene inventory](../configs/FINAL_10_SCENES.csv).
2. Rebuild the CUDA 11.8, PyTorch, TorchSparse and torchac stack described in [experimental setup](experimental_setup.md). Build compatible extensions from their verified sources. A package list alone cannot reconstruct the compiled CUDA environment.
3. Read [the script inventory](../src/README.md) before invoking runtime entry points. The historical campaign drivers expect companion scripts, a staged RENO tree and existing reference artifacts. The cleaned notebooks will supply the remaining orchestration.
4. The source artifact hashes in historical reports refer to the original copies. Some published tables have normalized path strings and GPU labels. They retain numerical fields and scientific checksums, while the files themselves have new byte hashes.

The original experiments were preserved as recorded. This release validation did not rerun the GPU experiments.
