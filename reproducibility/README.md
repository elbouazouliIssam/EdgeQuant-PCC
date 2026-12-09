
# EdgeQuant-PCC — Minimal P3 execution reproducibility

**Status (2026-12-09):** the minimal GPU execution passed on a newly provisioned Colab Tesla T4 without Google Drive. The preliminary local commit was `e7ac8da6a9f31c6681904d19a5527dffd6f70a7c`. The final remote EdgeQuant-PCC commit must still be published and checked from a clean checkout. See `evidence/preliminary/` for the submitted console transcript and report extracted from it.

## 1. Scope and provenance

One KITTI example (`000001.ply`, provided in the upstream RENO repository), `posQ=16`, native FP32 and FP16-C (`FP16_SELECTIVE_C`), one matched round, four measured phase blocks. Each phase has five warm-up iterations and a measured window of at least 10 seconds, as implemented in the historical script. The final bitstream and PLY are written after the measurement window. No Drive mount, cached result tables or notebook state are needed. The minimal round checks feasibility, not the campaign-wide mean or uncertainty.

`measure_energy_precision_p3.py` is copied without modification from `MP_SOURCE_AUDIT_20261202_195158_473853.zip`. Its historical SHA-256 is `3a13dda8b83b94629a36b54c5a0f9ae043f8ba538072079123adef2fbf912607`, also recorded in `historical_stage1_config.json`. The RENO sources are identical to the archived original RENO implementation. `verify_rd_geometry.py` is the historical geometry verifier. `prepare.py` and `run_minimal.py` are new staging/orchestration utilities, not historical measurement code. `reference.json` is extracted from the historical functional-reference table. The scene hash is from the original RENO archive, and the checkpoint hash agrees with the recorded campaign metadata. These hashes do not constitute a new GPU run.

The two assets are intentionally not redistributed here: acquire the official RENO example and checkpoint subject to the dataset and model access terms. RENO code: https://github.com/NJUVISION/RENO (MIT license included).

## 2. Commit and clean checkout

The maintainer must add this entire directory to EdgeQuant-PCC as `reproducibility/p3/` and commit it. The following commands are for the reviewer, using the full SHA of that **new** commit supplied by the maintainer, not the earlier CSV-only submission.

```bash
git clone <AUTHORIZED_EDGEQUANT_REPOSITORY_URL> EdgeQuant-PCC
cd EdgeQuant-PCC
git checkout --detach <FULL_COMMIT_SHA_SUPPLIED_BY_AUTHORS>
git rev-parse HEAD
git status --short
```

Keep this checkout clean. Use an external working directory for assets and outputs. Replace the angle-bracket placeholders with actual values; the commit ID cannot be known before the files are committed. The runner checks that its own source files are tracked and that HEAD matches the supplied commit.

## 3. Environment

Use Linux, one physical NVIDIA Tesla T4 (70 W power limit, NVML total-energy counter accessible), no other GPU workload, Python 3.10.22, PyTorch 2.2.1+cu118, CUDA toolkit 11.8, TorchSparse 2.1.0, TorchAC 0.9.3, Open3D 0.20.0, NumPy 1.26.4, nvidia-ml-py 13.615.71. The historical build used Ubuntu 24.04.4 and GCC/G++ 11.5.0. A compatible CUDA driver, C++ compiler and build tools are required. Use an already provisioned CUDA 11.8 toolkit; a CUDA version shown in `nvidia-smi` is not the installed toolkit version.

### Rebuild on a fresh Colab T4 (Ubuntu / root shell)

The following shell sequence documents the commands successfully executed in separate Python subprocess cells on 2026-12-09, reorganized for a Linux shell. It is not a separately tested one-shot installer. Use a single GPU, no Drive mount, and an authenticated clean checkout. Run from the repository root. Preserve the original driver; do not install a CUDA driver. On a non-root Linux host, use `sudo` for system package/toolkit installation and adjust `/content` paths.

```bash
set -e
P3="$PWD/reproducibility/p3"
TS=/content/torchsparse_historical
VENV=/content/edgequant_p3_venv
CUDA_HOME=/content/cuda-11.8

# Historical TorchSparse source, recovered from a SHA-256-verified archive.
git clone https://github.com/mit-han-lab/torchsparse.git "$TS"
git -C "$TS" checkout --detach 385f5ce8718fcae93540511b7f5832f4e71fd835
git -C "$TS" submodule update --init --recursive
test "$(git -C "$TS" rev-parse HEAD)" = 385f5ce8718fcae93540511b7f5832f4e71fd835
git -C "$TS" status --short

# Isolated Python (does not replace Colab's Python).
python3 -m pip install uv
uv python install 3.10.22
uv venv --python 3.10.22 --seed "$VENV"
PY="$VENV/bin/python"
"$PY" --version

apt-get update -qq
apt-get install -y gcc-11 g++-11 libsparsehash-dev build-essential ninja-build libgl1 libglib2.0-0
wget -c https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run -O /content/cuda_11.8.0_520.61.05_linux.run
sh /content/cuda_11.8.0_520.61.05_linux.run --silent --toolkit --override --toolkitpath="$CUDA_HOME"

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 CUDAHOSTCXX=/usr/bin/g++-11
export TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=2
nvcc --version
gcc-11 --version
g++-11 --version
nvidia-smi

"$PY" -m pip install setuptools wheel ninja
"$PY" -m pip install torch==2.2.1+cu118 --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install -r "$P3/requirements.txt"

export FORCE_CUDA=1
cat > /content/p3_constraints.txt <<'EOF'
torch==2.2.1+cu118
numpy==1.26.4
open3d==0.20.0
torchac==0.9.3
nvidia-ml-py==13.615.71
EOF
if [ -f "$TS/requirements.txt" ]; then
  "$PY" -m pip install -c /content/p3_constraints.txt -r "$TS/requirements.txt"
fi
(cd "$TS" && "$PY" -m pip install --no-build-isolation --no-deps -v .) > /content/torchsparse_build.log 2>&1
"$PY" -m pip freeze
"$PY" -c 'import torch, torchsparse; assert torch.__version__=="2.2.1+cu118" and torch.cuda.is_available() and torchsparse.__version__=="2.1.0"; print(torch.cuda.get_device_name(0))'
```

The historical TorchSparse checkout was recovered at commit `385f5ce8718fcae93540511b7f5832f4e71fd835`; `git status --short` reported only untracked `torchsparse.egg-info/`. The same upstream commit was independently cloned and compiled successfully. The new wheel had SHA-256 `18005809ba2a6d5c7a4623223ab06d7419e3013f22c5d192e2fdeafa6c9abd64` (recorded build output, not an assertion of binary identity with the historical wheel). The recovered environment archive SHA-256 was `aa54fffbd0f3bb7336b9fe9eed5b3e19cc0cac3d024c715cc40d510969424ef0`. A full historical transitive dependency lock is not available. The actual new run's `environment.txt` should accompany its logs. The exact versions of unpinned build utilities may differ. Successful GPU and arithmetic-coding smoke tests were reported before the minimal run.

Keep the exported environment in the same shell for the next commands; use `"$PY"` instead of the system `python` (or activate the venv with `source "$VENV/bin/activate"`).

## 4. Acquire and prepare the input

From the EdgeQuant-PCC checkout, obtain the official RENO repository separately:

```bash
git clone https://github.com/NJUVISION/RENO.git /tmp/reno-upstream
python reproducibility/p3/prepare.py --reno /tmp/reno-upstream --work /tmp/edgequant-p3-run
```

Alternatively use `--reno /path/to/RENO-main.zip` with an independently obtained original RENO archive. The script verifies every staged source and both assets against `manifest.json` before creating the runtime directory. It copies only the required files; any hash discrepancy stops preparation. An upstream revision is not asserted to be identical merely because it is named `main`. If the current upstream assets fail the checks, obtain the historical asset revision from the authors or upstream history; do not bypass the checks. The input must be authorized for the reviewer. No raw data or weights are included in this supplement.

## 5. Run the matched minimal experiment

```bash
python reproducibility/p3/run_minimal.py \
  --work /tmp/edgequant-p3-run \
  --commit "$(git rev-parse HEAD)"
```

This new runner verifies the checkout, staged files, software versions and GPU, and then calls the unchanged P3 measurement script for encoding and decoding, in each of the two modes. For clarity, the equivalent four underlying measurement commands are shown below (run from the prepared runtime directory with a clean output directory; use the runner for the automated checks):

```bash
cd /tmp/edgequant-p3-run
for mode in FP32 FP16_SELECTIVE_C; do
  mkdir -p "manual/$mode/encoded" "manual/$mode/decoded"
  python measure_energy_precision_p3.py "$mode" compress \
    --input_glob data/kittidet_examples/000001.ply \
    --output_folder "manual/$mode/encoded" --posQ 16 \
    --ckpt model/KITTIDetection/ckpt.pt --channels 32 --kernel_size 3
  python measure_energy_precision_p3.py "$mode" decompress \
    --input_glob "manual/$mode/encoded/000001.ply.bin" \
    --output_folder "manual/$mode/decoded" \
    --ckpt model/KITTIDetection/ckpt.pt --channels 32 --kernel_size 3
  python verify_rd_geometry.py data/kittidet_examples/000001.ply \
    "manual/$mode/decoded/000001.ply.bin.ply" 16 False
done
```

Do not use `--is_data_pre_quantized=False`: the historical CLI uses `type=bool`, and a nonempty string would be evaluated as true. Omit the option for KITTI. Each mode must decode its own bitstream.

## 6. Verification and outputs

The historical references are 120,268 original points, 118,350 expected/decoded voxels, 119,368 bytes per bitstream and 7.940133701400206 BPP for both modes. Both geometry hashes must equal the reference in `reference.json`; the two bitstream hashes are different and must match their own respective historical reference. Each P3 block must have positive energy, five warm-ups, at least ten measured seconds, CPU-memory output and the same physical GPU. The runner checks energy/power identities and sums phase energy and core latency. It does not require exact reproduction of the historical energy or latency numerical values; those depend on GPU/session conditions. It does not rerun D1/D2 evaluation, nor the 1,750-chain campaign, nor claim statistical replication with one round.

Outputs in `/tmp/edgequant-p3-run/minimal_output/`: per-phase logs with `ENERGY_JSON`, bitstreams, reconstructed PLYs, geometry logs, `report.json` with commit and functional checks, `summary.csv` on PASS, pip freeze and GPU information. On failure, retain logs and diagnose; do not report success. The preliminary run passed with 27.0328% paired energy saving and 23.2315% core-latency saving; this is one round, not an estimate of campaign-wide performance. Send the final remote commit SHA and actual report/logs after testing that checkout. Do not relabel the preliminary report as a remote-commit run. Do not send generated point clouds publicly without authorization.
