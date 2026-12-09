# EdgeQuant-PCC

**Controlled FP32/FP16/INT8 study for learned LiDAR point cloud compression**

Elbouazouli Issam and Khalil Mohamed Sidqi — Master in Data Science and Analytics, Cadi Ayyad University, Marrakech-Safi, Morocco.

EdgeQuant-PCC studies how numerical precision changes the GPU-board energy, latency and compression efficiency of RENO, a learned codec for LiDAR geometry. The project asks under which spatial quantization settings and execution conditions a paired mixed-precision encoder and decoder can reduce energy or latency while preserving reconstruction quality.

[RENO](https://github.com/NJUVISION/RENO) predicts occupancy across a hierarchy of sparse tensors. EdgeQuant-PCC uses the released architecture and pretrained weights, reproduces a native FP32 baseline and evaluates post-training precision changes on the same scenes and spatial grids. Its contributions are the qualification of paired precision modes, separate encoder and decoder measurements, analysis of energy and latency at comparable distortion, layer-level ablation, and a constrained rate–distortion–energy (RDE) decision study. The codec topology is unchanged and no retraining is performed. The original RENO paper describes the codec and its comparisons with other compression methods. The measurements here use FP32 RENO as the reference.

## Main findings

- **FP16-C is the recommended starting point when energy is the priority:** 26.27% mean paired GPU energy saving and 9.24% mean paired core-latency saving, with unchanged reconstructed geometry at fixed `posQ` in the main campaign.
- FP16-G yields similar energy savings, but converts more learned operations and has a smaller mean paired latency gain.
- Lower numerical precision does not guarantee a faster or more energy-efficient codec. At coarse spatial quantization, FP16 can save energy while increasing latency; the tested hybrid INT8 path is less efficient than FP16-C.
- A simple fixed precision mode achieves nearly the same average energy saving as retrospective per-condition selection in the tested sample.

## Experimental design

| Mode | Lower-precision learned operations |
| --- | --- |
| FP32 | Native FP32 reference |
| FP16-A | Prior residual network |
| FP16-B | Target residual network |
| FP16-C | Both residual networks |
| FP16-G | Protected global conversion of learned sparse networks, embeddings and prediction layers |
| INT8-H | Separate feasibility and validation study. FP16-C plus W8A8 computation in four dense prediction layers |

The encoder and decoder use the same mode and checkpoint. The geometry path, probability normalization and integer CDF interface retain their required types and precision. Spatial quantization `posQ` controls the voxel grid. It is distinct from the numerical precision of the learned operations.

The main study uses five KITTI and five Ford scans, `posQ` values of 8, 16, 32, 64, 128, 256 and 512, and five matched repetitions across the five FP32/FP16 modes. The paired rounds yield 1,750 encoder–decoder chains and 3,500 stage blocks. All runs in this campaign use NVIDIA Tesla T4 GPUs (six physical devices in total). Each matched round uses the same GPU and session for all five modes; the scene-by-device assignment is not fully balanced. The qualified stack includes Python 3.10.22, PyTorch 2.2.1+cu118, CUDA Toolkit 11.8, TorchSparse 2.1.0, torchac 0.9.3, Open3D 0.20.0, NumPy 1.26.4 and NVML through nvidia-ml-py 13.615.71.

The P3 measurement protocol uses five warm-up iterations, synchronized core timing, CPU-memory output materialization and separate NVML energy blocks of at least ten seconds for encoding and decoding. Disk writes are excluded from these windows. GPU-board energy is measured from the cumulative NVML counter without subtracting idle energy. Mean chain power is total chain energy divided by the sum of the per-treatment measurement-block durations, not by core latency. Chain energy and core latency are sums of their stage measurements. The records also contain mean board power, peak PyTorch memory allocation and throughput. BPP measures coded bits per original point. D1 and D2 measure point-to-point and point-to-plane geometry PSNR.

FP16 conversion is direct and requires no static calibration data. INT8-H uses symmetric W8A8 quantization in four dense prediction layers, with per-output-channel weight scales, dynamic per-input-row activation scales and INT32 accumulation. Dequantization, scaling and bias application use FP32. The mode is not a full-model INT8 implementation.

### Experimental coverage

| Campaign | Scenes | Spatial settings | Modes | Repetitions | Chains |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main FP32/FP16 campaign | 10 | 7 | 5 | 5 | 1,750 |
| Repeatability (R10) | 1 | 7 | 5 | 10 | 350 |
| INT8 validation | 2 | 3 | 4 | 3 | 72 |
| INT8 pilot | 1 | 2 | 4 | 3 | 24 |
| Direct single-layer ablation | 1 | 1 | 12 | 3 | 36 |

The initial four-scene campaign (700 chains) is included in the main campaign; the six-scene extension contributes 1,050 additional chains. The 1,750 main chains produce 1,400 candidate-to-FP32 paired comparisons and 350 unique quality configurations. R10 and INT8 are separate campaigns, not additional main-campaign repetitions. The reported final scientific audit passed 83 checks; this records the outcome of the project audit, not an independent verification of the current repository checkout.

The ten main scenes are KITTI `000001`, `000002`, `001000`, `004000`, `006000` and Ford `Ford_02_vox1mm-0100`, `Ford_02_vox1mm-0150`, `Ford_03_vox1mm-0200`, `Ford_03_vox1mm-0900`, `Ford_03_vox1mm-1650`. R10 uses KITTI `000001`; INT8 validation uses KITTI `001000` and `006000`.

## Verified results

At each of the 70 scene–`posQ` operating points, all five FP32/FP16 modes have identical canonical geometry hashes and identical reported D1/D2 PSNR. The maximum absolute relative BPP change across modes is 0.08157%. Bitstream identity checks compare a repeated run with its **same-mode** reference. Cross-mode geometry identity does not imply bitstream identity: the 280 FP16 configuration bitstreams differ in hash from FP32, so each stream is evaluated with the matching decoder.

| Mode | Chain energy (J) | Core latency (ms) | Mean board power (W) | Paired energy saving | Paired core-latency saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 13.78 ± 10.24 | 221.70 ± 150.61 | 53.73 | Reference | Reference |
| FP16-A | 12.32 ± 9.06 | 207.13 ± 129.19 | 50.08 | 9.94% | 2.11% |
| FP16-B | 11.43 ± 8.56 | 196.03 ± 120.52 | 48.66 | 16.27% | 6.22% |
| FP16-C | 9.75 ± 7.19 | 182.94 ± 101.53 | 44.21 | 26.27% | 9.24% |
| FP16-G | 9.74 ± 7.16 | 184.57 ± 101.13 | 43.83 | 25.89% | 7.78% |

Absolute energy and latency show mean ± sample standard deviation over the 70 configuration means. Savings average matched candidate-to-FP32 reductions. FP16-C saves about 24.6% in the encoder and 28.1% in the decoder under this estimator. See the [stage and chain measurements](results/energy/) and the [IEEE summary table](paper/tables/Table04_Absolute_Performance.csv).

| Mode | D1 BD-Rate | D1 BD-Energy | D1 BD-Latency |
| --- | ---: | ---: | ---: |
| FP16-A | +0.00048% | −10.31% | −2.27% |
| FP16-B | −0.00100% | −17.31% | −6.88% |
| FP16-C | −0.00140% | −27.72% | −9.69% |
| FP16-G | −0.00089% | −27.52% | −8.43% |

Bjøntegaard-type differences use each scene's common D1 quality interval and equal scene weights. Negative values indicate lower cost. See the [D1 and D2 table](paper/tables/Table05_BD_Global.csv). FP16-C's mean core-latency gain turns negative at coarser spatial quantization in this campaign.

![Rate–distortion curves on KITTI and Ford](paper/figures/Fig02_Rate_Distortion.png)

![Energy–distortion curves under the P3 protocol](paper/figures/Fig04_Energy_Distortion_V3.png)

![Energy and latency savings by spatial quantization setting](paper/figures/Fig07_PosQ_Sensitivity.png)

### Repeatability, ablation and sensitivity

| Quantity | Observed result |
| --- | --- |
| R10, FP16-C mean within-configuration energy CV | 2.40% |
| R10, FP16-C mean within-configuration core-latency CV | 2.94% |
| R10, FP16-C energy savings in matched rounds | 70/70 rounds |
| Single-layer `target_resnet.2.conv1` energy saving | 46.98% in isolated replay; 2.67% on the full chain |
| FP16-C mean paired energy saving by phase | 24.61% encoder; 28.09% decoder |
| FP16-C energy-saving decomposition | 17.83 percentage points from power; 8.45 from measurement-block duration (rounded) |
| FP16-C energy saving despite core slowdown | 108/350 main matched rounds |

The energy decomposition follows the identity `gE = p + t - p*t`, where `p` and `t` are fractional reductions in average power and measurement-block duration. The interaction term is shared symmetrically. This is an accounting decomposition, not a causal attribution to individual GPU kernels.

The largest average power savings for FP16-C and FP16-G occur near `posQ` 64–128; the single-GPU R10 campaign peaks at `posQ=128`. The workload analysis reconstructs occupancy hierarchies and geometric neighbor counts, which are structural proxies rather than measured GPU FLOPs. The data-variability analysis evaluates 15 descriptors within 14 dataset–`posQ` strata of five scenes each, followed by hardware/session-matched comparisons. These associations are exploratory and do not establish prediction or causality.

### Hybrid INT8: a negative result

The [two-scene INT8-H validation](results/int8_hybrid/F1_INT8_OVERHEAD_VS_C.csv) covers `posQ` 8, 32 and 512. The measured hybrid path increases energy and latency relative to FP16-C at all three observed operating points. This result applies to the four dense W8A8 layers in the tested implementation. Sparse INT8 convolution was not supported by the qualified software path; no full-model INT8 result is claimed.

| `posQ` | FP16-C energy saving vs FP32 | INT8-H energy saving vs FP32 | INT8-H core-latency saving vs FP32 |
| ---: | ---: | ---: | ---: |
| 8 | 29.05% | 20.57% | 19.41% |
| 32 | 33.03% | 19.25% | 7.38% |
| 512 | 7.47% | -5.87% | -25.61% |

Negative savings denote a cost increase. These values describe the two-scene validation only.

### RDE optimization and deployment recommendation

The decision study minimizes GPU energy subject to a relative bitrate-increase budget and a reconstruction-quality constraint, optionally requiring no increase in mean core latency. At fixed spatial quantization, all tested FP32/FP16 modes preserve the same geometry. The absolute bitrate variation reported above is distinct from the one-sided bitrate-increase constraint.

At a 0.05% bitrate-increase budget and zero reported D1/D2 loss, the manuscript reports the following energy-priority comparison:

| Policy | Energy saving | Core-latency saving |
| --- | ---: | ---: |
| Fixed FP16-C | 26.30% | 9.30% |
| `posQ` rule (leave-one-scene-out) | 26.48% | 8.92% |
| Retrospective energy oracle | 26.76% | 9.50% |

These values average ratios of configuration means, rather than the paired-run ratios used in the main results table. The oracle uses observed outcomes and is not an implementable predictor. The LOSO rule is evaluated on held-out scenes within the ten-scene sample, not independent sequences.

FP16-C is a practical energy-first default in the tested setting. If mean latency must not increase, a conservative descriptive rule retains FP32 from `posQ=64` onward; the intended operating condition should be measured before deployment. Neither this rule nor the energy-first default guarantees performance on unseen hardware or data.

## Repository guide

| Path | Contents |
| --- | --- |
| [configs/](configs/) | Scene inventory and experiment grid |
| [data/](data/) | Dataset and checkpoint acquisition |
| [docs/](docs/) | Methodology, environment, available reproduction steps and limitations |
| [figures/](figures/) | Derived per-scene, power, profiling and hybrid INT8 figures |
| [notebooks/](notebooks/) | Reserved location for cleaned notebooks; notebooks are not assumed to be included |
| [paper/](paper/) | IEEE LaTeX manuscript, figures and table sources (check revision against the final PDF) |
| [results/](results/) | FP32 reproduction, FP16 quality and performance, stage-level profiling and scoped INT8-H pilot datasets |
| [scripts/](scripts/) | CPU-only integrity checks for the published result tables |
| [src/](src/) | Recovered experimental scripts and descriptions of their runtime dependencies |

## Guide to the experimental CSV files

For review of the numerical results, start with the main chain measurements, stage blocks, geometry/quality records and matched comparisons, then consult the analysis tables. The following filenames are known outputs from the project workspace. They may be organized differently in the GitHub repository or in the separate CSV export; locate them by name using the export index rather than assuming a repository-relative path.

| Result | CSV filename or group |
| --- | --- |
| Main energy and core latency, all 1,750 chains | `ALL_1750_ENERGY_CHAINS.csv` |
| Main encoder/decoder energy blocks and paired comparisons | 3,500 stage blocks and 1,400 matched chain comparisons; consult the export index for filenames |
| Geometry and compression quality, 350 configurations | `ALL_350_QUALITY_RESULTS.csv` |
| Repeatability | R10 raw chain records; `R10_POWER_BOOTSTRAP.csv` |
| FP32 module profiling and direct layer ablation | Profiling records and `final_layer_ranking.csv` |
| INT8 validation | `F1_PAIRED_RESULTS.csv`, `F1_GAINS_BY_POSQ.csv`, `F1_INT8_OVERHEAD_VS_C.csv` |
| Statistical comparison of C and G | `C_VS_G_STATISTICS.csv`, `CONTROLLED_PEAK_STATISTICS.csv` |
| Geometry and workload | `SCENE_DESCRIPTORS_10.csv`, `CONFIGURATION_DESCRIPTORS_70.csv`, `PAIRED_GAINS_WITH_DESCRIPTORS_1400.csv` |
| Data variability | `CORRELATION_SUMMARY.csv`, `HARDWARE_MATCHED_CONCORDANCE.csv` |
| BD metrics | `RDE1_BD_BY_SCENE.csv`, `RDE1_BD_SUMMARY.csv`, `RDE1_MATCHED_POSQ.csv`, `RDE1_CONFIGURATIONS_350.csv` |
| Pareto and rate constraints | `RDE2_PARETO_CONFIGURATIONS_350.csv`, `RDE2_PARETO_COUNTS.csv`, `RDE2_RATE_BUDGET_SUMMARY.csv` |
| Final selection rules | `RDE4_POLICY_BY_POSQ.csv`, `RDE4_LOSO_RULES.csv`, `RDE4_FINAL_RULE.csv` |

If the separate `EdgeQuant_PCC_All_CSV.zip` export has been generated, use `INDEX_PRIORITY_RESULTS.csv` as the entry point and `INDEX_ALL_CSV.csv` for the full path, byte size and SHA-256 manifest. The export is separate from the repository and its completeness must be checked before distribution. Initial, pilot, repeated and derived results must not be pooled as independent observations. Preserve scene identifiers as strings (including leading zeros), and retain the original units and mode labels when loading CSV files.

## Reproduction and scope

From the repository root, run:

```bash
python scripts/verify_results.py
```

This command is intended to check the released tables against one another. This rechecks recorded evidence using the Python standard library. The [reproducibility guide](docs/reproducibility.md) describes the dependencies and entry points for the experimental scripts. Full campaign execution remains dependent on the cleaned notebooks and runtime staging files.

GPU-board energy excludes CPU, host memory, storage and network energy. Measurements on Tesla T4s establish behavior on the tested stack, and transfer to embedded hardware remains open. D2 depends on the available or estimated normals. The scene sample, checkout provenance and mixed-precision kernel evidence are discussed in [limitations](docs/limitations.md).

### Limitations and reproducibility status

- Only one GPU architecture (Tesla T4) is evaluated. The six physical cards are not fully crossed with scenes and sessions; matched rounds reduce but do not eliminate hardware/content confounding.
- The provenance of the pretrained checkpoints' training/test splits has not been fully established. The ten scenes do not constitute a confirmed independent sequence-level test set.
- Bootstrap intervals (10,000 scene-level resamples, stratified by dataset) and data-variability associations are exploratory; no multiple-comparison correction or independent predictive validation is claimed.
- Layer ablation and INT8 validation use limited scene and spatial-setting coverage. Tensor dtypes do not establish the arithmetic precision of every internal kernel or accumulator.
- No embedded-device or cross-platform bitstream interoperability validation has been performed. Peak PyTorch allocated memory is not total device memory.
- Full reproduction requires the original RENO checkpoints, source datasets, runtime staging and the experiment notebooks. Integrity checks on recorded tables are not a substitute for rerunning the experiments.

## Manuscript and authors

*EdgeQuant-PCC : étude contrôlée FP32/FP16/INT8 pour la compression neuronale de nuages de points LiDAR* (French research manuscript, December 2026).

**Elbouazouli Issam** — [elbouazouliissam1@gmail.com](mailto:elbouazouliissam1@gmail.com)  
**Khalil Mohamed Sidqi** — [Khalilsidqi15@gmail.com](mailto:Khalilsidqi15@gmail.com)

Master in Data Science and Analytics, Cadi Ayyad University, Marrakech-Safi, Morocco.

The final manuscript should be distributed with the reviewed CSV export. No publication venue, DOI, software license or public release is asserted here.

## References

- Kang You, Tong Chen, Dandan Ding, M. Salman Asif and Zhan Ma. “RENO: Real-Time Neural Compression for 3D LiDAR Point Clouds.” CVPR 2025, pp. 22172–22181. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/You_RENO_Real-Time_Neural_Compression_for_3D_LiDAR_Point_Clouds_CVPR_2025_paper.html)
- Andreas Geiger, Philip Lenz and Raquel Urtasun. “Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite.” CVPR 2012. [KITTI benchmark](https://www.cvlibs.net/datasets/kitti/)
- Gaurav Pandey, James R. McBride and Ryan M. Eustice. “Ford Campus Vision and Lidar Data Set.” *International Journal of Robotics Research*, 2011. [Dataset description](https://robots.engin.umich.edu/SoftwareData/Ford)
