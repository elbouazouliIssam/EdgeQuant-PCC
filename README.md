# EdgeQuant-PCC

EdgeQuant-PCC studies how numerical precision changes the GPU-board energy, latency and compression efficiency of RENO, a learned codec for LiDAR geometry. The project asks under which spatial quantization settings and execution conditions a paired mixed-precision encoder and decoder can reduce energy or latency while preserving reconstruction quality.

[RENO](https://github.com/NJUVISION/RENO) predicts occupancy across a hierarchy of sparse tensors. EdgeQuant-PCC uses the released architecture and pretrained weights, reproduces a native FP32 baseline and evaluates post-training precision changes on the same scenes and spatial grids. Its contributions are the qualification of paired precision modes, separate encoder and decoder measurements, and an analysis of energy and latency at comparable distortion. The original RENO paper describes the codec and its comparisons with other compression methods. The measurements here use FP32 RENO as the reference.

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

The main study uses five KITTI and five Ford scans, `posQ` values of 8, 16, 32, 64, 128, 256 and 512, and five matched repetitions across the five FP32/FP16 modes. The paired rounds yield 1,750 encoder–decoder chains and 3,500 stage blocks. All runs in this campaign use NVIDIA Tesla T4 GPUs. The qualified stack includes Python 3.10.22, PyTorch 2.2.1+cu118, CUDA Toolkit 11.8, TorchSparse 2.1.0, torchac 0.9.3, Open3D 0.20.0, NumPy 1.26.4 and NVML through nvidia-ml-py 13.615.71.

The P3 measurement protocol uses warm-up iterations, synchronized core timing, CPU-memory output materialization and separate NVML energy blocks for encoding and decoding. Chain energy and core latency are sums of their stage measurements. The records also contain mean board power, peak PyTorch memory allocation and throughput. BPP measures coded bits per original point. D1 and D2 measure point-to-point and point-to-plane geometry PSNR.

## Verified results

At each of the 70 scene–`posQ` operating points, all five FP32/FP16 modes have identical canonical geometry hashes and identical reported D1/D2 PSNR. The maximum absolute relative BPP change across modes is 0.08157%. Bitstream identity checks compare a repeated run with its **same-mode** reference.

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

The [two-scene INT8-H validation](results/int8_hybrid/F1_INT8_OVERHEAD_VS_C.csv) covers `posQ` 8, 32 and 512. The measured hybrid path increases energy and latency relative to FP16-C at all three observed operating points. This result applies to the four dense W8A8 layers in the pilot implementation.

## Repository guide

| Path | Contents |
| --- | --- |
| [configs/](configs/) | Scene inventory and experiment grid |
| [data/](data/) | Dataset and checkpoint acquisition |
| [docs/](docs/) | Methodology, environment, available reproduction steps and limitations |
| [figures/](figures/) | Derived per-scene, power, profiling and hybrid INT8 figures |
| [notebooks/](notebooks/) | Location for the cleaned notebooks |
| [paper/](paper/) | IEEE LaTeX draft, manuscript figures and table sources |
| [results/](results/) | FP32 reproduction, FP16 quality and performance, stage-level profiling and scoped INT8-H pilot datasets |
| [scripts/](scripts/) | CPU-only integrity checks for the published result tables |
| [src/](src/) | Recovered experimental scripts and descriptions of their runtime dependencies |

## Reproduction and scope

Run `python scripts/verify_results.py` from the repository root to check the released tables against one another. This rechecks recorded evidence using the Python standard library. The [reproducibility guide](docs/reproducibility.md) describes the dependencies and entry points for the experimental scripts. Full campaign execution remains dependent on the cleaned notebooks and runtime staging files.

GPU-board energy excludes CPU, host memory, storage and network energy. Measurements on Tesla T4s establish behavior on the tested stack, and transfer to embedded hardware remains open. D2 depends on the available or estimated normals. The scene sample, checkout provenance and mixed-precision kernel evidence are discussed in [limitations](docs/limitations.md).

## References

- Kang You, Tong Chen, Dandan Ding, M. Salman Asif and Zhan Ma. “RENO: Real-Time Neural Compression for 3D LiDAR Point Clouds.” CVPR 2025, pp. 22172–22181. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/You_RENO_Real-Time_Neural_Compression_for_3D_LiDAR_Point_Clouds_CVPR_2025_paper.html)
- Andreas Geiger, Philip Lenz and Raquel Urtasun. “Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite.” CVPR 2012. [KITTI benchmark](https://www.cvlibs.net/datasets/kitti/)
- Gaurav Pandey, James R. McBride and Ryan M. Eustice. “Ford Campus Vision and Lidar Data Set.” *International Journal of Robotics Research*, 2011. [Dataset description](https://robots.engin.umich.edu/SoftwareData/Ford)
