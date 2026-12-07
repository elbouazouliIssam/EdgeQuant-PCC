# Methodology

The spatial quantization parameter `posQ` controls voxel spacing. For each scene and `posQ`, the native FP32 encode/decode pair establishes the reference. Each candidate uses its own paired encoder and decoder and is checked against the reference voxel geometry. Same-mode bitstream hashes check repeat integrity. Cross-mode decoding requires separate testing.

The rate is coded bits per input point. D1 PSNR uses geometric point-to-point error. D2 PSNR uses a point-to-plane distance and requires normals. The study uses the MPEG `pc_error_d` estimator with dataset-specific scaling. Compare modes using the same scene, reference and `posQ`.

Under P3, the encoder and decoder are measured in separate blocks with warm-ups and synchronized timings. Per-operation GPU-board energy is the energy-counter delta divided by the iteration count. Core latency is tracked independently of the amortized block time. Chain energy and core latency are the sums of the corresponding stage measurements. Chain mean power uses summed amortized block time as its denominator. Peak memory tracks PyTorch allocation. Modular replay has different measurement boundaries and its costs cannot be added to infer chain energy.

Matched gains average reductions relative to the FP32 run within each round. Bjøntegaard-type differences use interpolation of log-cost versus quality over overlapping intervals, calculated per scene before aggregation. The [manuscript](../paper/) describes statistical, Pareto and quality-budget analyses.
