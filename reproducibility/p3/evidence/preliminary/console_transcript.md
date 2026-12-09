```
Commit local : e7ac8da6a9f31c6681904d19a5527dffd6f70a7c
Exécution FP32 et FP16-C...
RUN /content/edgequant_p3_venv/bin/python /content/edgequant-p3-run/measure_energy_precision_p3.py FP32 compress --input_glob /content/edgequant-p3-run/data/kittidet_examples/000001.ply --output_folder /content/edgequant-p3-run/minimal_output/FP32/encoded --posQ 16 --ckpt /content/edgequant-p3-run/model/KITTIDetection/ckpt.pt --channels 32 --kernel_size 3
RUN /content/edgequant_p3_venv/bin/python /content/edgequant-p3-run/measure_energy_precision_p3.py FP32 decompress --input_glob /content/edgequant-p3-run/minimal_output/FP32/encoded/000001.ply.bin --output_folder /content/edgequant-p3-run/minimal_output/FP32/decoded --ckpt /content/edgequant-p3-run/model/KITTIDetection/ckpt.pt --channels 32 --kernel_size 3
RUN /content/edgequant_p3_venv/bin/python /content/edgequant-p3-run/verify_rd_geometry.py /content/edgequant-p3-run/data/kittidet_examples/000001.ply /content/edgequant-p3-run/minimal_output/FP32/decoded/000001.ply.bin.ply 16 False
RUN /content/edgequant_p3_venv/bin/python /content/edgequant-p3-run/measure_energy_precision_p3.py FP16_SELECTIVE_C compress --input_glob /content/edgequant-p3-run/data/kittidet_examples/000001.ply --output_folder /content/edgequant-p3-run/minimal_output/FP16_SELECTIVE_C/encoded --posQ 16 --ckpt /content/edgequant-p3-run/model/KITTIDetection/ckpt.pt --channels 32 --kernel_size 3
RUN /content/edgequant_p3_venv/bin/python /content/edgequant-p3-run/measure_energy_precision_p3.py FP16_SELECTIVE_C decompress --input_glob /content/edgequant-p3-run/minimal_output/FP16_SELECTIVE_C/encoded/000001.ply.bin --output_folder /content/edgequant-p3-run/minimal_output/FP16_SELECTIVE_C/decoded --ckpt /content/edgequant-p3-run/model/KITTIDetection/ckpt.pt --channels 32 --kernel_size 3
RUN /content/edgequant_p3_venv/bin/python /content/edgequant-p3-run/verify_rd_geometry.py /content/edgequant-p3-run/data/kittidet_examples/000001.ply /content/edgequant-p3-run/minimal_output/FP16_SELECTIVE_C/decoded/000001.ply.bin.ply 16 False
PASS: /content/edgequant-p3-run/minimal_output/report.json

{
  "status": "PASS",
  "commit": "e7ac8da6a9f31c6681904d19a5527dffd6f70a7c",
  "gpu_uuid": "GPU-6946356e-5338-43a7-0d60-4487e764e332",
  "power_limit_W": 70.0,
  "posQ": 16,
  "scene": "KITTI 000001",
  "repetitions": 1,
  "p3_sha256": "3a13dda8b83b94629a36b54c5a0f9ae043f8ba538072079123adef2fbf912607",
  "modes": {
    "FP32": {
      "phases": {
        "compress": {
          "samples": 46,
          "warmup_samples": 5,
          "block_duration_s": 10.002242519999982,
          "block_energy_J": 577.77,
          "latency_ms": 208.2025229782452,
          "latency_std_ms": 14.301987131609577,
          "energy_gpu_J": 12.560217391304347,
          "average_power_W": 57.76404629708989,
          "peak_memory_MiB": 234.2294921875,
          "FPS": 4.8030157641484905,
          "block_FPS": 4.5989686720773575,
          "precision": "FP32",
          "operation": "compress",
          "gpu_uuid": "GPU-6946356e-5338-43a7-0d60-4487e764e332",
          "gpu_name": "Tesla T4",
          "temperature_end_C": 53,
          "power_limit_W": 70.0,
          "block_latency_ms": 217.44005478260829,
          "energy_protocol": "P3_CPU_MEMORY_OUTPUT",
          "core_latency_ms": 207.89602384783115,
          "core_latency_std_ms": 14.270558614735064,
          "materialized_latency_ms": 208.2025229782452,
          "materialized_latency_std_ms": 14.301987131609577,
          "output_materialization_ms": 0.3064991304140676,
          "inter_sample_overhead_ms": 9.237531804363073,
          "core_FPS": 4.810096804602415,
          "materialized_FPS": 4.8030157641484905,
          "final_output_bytes": 119368,
          "final_output_ms": 0.2817920003508334,
          "repeated_disk_output": false,
          "output_materialized_on_cpu": true
        },
        "decompress": {
          "samples": 47,
          "warmup_samples": 5,
          "block_duration_s": 10.060388092999801,
          "block_energy_J": 595.714,
          "latency_ms": 209.0804860212921,
          "latency_std_ms": 16.221411276427325,
          "energy_gpu_J": 12.67476595744681,
          "average_power_W": 59.21381903890055,
          "peak_memory_MiB": 206.04248046875,
          "FPS": 4.7828471180144625,
          "block_FPS": 4.67178796339909,
          "precision": "FP32",
          "operation": "decompress",
          "gpu_uuid": "GPU-6946356e-5338-43a7-0d60-4487e764e332",
          "gpu_name": "Tesla T4",
          "temperature_end_C": 58,
          "power_limit_W": 70.0,
          "block_latency_ms": 214.05081048935747,
          "energy_protocol": "P3_CPU_MEMORY_OUTPUT",
          "core_latency_ms": 208.5605271702352,
          "core_latency_std_ms": 16.202688852586686,
          "materialized_latency_ms": 209.0804860212921,
          "materialized_latency_std_ms": 16.221411276427325,
          "output_materialization_ms": 0.5199588510569129,
          "inter_sample_overhead_ms": 4.970324468065371,
          "core_FPS": 4.794771156210979,
          "materialized_FPS": 4.7828471180144625,
          "final_output_bytes": 3151760,
          "final_output_ms": 534.2440489998808,
          "repeated_disk_output": false,
          "output_materialized_on_cpu": true
        }
      },
      "geometry": {
        "original_points": 120268,
        "decoded_points": 118350,
        "expected_voxels": 118350,
        "decoded_voxels": 118350,
        "voxel_identity": true,
        "geometry_sha256": "8e44382dfc9532d02423b523fcaf4e76c36ae6bef934c15f968fa5b32c41a3e4"
      },
      "bitstream_sha256": "917855148d2a0e5e69bca83c0cbb7117bc783eeae037507a6f430873c763cb59",
      "BPP": 7.940133701400206,
      "checks": {
        "bitstream_hash": true,
        "bitstream_size": true,
        "geometry_hash": true,
        "voxel_identity": true,
        "point_counts": true,
        "BPP": true
      },
      "energy_J": 25.234983348751157,
      "core_latency_ms": 416.4565510180663
    },
    "FP16_SELECTIVE_C": {
      "phases": {
        "compress": {
          "samples": 60,
          "warmup_samples": 5,
          "block_duration_s": 10.003963289999774,
          "block_energy_J": 560.187,
          "latency_ms": 156.762632599983,
          "latency_std_ms": 14.227773794530517,
          "energy_gpu_J": 9.336450000000001,
          "average_power_W": 55.99650696039416,
          "peak_memory_MiB": 234.4365234375,
          "FPS": 6.379071232822027,
          "block_FPS": 5.997622968086817,
          "precision": "FP16_SELECTIVE_C",
          "operation": "compress",
          "gpu_uuid": "GPU-6946356e-5338-43a7-0d60-4487e764e332",
          "gpu_name": "Tesla T4",
          "temperature_end_C": 60,
          "power_limit_W": 70.0,
          "block_latency_ms": 166.73272149999625,
          "energy_protocol": "P3_CPU_MEMORY_OUTPUT",
          "core_latency_ms": 156.47241241668627,
          "core_latency_std_ms": 14.199119823750323,
          "materialized_latency_ms": 156.762632599983,
          "materialized_latency_std_ms": 14.227773794530517,
          "output_materialization_ms": 0.29022018329672505,
          "inter_sample_overhead_ms": 9.970088900013252,
          "core_FPS": 6.390902936531703,
          "materialized_FPS": 6.379071232822027,
          "final_output_bytes": 119368,
          "final_output_ms": 0.29351600005611544,
          "repeated_disk_output": false,
          "output_materialized_on_cpu": true
        },
        "decompress": {
          "samples": 60,
          "warmup_samples": 5,
          "block_duration_s": 10.074570942999799,
          "block_energy_J": 544.609,
          "latency_ms": 163.74841668337768,
          "latency_std_ms": 17.83646426950768,
          "energy_gpu_J": 9.076816666666668,
          "average_power_W": 54.057785992207975,
          "peak_memory_MiB": 207.0869140625,
          "FPS": 6.106929277573353,
          "block_FPS": 5.955588614092823,
          "precision": "FP16_SELECTIVE_C",
          "operation": "decompress",
          "gpu_uuid": "GPU-6946356e-5338-43a7-0d60-4487e764e332",
          "gpu_name": "Tesla T4",
          "temperature_end_C": 63,
          "power_limit_W": 70.0,
          "block_latency_ms": 167.90951571666332,
          "energy_protocol": "P3_CPU_MEMORY_OUTPUT",
          "core_latency_ms": 163.234962166689,
          "core_latency_std_ms": 17.825485725860812,
          "materialized_latency_ms": 163.74841668337768,
          "materialized_latency_std_ms": 17.83646426950768,
          "output_materialization_ms": 0.5134545166886824,
          "inter_sample_overhead_ms": 4.1610990332856375,
          "core_FPS": 6.126138584078821,
          "materialized_FPS": 6.106929277573353,
          "final_output_bytes": 3151760,
          "final_output_ms": 540.834292999989,
          "repeated_disk_output": false,
          "output_materialized_on_cpu": true
        }
      },
      "geometry": {
        "original_points": 120268,
        "decoded_points": 118350,
        "expected_voxels": 118350,
        "decoded_voxels": 118350,
        "voxel_identity": true,
        "geometry_sha256": "8e44382dfc9532d02423b523fcaf4e76c36ae6bef934c15f968fa5b32c41a3e4"
      },
      "bitstream_sha256": "0150a39f626966ed4e5c624d59f56f7ad98fbcc904e56a418645f7da1038fff6",
      "BPP": 7.940133701400206,
      "checks": {
        "bitstream_hash": true,
        "bitstream_size": true,
        "geometry_hash": true,
        "voxel_identity": true,
        "point_counts": true,
        "BPP": true
      },
      "energy_J": 18.41326666666667,
      "core_latency_ms": 319.70737458337527
    }
  },
  "paired_savings_percent": {
    "energy_J": 27.032776633165824,
    "core_latency_ms": 23.231517477196306
  }
}

VALIDATION P3 : PASS

```
