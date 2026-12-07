# Data and checkpoints

Obtain the KITTI object benchmark and Ford scans from their official providers. The format of the Ford scenes used here is the voxelized geometry variant identified in the scene manifest. Use the precise matching scan and check its hash when an evaluation table provides one.

- KITTI object benchmark LiDAR data and terms. [Official benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)
- Ford dataset documentation. The [RENO upstream instructions](https://github.com/NJUVISION/RENO#readme) describe the Ford evaluation samples and checkpoints. [Ford Campus dataset](https://robots.engin.umich.edu/SoftwareData/Ford)
- Obtain the KITTI Detection and Ford checkpoints, codec, and licensed dependencies from the upstream providers. [RENO code and retrieval instructions](https://github.com/NJUVISION/RENO)

See [the scene inventory](../configs/FINAL_10_SCENES.csv) for the identifiers used in the main campaign. Raw scans, reconstructions, bitstreams and checkpoint binaries are acquired separately under their source terms.
