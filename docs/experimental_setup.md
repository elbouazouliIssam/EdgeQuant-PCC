# Experimental setup

The main campaign includes 10 KITTI/Ford scenes, 7 spatial quantization settings and 5 main precision modes. There are 5 matched repetitions for every combination. See the [scene manifest](../configs/FINAL_10_SCENES.csv) and [experiment plan](../configs/FULL_EXPERIMENT_PLAN.csv).

The qualified environment recorded in the manuscript is NVIDIA Tesla T4, Python 3.10.22, PyTorch 2.2.1+cu118, CUDA Toolkit 11.8, TorchSparse 2.1.0, torchac 0.9.3, Open3D 0.20.0, NumPy 1.26.4 and nvidia-ml-py 13.615.71. The measured campaign spans six physical T4 cards. GPU labels in the repository are pseudonyms retaining the same-device match across tables. The stored GPU driver version is 580.82.07 where populated in the block table. Some records lack driver metadata.

The geometry evaluation uses MPEG pc_error_d v0.13.4 with resolutions 59.7 for KITTI and 30,000 for Ford, in their dataset-specific coordinate units. The quality CSV distinguishes provided normals and estimation variants.
