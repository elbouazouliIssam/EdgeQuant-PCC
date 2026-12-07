# Experimental source inventory

- [quantization/](quantization/) contains retrieved paired FP16 functional and energy drivers and the environment-validation CDF audit. These programs expect the historical runtime directory layout, companion modules and staged source artifacts. Use the explicit arguments shown in each script and the qualified CUDA stack.
- [evaluation/](evaluation/) contains quality and rate–distortion–energy analysis scripts from the campaign.
- [profiling/](profiling/) contains the retrieved FP16 modular replay implementation. Isolated replay and the main codec P3 measurements have different boundaries.

The upstream implementation and checkpoint instructions are maintained by [RENO](https://github.com/NJUVISION/RENO). See [available reproduction steps](../docs/reproducibility.md).
