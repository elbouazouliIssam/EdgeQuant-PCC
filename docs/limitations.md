# Limitations

- All reported board-energy measurements use Tesla T4 hardware. Whole-system energy and embedded deployment remain open.
- The sampled scenes and exploratory precision-policy comparisons do not establish generalization to independent acquisition sequences. Checkpoint training split overlap is unverified.
- D2 comparisons across provided and estimated normals warrant care. Exact geometry agreement applies within a scene and spatial operating point.
- Cross-mode decoding and native sparse INT8 were outside the validated execution path. The hybrid W8A8 result covers two scenes and three operating points.
- Sparse kernel signatures, full compiler/driver inventories and Tensor Core use remain open documentation items. The FP16-G mode retains protected FP32 and integer operations.
- The IEEE draft contains author and content placeholders, including several missing supplementary figure slots and a stale note after the absolute-performance table. The manuscript is preserved as an editable draft.
