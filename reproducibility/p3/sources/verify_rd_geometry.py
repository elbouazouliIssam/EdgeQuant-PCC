
import sys
import json
import numpy as np
import torch
import hashlib

from kit.io import read_points

original = sys.argv[1]
decoded = sys.argv[2]
posQ = int(sys.argv[3])
pre_quantized = sys.argv[4] == "True"

xyz_original = read_points(original)
xyz_decoded = read_points(decoded)

def voxel_set(xyz):

    if pre_quantized:
        scaled = xyz
    else:
        scaled = xyz / 0.001 + 131072

    voxels = torch.round(
        torch.tensor(scaled) / posQ
    ).int().numpy()

    return np.unique(voxels, axis=0)

expected = voxel_set(xyz_original)
actual = voxel_set(xyz_decoded)

result = {
    "original_points": len(xyz_original),
    "decoded_points": len(xyz_decoded),
    "expected_voxels": len(expected),
    "decoded_voxels": len(actual),
    "voxel_identity": bool(
        np.array_equal(expected, actual)
    ),
    "geometry_sha256": hashlib.sha256(
        actual.tobytes()
    ).hexdigest()
}

print(json.dumps(result))
