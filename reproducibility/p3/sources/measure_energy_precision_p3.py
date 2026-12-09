
import sys
import time
import json
import torch
import pynvml as nv
import numpy as np
from pathlib import Path

nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(0)

MIN_DURATION = 10.0
WARMUP = 5

latencies = []

state = {
    "completed": 0,
    "start": None,
    "energy_start": None,
    "energy_end": None,
    "end": None
}

def begin_sample():

    torch.cuda.synchronize()

    if state["completed"] == WARMUP:

        torch.cuda.reset_peak_memory_stats()

        state["energy_start"] = (
            nv.nvmlDeviceGetTotalEnergyConsumption(handle)
        )

        state["start"] = time.perf_counter()

    return time.perf_counter()


def end_sample(start):

    torch.cuda.synchronize()

    end = time.perf_counter()

    if state["completed"] >= WARMUP:

        latencies.append(end - start)

        state["energy_end"] = (
            nv.nvmlDeviceGetTotalEnergyConsumption(handle)
        )

        state["end"] = time.perf_counter()

    state["completed"] += 1

    return time.time()


def repeat_files(files):

    assert len(files) == 1, "One scene per block required"

    while True:

        yield files[0]

        if state["start"] is not None:

            duration = state["end"] - state["start"]

            if duration >= MIN_DURATION:
                break



import copy
from network import Network

MODE = sys.argv.pop(1)

VALID_MODES = [
    "FP32",
    "FP16_SELECTIVE_A",
    "FP16_SELECTIVE_B",
    "FP16_SELECTIVE_C",
    "FP16_GLOBAL_PROTECTED"
]

assert MODE in VALID_MODES, MODE

handles = []

print("BENCHMARK PRECISION:", MODE)

def pre_hook(module, inputs):

    x = copy.copy(inputs[0])

    x.feats = x.feats.to(torch.float16)

    return (x,) + inputs[1:]


def post_hook(module, inputs, output):

    assert output.feats.dtype == torch.float16

    result = copy.copy(output)

    # Retour FP32 pour le reste de la chaine
    result.feats = output.feats.float()

    return result


original_init = Network.__init__


def cast_input_half(module, inputs):

    assert isinstance(inputs[0], torch.Tensor)

    return (
        inputs[0].half(),
    ) + inputs[1:]


def cast_input_float(module, inputs):

    assert isinstance(inputs[0], torch.Tensor)

    return (
        inputs[0].float(),
    ) + inputs[1:]


def embedding_output_float(module, inputs, output):

    assert output.dtype == torch.float16

    return output.float()


def check_half_output(module, inputs, output):

    assert output.dtype == torch.float16


def patched_init(self, *a, **kw):

    original_init(self, *a, **kw)

    strategies = {
        "FP32": [],
        "FP16_SELECTIVE_A": ["prior_resnet"],
        "FP16_SELECTIVE_B": ["target_resnet"],
        "FP16_SELECTIVE_C": [
            "prior_resnet", "target_resnet"
        ],
        "FP16_GLOBAL_PROTECTED": [
            "prior_resnet", "target_resnet"
        ]
    }

    # Quantification des ResNet

    for name in strategies[MODE]:

        module = getattr(self, name)

        module.half()

        handles.append(
            module.register_forward_pre_hook(
                pre_hook
            )
        )

        handles.append(
            module.register_forward_hook(
                post_hook
            )
        )

        print(
            "FP16 RESNET:", name,
            flush=True
        )

    # Quantification globale protegee

    if MODE == "FP16_GLOBAL_PROTECTED":

        learned_modules = [
            "prior_embedding",
            "target_embedding",
            "pred_head_s0",
            "pred_head_s1",
            "pred_head_s1_emb"
        ]

        for name in learned_modules:

            module = getattr(self, name)

            module.half()

            print(
                "FP16 LEARNED MODULE:",
                name,
                flush=True
            )

        for name in learned_modules:

            root = getattr(self, name)

            for subname, module in root.named_modules():

                # Les indices restent entiers.
                # Sortie FP32 pour les additions
                # et interfaces entre modules.

                if isinstance(
                    module, torch.nn.Embedding
                ):

                    handles.append(
                        module.register_forward_hook(
                            embedding_output_float
                        )
                    )

                # Calcul Linear avec entrees
                # et poids FP16.

                elif isinstance(
                    module, torch.nn.Linear
                ):

                    handles.append(
                        module.register_forward_pre_hook(
                            cast_input_half
                        )
                    )

                    handles.append(
                        module.register_forward_hook(
                            check_half_output
                        )
                    )

                # Softmax volontairement FP32.

                elif isinstance(
                    module, torch.nn.Softmax
                ):

                    handles.append(
                        module.register_forward_pre_hook(
                            cast_input_float
                        )
                    )

        # Verification des parametres

        allowed = set(
            learned_modules + [
                "prior_resnet",
                "target_resnet"
            ]
        )

        for name, parameter in self.named_parameters():

            top = name.split(".")[0]

            print(
                "PARAMETER:",
                name,
                parameter.dtype,
                flush=True
            )

            if top in allowed:

                assert (
                    parameter.dtype == torch.float16
                ), name

            elif parameter.requires_grad:

                raise RuntimeError(
                    f"Unexpected learned parameter: {name}"
                )


Network.__init__ = patched_init

mode = sys.argv.pop(1)

assert mode in ["compress", "decompress"]

source_path = Path(__file__).parent / f"{mode}.py"
source = source_path.read_text()

prefix = "enc" if mode == "compress" else "dec"

start_marker = f"{prefix}_time_start = time.time()"
end_marker = f"{prefix}_time_end = time.time()"

assert source.count(start_marker) == 1
assert source.count(end_marker) == 1

source = source.replace(
    start_marker,
    f"{prefix}_time_start = time.time(); "
    "sample_start = begin_sample()"
)

source = source.replace(
    end_marker,
    f"{prefix}_time_end = end_sample(sample_start)"
)

# Modifier uniquement la boucle expérimentale
if mode == "compress":

    import re

    source, count = re.subn(
        r"tqdm\(range\(len\(file_path_ls\)\)\)",
        "tqdm(repeat_files([0]))",
        source
    )

    assert count == 1, "Encoder loop not found"

else:

    marker = "tqdm(file_path_ls)"

    assert source.count(marker) == 1

    source = source.replace(
        marker,
        "tqdm(repeat_files(file_path_ls))"
    )



# ==========================================================
# P3 — CPU MEMORY OUTPUT
# ==========================================================

from pathlib import Path as _P3Path

_p3_core_latencies = []


def _p3_core_end(start):

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    if state["completed"] >= WARMUP:
        _p3_core_latencies.append(elapsed)

    return time.time()


def _p3_patch_source(source, mode):

    def replace_exact(old, new):

        nonlocal source

        assert source.count(old) == 1, (
            f"P3 marker mismatch: {old[:100]}"
        )

        source = source.replace(old, new, 1)

    if mode == "compress":

        # Preserve the original core latency boundary.

        replace_exact(
            "enc_time_end = end_sample(sample_start)",
            "enc_time_end = _p3_core_end(sample_start)"
        )

        # Build the exact original bitstream in CPU memory
        # without writing to disk on every repetition.

        original_write = (
            "        with open(compressed_file_path, 'wb') as f:\n"
            "            f.write(np.array(args.posQ, dtype=np.float16).tobytes())\n"
            "            f.write(np.array(base_x_len, dtype=np.int32).tobytes())\n"
            "            f.write(np.array(base_x_coords, dtype=np.int32).tobytes())\n"
            "            f.write(np.array(base_x_feats, dtype=np.uint8).tobytes())\n"
            "            f.write(byte_stream)"
        )

        memory_write = (
            "        _p3_final_bitstream = b''.join((\n"
            "            np.array(args.posQ, dtype=np.float16).tobytes(),\n"
            "            np.array(base_x_len, dtype=np.int32).tobytes(),\n"
            "            np.array(base_x_coords, dtype=np.int32).tobytes(),\n"
            "            np.array(base_x_feats, dtype=np.uint8).tobytes(),\n"
            "            byte_stream\n"
            "        ))"
        )

        replace_exact(
            original_write,
            memory_write
        )

        # Compute BPP directly from the serialized bytes.
        # End energy measurement after output materialization.

        replace_exact(
            "bpp_ls.append(op.get_file_size_in_bits(compressed_file_path)/N)",
            "bpp_ls.append(len(_p3_final_bitstream) * 8 / N)\n"
            "        end_sample(sample_start)"
        )

    elif mode == "decompress":

        # Preserve the original core latency boundary.

        replace_exact(
            "dec_time_end = end_sample(sample_start)",
            "dec_time_end = _p3_core_end(sample_start)"
        )

        # Preserve GPU-to-CPU transfer.
        # Remove only repeated PLY serialization and writing.

        replace_exact(
            "io.save_ply_ascii_geo(scan.float().cpu().numpy(), decompressed_file_path)",
            "_p3_final_scan = scan.float().cpu().numpy()\n"
            "        end_sample(sample_start)"
        )

    else:

        raise ValueError(f"Unsupported operation: {mode}")

    return source


source = _p3_patch_source(source, mode)

# ==========================================================
# END P3 SOURCE PATCH
# ==========================================================


sys.argv[0] = str(source_path)

try:

    exec(
        compile(source, str(source_path), "exec"),
        globals()
    )

    n = len(latencies)

    duration = state["end"] - state["start"]

    energy = (
        state["energy_end"] - state["energy_start"]
    ) / 1000

    assert n > 0
    assert duration >= MIN_DURATION
    assert energy > 0

    latency = np.mean(latencies) * 1000

    result = {
        "samples": n,
        "warmup_samples": WARMUP,
        "block_duration_s": duration,
        "block_energy_J": energy,
        "latency_ms": float(latency),
        "latency_std_ms": float(
            np.std(latencies, ddof=1)
        ) * 1000 if n > 1 else 0,
        "energy_gpu_J": energy / n,
        "average_power_W": energy / duration,
        "peak_memory_MiB": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
        "FPS": 1000 / latency,
        "block_FPS": n / duration
    }


    result.update({
        "precision": MODE,
        "operation": mode,
        "gpu_uuid": nv.nvmlDeviceGetUUID(handle),
        "gpu_name": torch.cuda.get_device_name(0),
        "temperature_end_C":
            nv.nvmlDeviceGetTemperature(
                handle, nv.NVML_TEMPERATURE_GPU
            ),
        "power_limit_W":
            nv.nvmlDeviceGetPowerManagementLimit(
                handle
            ) / 1000,
        "block_latency_ms": duration * 1000 / n
    })

    # ==========================================================
    # P3 — FINAL METRICS
    # ==========================================================

    assert len(_p3_core_latencies) == n

    result["energy_protocol"] = "P3_CPU_MEMORY_OUTPUT"

    result["core_latency_ms"] = (
        float(np.mean(_p3_core_latencies)) * 1000
    )

    result["core_latency_std_ms"] = (
        float(np.std(_p3_core_latencies, ddof=1)) * 1000
        if n > 1 else 0.0
    )

    result["materialized_latency_ms"] = result["latency_ms"]

    result["materialized_latency_std_ms"] = (
        result["latency_std_ms"]
    )

    result["output_materialization_ms"] = (
        result["materialized_latency_ms"]
        - result["core_latency_ms"]
    )

    result["inter_sample_overhead_ms"] = (
        result["block_latency_ms"]
        - result["materialized_latency_ms"]
    )

    result["core_FPS"] = (
        1000 / result["core_latency_ms"]
    )

    result["materialized_FPS"] = (
        1000 / result["materialized_latency_ms"]
    )

    # Save the last result only after all measurements
    # have been finalized.

    torch.cuda.synchronize()

    _p3_save_start = time.perf_counter()

    if mode == "compress":

        _P3Path(compressed_file_path).write_bytes(
            _p3_final_bitstream
        )

        result["final_output_bytes"] = len(
            _p3_final_bitstream
        )

    elif mode == "decompress":

        io.save_ply_ascii_geo(
            _p3_final_scan,
            decompressed_file_path
        )

        result["final_output_bytes"] = (
            _P3Path(decompressed_file_path).stat().st_size
        )

    result["final_output_ms"] = (
        time.perf_counter() - _p3_save_start
    ) * 1000

    result["repeated_disk_output"] = False
    result["output_materialized_on_cpu"] = True

    print("ENERGY_JSON:", json.dumps(result))

finally:

    nv.nvmlShutdown()
