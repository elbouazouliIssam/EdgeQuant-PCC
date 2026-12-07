
import torch
import torchac
import copy
import hashlib
import json
import runpy
import sys
import argparse

from pathlib import Path
from network import Network

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=[
    "FP32",
    "FP16_SELECTIVE_A",
    "FP16_SELECTIVE_B",
    "FP16_SELECTIVE_C",
    "FP16_GLOBAL_PROTECTED"
],
    required=True
)

parser.add_argument(
    "--operation",
    choices=["encoder", "decoder"],
    required=True
)

parser.add_argument("--work", required=True)


parser.add_argument(
    "--dataset",
    choices=["KITTI", "Ford"],
    required=True
)

parser.add_argument("--scene", required=True)
parser.add_argument("--posQ", type=int, required=True)

args = parser.parse_args()


ROOT = Path("/content/RENO-main")
WORK = Path(args.work)

WORK.mkdir(parents=True, exist_ok=True)

MODE = args.mode
OPERATION = args.operation

records = []
handles = []

# ==========================================
# 1. Hash des tenseurs entiers
# ==========================================

def tensor_hash(tensor):

    array = (
        tensor.detach()
        .cpu()
        .contiguous()
        .numpy()
    )

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


# ==========================================
# 2. Quantification selective temporaire
# ==========================================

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

# ==========================================
# 3. Instrumentation du codage arithmetique
# ==========================================


from kit import op

original_normalize = op._convert_to_int_and_normalize

def checked_normalize(cdf, *a, **kw):

    assert cdf.dtype == torch.float32, cdf.dtype

    assert torch.isfinite(cdf).all()

    assert (
        cdf[:, 1:] >= cdf[:, :-1]
    ).all(), "Non-monotonic CDF"

    return original_normalize(cdf, *a, **kw)

op._convert_to_int_and_normalize = checked_normalize


original_encode = (
    torchac.encode_int16_normalized_cdf
)

original_decode = (
    torchac.decode_int16_normalized_cdf
)

expected = []

if OPERATION == "decoder":

    expected = json.loads(
        (WORK / "encoder_cdf.json").read_text()
    )


def cdf_record(cdf):


    assert cdf.dtype == torch.int16

    return {
        "index": len(records),
        "shape": list(cdf.shape),
        "dtype": str(cdf.dtype),
        "cdf_sha256": tensor_hash(cdf)
    }


def save_records():

    path = WORK / f"{OPERATION}_cdf.json"

    path.write_text(
        json.dumps(records, indent=2)
    )


def encode_wrapper(cdf, symbols, *a, **kw):

    record = cdf_record(cdf)

    record["symbol_sha256"] = (
        tensor_hash(symbols)
    )

    stream = original_encode(
        cdf, symbols, *a, **kw
    )

    records.append(record)
    save_records()

    return stream


def decode_wrapper(cdf, stream, *a, **kw):

    record = cdf_record(cdf)

    index = record["index"]

    assert index < len(expected)

    reference = expected[index]

    same_cdf = (
        record["shape"] == reference["shape"]
        and record["cdf_sha256"]
        == reference["cdf_sha256"]
    )

    record["cdf_identity"] = same_cdf

    if not same_cdf:

        records.append(record)
        save_records()

        raise RuntimeError(
            f"CDF mismatch at call {index}"
        )

    symbols = original_decode(
        cdf, stream, *a, **kw
    )

    record["symbol_sha256"] = (
        tensor_hash(symbols)
    )

    record["symbol_identity"] = (
        record["symbol_sha256"]
        == reference["symbol_sha256"]
    )

    records.append(record)
    save_records()

    assert record["symbol_identity"], (
        f"Symbol mismatch at call {index}"
    )

    return symbols


torchac.encode_int16_normalized_cdf = (
    encode_wrapper
)

torchac.decode_int16_normalized_cdf = (
    decode_wrapper
)

# ==========================================
# 4. Execute original RENO
# ==========================================


if args.dataset == "KITTI":

    scene = ROOT / (
        f"data/kittidet_examples/{args.scene}.ply"
    )

    ckpt = ROOT / "model/KITTIDetection/ckpt.pt"

else:

    scene = ROOT / (
        f"data/ford_vox1mm_examples/{args.scene}.ply"
    )

    ckpt = ROOT / "model/Ford/ckpt.pt"

assert scene.is_file(), scene
assert ckpt.is_file(), ckpt


compressed = WORK / "compressed"
decoded = WORK / "decoded"

compressed.mkdir(exist_ok=True)
decoded.mkdir(exist_ok=True)

bitstream = compressed / f"{args.scene}.ply.bin"

if OPERATION == "encoder":

    script = ROOT / "compress.py"

    sys.argv = [
        str(script),
        f"--input_glob={scene}",
        f"--output_folder={compressed}",
        f"--ckpt={ckpt}",
        f"--posQ={args.posQ}"
    ]

else:

    script = ROOT / "decompress.py"

    sys.argv = [
        str(script),
        f"--input_glob={bitstream}",
        f"--output_folder={decoded}",
        f"--ckpt={ckpt}"
    ]

if args.dataset == "Ford":

    sys.argv.append(
        "--is_data_pre_quantized=True"
    )

try:

    runpy.run_path(
        str(script),
        run_name="__main__"
    )

finally:

    Network.__init__ = original_init

    torchac.encode_int16_normalized_cdf = (
        original_encode
    )

    torchac.decode_int16_normalized_cdf = (
        original_decode
    )

    for handle in handles:
        handle.remove()

    save_records()

assert len(records) > 0

if OPERATION == "decoder":

    assert len(records) == len(expected)

    assert all(
        r["cdf_identity"]
        and r["symbol_identity"]
        for r in records
    )

    print("CDF IDENTITY: TRUE")
    print("SYMBOL IDENTITY: TRUE")

print("CDF calls:", len(records))
print("MODE:", MODE)
print("OPERATION:", OPERATION)
print("FUNCTIONAL TEST: SUCCESS")
