"""Check the published campaign tables without rerunning codec experiments."""
from collections import Counter, defaultdict
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
MODE_LABEL = {
    "FP32": "FP32",
    "FP16_SELECTIVE_A": "FP16-A",
    "FP16_SELECTIVE_B": "FP16-B",
    "FP16_SELECTIVE_C": "FP16-C",
    "FP16_GLOBAL_PROTECTED": "FP16-G",
}

def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def setting(row):
    return row["dataset"], row["scene"], row["posQ"]

def key(row):
    return (*setting(row), row["mode"])

def close(actual, expected):
    return isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10)

def main():
    quality = read("results/rate_distortion/ALL_350_QUALITY_RESULTS.csv")
    chains = read("results/energy/ALL_1750_ENERGY_CHAINS.csv")
    blocks = read("results/energy/ALL_3500_ENERGY_BLOCKS.csv")
    paired = read("results/energy/ALL_1400_PAIRED_COMPARISONS.csv")
    require([len(rows) for rows in (quality, chains, blocks, paired)] == [350, 1750, 3500, 1400],
            "Unexpected campaign counts")
    reference = {setting(row): row for row in quality if row["mode"] == "FP32"}
    configurations = {key(row) for row in quality}
    require(len(reference) == 70 and len(configurations) == 350, "Incomplete quality grid")
    for row in quality:
        baseline = reference[setting(row)]
        for field in ("geometry_sha256", "D1_PSNR", "D2_PSNR"):
            require(row[field] and row[field] == baseline[field], f"{field} differs for {key(row)}")

    require(Counter(key(row) for row in chains) == dict.fromkeys(configurations, 5),
            "Incomplete performance grid")
    require(Counter(row["operation"] for row in blocks) == {"encoder": 1750, "decoder": 1750},
            "Unexpected stage block counts")
    by_configuration = defaultdict(list)
    for row in chains:
        require(row["bitstream_identity"] == row["voxel_identity"] == "True", f"Identity failed for {key(row)}")
        for metric in ("energy_J", "core_latency_ms"):
            stages = float(row[f"encoder_{metric}"]) + float(row[f"decoder_{metric}"])
            require(close(stages, row[f"total_{metric}"]), f"Stage sum mismatch for {key(row)}: {metric}")
        by_configuration[key(row)].append(row)

    for row in read("paper/tables/Table04_Absolute_Performance.csv"):
        mode = next(value for value, label in MODE_LABEL.items() if label == row["mode"])
        groups = [values for configuration, values in by_configuration.items() if configuration[-1] == mode]
        candidates = [candidate for candidate in paired if candidate["mode"] == mode]
        for field, summary, spread in (
            ("total_energy_J", "energy_J", "energy_SD"),
            ("total_core_latency_ms", "latency_ms", "latency_SD"),
            ("average_power_W", "power_W", None),
        ):
            values = [mean(float(entry[field]) for entry in group) for group in groups]
            require(close(mean(values), row[summary]), f"Mean mismatch for {mode}: {summary}")
            if spread:
                require(close(stdev(values), row[spread]), f"SD mismatch for {mode}: {spread}")
        for measure in ("energy", "latency", "power"):
            gain = mean(float(entry[f"{measure}_gain_percent"]) for entry in candidates) if candidates else 0
            require(close(gain, row[f"{measure}_gain"]), f"Paired gain mismatch for {mode}: {measure}")

    rde = read("results/rate_distortion/rde/RDE_1/RDE1_BD_SUMMARY.csv")
    bd = {(MODE_LABEL[row["mode"]], row["quality"], row["metric"]): row["mean_BD_percent"]
          for row in rde if row["scope"] == "ALL"}
    for row in read("paper/tables/Table05_BD_Global.csv"):
        for measure in ("BD_Rate", "BD_Energy", "BD_Latency"):
            index = row["mode"], row["quality"][:2], measure
            require(close(bd[index], row[f"{measure}_mean"]), f"BD summary mismatch: {index}")

    max_rate_change = max(abs(float(row["BPP"]) / float(reference[setting(row)]["BPP"]) - 1)
                          for row in quality)
    print(f"Verified {len(quality)} configurations, {len(chains)} chains, "
          f"{len(blocks)} blocks and {len(paired)} paired comparisons.")
    print(f"Maximum relative BPP change at matched spatial settings: {100 * max_rate_change:.5f}%.")

if __name__ == "__main__":
    main()

