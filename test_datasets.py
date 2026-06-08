import pandas as pd
import numpy as np
from pathlib import Path

INPUT_DIR      = Path("sim_fed_datasets_diabetes")
OUTPUT_DIR     = Path("sim_fed_datasets_diabetes/federated")
LOCAL_NODES    = {"Region 1": 3, "Region 2": 3, "Region 3": 2}
TEMPORAL_SPLIT = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]
RANDOM_SEED    = 42

### ── Helpers ──────────────────────────────────────────────────────────────────────

def split_dataframe(df: pd.DataFrame, n: int, seed: int) -> list[pd.DataFrame]:
    """Randomly split a DataFrame into n roughly equal shards."""
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return [shard.reset_index(drop=True) for shard in np.array_split(df, n)]


def temporal_split(df: pd.DataFrame, ratios: list[float], seed: int) -> list[pd.DataFrame]:
    """Split a DataFrame into sequential temporal batches given ratio list."""
    assert abs(sum(ratios) - 1.0) < 1e-6, "Ratios must sum to 1"
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    batches, start = [], 0
    for i, ratio in enumerate(ratios):
        # last batch gets any leftover rows from rounding
        end = len(df) if i == len(ratios) - 1 else start + round(ratio * len(df))
        batches.append(df.iloc[start:end].reset_index(drop=True))
        start = end
    return batches


def save_split_info(output_dir: Path, state: str, node_sizes: list[int], shard_batch_sizes: dict):
    """Save a human-readable summary of the split for reproducibility."""
    lines = [f"State: {state}\n", f"Regional node total rows: {sum(node_sizes)}\n\n"]
    for i, node_size in enumerate(node_sizes):
        lines.append(f"  Local node {i+1} ({node_size} rows):\n")
        for j, bsize in enumerate(shard_batch_sizes[i]):
            label = "initial" if j == 0 else f"batch_{j}"
            lines.append(f"    {label}: {bsize} rows\n")

    with open(output_dir / state.lower() / "split_info.txt", "w", encoding="utf-8") as f:
        f.writelines(lines)

# ── Main ──────────────────────────────────────────────────────────────────────

def build_federated_structure():
    rng = np.random.default_rng(RANDOM_SEED)

    dataset = pd.read_csv(INPUT_DIR / "diabetes_012_health_indicators_BRFSS2015.csv")
    print(f"  Loaded {len(dataset):,} rows")

    region_1_df, region_2_df, region_3_df = np.array_split(dataset, 3)

    nodes = {
        "Region 1": region_1_df.reset_index(drop=True),
        "Region 2": region_2_df.reset_index(drop=True),
        "Region 3": region_3_df.reset_index(drop=True),
    }

    for state in nodes.keys():

        df = nodes[state]

        n_local = LOCAL_NODES[state]
        state_seed = int(rng.integers(0, 10_000))

        shards = split_dataframe(df, n_local, seed=state_seed)

        shard_batch_sizes = {}
        for i, shard in enumerate(shards):
            print(f"  Local node {i+1}: {len(shard):,} rows")

            batches = temporal_split(shard, TEMPORAL_SPLIT, seed=state_seed + i)

            node_dir = OUTPUT_DIR / state.lower() / f"local_{i+1}"
            node_dir.mkdir(parents=True, exist_ok=True)

            batch_labels = ["initial"] + [f"batch_{j}" for j in range(1, len(batches))]
            shard_batch_sizes[i] = []
            for label, batch in zip(batch_labels, batches):
                batch.to_csv(node_dir / f"{label}.csv", index=False)
                shard_batch_sizes[i].append(len(batch))

        save_split_info(
            OUTPUT_DIR,
            state,
            node_sizes=[len(s) for s in shards],
            shard_batch_sizes=shard_batch_sizes,
        )

    print("\nDone. Output structure:")
    for path in sorted(OUTPUT_DIR.rglob("*.csv")):
        print(f"  {path}")

if __name__ == "__main__":
    build_federated_structure()
