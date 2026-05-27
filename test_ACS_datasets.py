from folktables import ACSDataSource, ACSIncome
import os
import pandas as pd
import numpy as np
from pathlib import Path

STATES         = ["CA","TX","NY","IN"]
INPUT_DIR      = Path("sim_fed_case_study_2018")
OUTPUT_DIR     = Path("sim_fed_case_study_2018/federated")
LOCAL_NODES    = {"CA": 4, "TX": 3, "NY": 3, "IN": 2}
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

    for state in STATES:
        print(f"\nProcessing {state}...")
        df = pd.read_csv(INPUT_DIR / f"{state.lower()}.csv")
        print(f"  Loaded {len(df):,} rows")

        n_local = LOCAL_NODES[state]
        # use a different seed per state but still reproducible
        state_seed = int(rng.integers(0, 10_000))

        # ── 1. split into local node shards ───────────────────────────────────
        shards = split_dataframe(df, n_local, seed=state_seed)

        shard_batch_sizes = {}
        for i, shard in enumerate(shards):
            print(f"  Local node {i+1}: {len(shard):,} rows")

            # ── 2. temporal split within each shard ───────────────────────────
            batches = temporal_split(shard, TEMPORAL_SPLIT, seed=state_seed + i)

            # ── 3. save ───────────────────────────────────────────────────────
            node_dir = OUTPUT_DIR / state.lower() / f"local_{i+1}"
            node_dir.mkdir(parents=True, exist_ok=True)

            batch_labels = ["initial"] + [f"batch_{j}" for j in range(1, len(batches))]
            shard_batch_sizes[i] = []
            for label, batch in zip(batch_labels, batches):
                batch.to_csv(node_dir / f"{label}.csv", index=False)
                shard_batch_sizes[i].append(len(batch))

        # ── 4. save split summary ─────────────────────────────────────────────
        save_split_info(
            OUTPUT_DIR,
            state,
            node_sizes=[len(s) for s in shards],
            shard_batch_sizes=shard_batch_sizes
        )

    print("\nDone. Output structure:")
    for path in sorted(OUTPUT_DIR.rglob("*.csv")):
        print(f"  {path}")


def main():

    data_source = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person')

    for state in ["CA","TX","NY","IN"]:
        data = data_source.get_data(states=[state], download=True)
        features, labels, _ = ACSIncome.df_to_pandas(data)

        dataset = features.copy()
        dataset['income'] = labels

        dataset.to_csv(f'sim_fed_case_study_2018\\{state.lower()}.csv', index=False)

if __name__ == "__main__":
    # main()
    build_federated_structure()
