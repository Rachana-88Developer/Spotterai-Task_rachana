from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "eda_outputs"


def main() -> None:
    train = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    validation = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
    december = pd.read_csv(ROOT / "december-chart-inputs.csv", parse_dates=["date"])

    for name, frame in [("train", train), ("validation", validation), ("December", december)]:
        print(f"\n{name}: {len(frame):,} rows, {len(frame.columns)} columns")
        if "date" in frame:
            print(f"  dates: {frame['date'].min().date()} to {frame['date'].max().date()}")
        missing = frame.isna().sum()
        print(f"  missing values: {int(missing.sum()):,} ({missing[missing > 0].to_dict()})")
        print(f"  duplicate rows: {int(frame.duplicated().sum()):,}")
        if "load_id" in frame:
            print(f"  duplicate load IDs: {int(frame['load_id'].duplicated().sum()):,}")

    print("\nTraining target:")
    print(train["posted_rate"].describe(percentiles=[0.01, 0.5, 0.95, 0.99]).round(2))
    print(f"  non-positive rates: {int((train['posted_rate'] <= 0).sum())}")
    print(f"  non-positive distances: {int((train['distance'] <= 0).sum())}")
    print(f"  non-positive weights: {int((train['weight'] <= 0).sum())}")
    print("  missing by column:")
    print(train.isna().sum()[lambda values: values > 0].to_string())
    print("  numeric correlations with posted_rate:")
    print(train.select_dtypes(include="number").corr()["posted_rate"].drop("posted_rate").round(3).to_string())
    print("\nInitial leakage checks:")
    print("  load_id is an identifier, not a model feature.")
    print("  No target-derived aggregates have been created.")
    print("  market_index and quote_signal need source/timing confirmation before use.")

    monthly = train.groupby(train["date"].dt.to_period("M")).agg(
        rows=("posted_rate", "size"),
        median_rate=("posted_rate", "median"),
        median_market=("market_index", "median"),
    )
    print("\nMonthly training summary:")
    print(monthly.round(2).to_string())
    print("\nEquipment counts:")
    print(train["equipment"].value_counts().to_string())

    train_lanes = set(zip(train["pickup"], train["delivery"]))
    validation_lanes = list(zip(validation["pickup"], validation["delivery"]))
    unseen_lane_rows = sum(lane not in train_lanes for lane in validation_lanes)
    print("\nValidation generalization:")
    print(f"  unseen pickup locations: {len(set(validation['pickup']) - set(train['pickup']))}")
    print(f"  unseen delivery locations: {len(set(validation['delivery']) - set(train['delivery']))}")
    print(f"  unseen lanes: {unseen_lane_rows:,}/{len(validation):,} rows")
    available_in_december = set(december.columns)
    unavailable = sorted(set(train.columns) - available_in_december - {"load_id", "posted_rate"})
    print(f"  training fields unavailable in December: {', '.join(unavailable)}")
    print("  quote_signal's name alone cannot establish leakage.")

    OUTPUT.mkdir(exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.hist(train["posted_rate"], bins=60, color="#176B73", edgecolor="white")
    axis.set_xlim(0, train["posted_rate"].quantile(0.99))
    axis.set(title="Training freight-rate distribution (view capped at p99)", xlabel="Posted rate", ylabel="Loads")
    fig.tight_layout()
    fig.savefig(OUTPUT / "rate_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    x = monthly.index.astype(str)
    axes[0].plot(x, monthly["median_rate"], marker="o", color="#176B73")
    axes[0].set_ylabel("Median posted rate")
    axes[0].set_title("Monthly training trends")
    axes[1].plot(x, monthly["median_market"], marker="o", color="#C56A36")
    axes[1].set_ylabel("Median market index")
    axes[1].tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(OUTPUT / "monthly_trends.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved two charts in {OUTPUT.name}/")


if __name__ == "__main__":
    main()