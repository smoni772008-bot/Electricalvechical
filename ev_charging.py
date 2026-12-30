"""
EV Charging Station Usage Forecasting and Grid Impact Modelling
Student-friendly baseline implementation using the UrbanEV hourly CSV matrices.

Expected files inside data/:
    volume.csv      - hourly charging energy (kWh), rows=time, columns=zones
    occupancy.csv   - hourly busy/occupancy values, same layout as volume.csv
Optional:
    duration.csv    - hourly charging duration, same layout
    inf.csv         - station/zone information (not required by this baseline)

IMPORTANT:
- The UrbanEV public benchmark files are zone-level matrices, not necessarily
  individual vehicle transaction records.
- The time index below assumes hourly rows starting 2022-09-01 00:00.
- Grid status is a historical-relative indicator, NOT a real feeder/transformer
  safety assessment. Real grid capacity readings are needed for that.
- Waiting time is a rough proxy based on predicted occupancy and historical
  duration, not a live queue prediction.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
VOLUME_FILE = DATA_DIR / "volume.csv"
OCCUPANCY_FILE = DATA_DIR / "occupancy.csv"
DURATION_FILE = DATA_DIR / "duration.csv"

START_TIME = "2022-09-01 00:00:00"
TEST_FRACTION = 0.20
RANDOM_STATE = 42


def load_matrix(path):
    """Read an UrbanEV-style matrix: rows are hours, columns are zones."""
    if not path.exists():
        raise FileNotFoundError(f"Cannot find {path}. Put the UrbanEV CSV file in the data folder.")

    frame = pd.read_csv(path)

    # Some copies may contain an exported index column.
    first_col = str(frame.columns[0]).lower()
    if first_col.startswith("unnamed"):
        frame = frame.drop(columns=frame.columns[0])

    # Convert all values to numeric; non-numeric cells become missing.
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(axis=1, how="all")
    frame = frame.interpolate(limit_direction="both").ffill().bfill()

    if frame.empty:
        raise ValueError(f"{path} has no usable numeric data.")

    return frame


def matrix_to_long(frame, value_name):
    """Convert time-by-zone matrix to one row per hour and zone."""
    frame = frame.copy()
    frame.index.name = "time_step"
    long_df = frame.reset_index().melt(
        id_vars="time_step",
        var_name="zone",
        value_name=value_name
    )
    return long_df


def build_dataset():
    volume = load_matrix(VOLUME_FILE)
    occupancy = load_matrix(OCCUPANCY_FILE)

    # Use only common zone columns and common time rows.
    common_zones = [c for c in volume.columns if c in occupancy.columns]
    common_rows = min(len(volume), len(occupancy))

    if not common_zones:
        raise ValueError(
            "volume.csv and occupancy.csv do not have matching zone columns. "
            "Check that both files come from the same UrbanEV data version."
        )

    volume = volume.loc[:common_rows - 1, common_zones]
    occupancy = occupancy.loc[:common_rows - 1, common_zones]

    data = matrix_to_long(volume, "volume")
    occ_long = matrix_to_long(occupancy, "occupancy")
    data = data.merge(occ_long, on=["time_step", "zone"], how="inner")

    if DURATION_FILE.exists():
        duration = load_matrix(DURATION_FILE)
        duration_zones = [c for c in common_zones if c in duration.columns]
        duration_rows = min(common_rows, len(duration))
        duration = duration.loc[:duration_rows - 1, duration_zones]
        dur_long = matrix_to_long(duration, "duration")
        data = data.merge(dur_long, on=["time_step", "zone"], how="left")
    else:
        data["duration"] = np.nan

    data["duration"] = data["duration"].fillna(data["duration"].median())
    data["duration"] = data["duration"].fillna(0)

    start = pd.Timestamp(START_TIME)
    data["datetime"] = start + pd.to_timedelta(data["time_step"], unit="h")
    data["hour"] = data["datetime"].dt.hour
    data["day_of_week"] = data["datetime"].dt.dayofweek
    data["month"] = data["datetime"].dt.month
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    data = data.sort_values(["zone", "time_step"]).reset_index(drop=True)

    # Previous-hour and previous-day values help forecast the next hour.
    for lag in [1, 2, 3, 24]:
        data[f"volume_lag_{lag}"] = data.groupby("zone")["volume"].shift(lag)
        data[f"occupancy_lag_{lag}"] = data.groupby("zone")["occupancy"].shift(lag)

    # Target is the next hour, so the model forecasts one hour ahead.
    data["target_volume"] = data.groupby("zone")["volume"].shift(-1)
    data["target_occupancy"] = data.groupby("zone")["occupancy"].shift(-1)
    data["target_time_step"] = data["time_step"] + 1

    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return data


def train_and_evaluate(data):
    feature_cols = [
        "zone", "hour", "day_of_week", "month", "is_weekend",
        "duration",
        "volume_lag_1", "volume_lag_2", "volume_lag_3", "volume_lag_24",
        "occupancy_lag_1", "occupancy_lag_2",
        "occupancy_lag_3", "occupancy_lag_24"
    ]

    # Convert zone names to numeric category codes.
    data = data.copy()
    data["zone_code"] = data["zone"].astype("category").cat.codes
    feature_cols[0] = "zone_code"

    # Chronological split prevents training on future rows.
    unique_times = np.sort(data["target_time_step"].unique())
    split_at = int(len(unique_times) * (1 - TEST_FRACTION))
    test_start = unique_times[split_at]

    train = data[data["target_time_step"] < test_start]
    test = data[data["target_time_step"] >= test_start]

    if train.empty or test.empty:
        raise ValueError("Not enough data for a chronological train/test split.")

    X_train, X_test = train[feature_cols], test[feature_cols]

    demand_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    occupancy_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    demand_model.fit(X_train, train["target_volume"])
    occupancy_model.fit(X_train, train["target_occupancy"])

    demand_pred = np.maximum(demand_model.predict(X_test), 0)
    occupancy_pred = np.maximum(occupancy_model.predict(X_test), 0)

    mae = mean_absolute_error(test["target_volume"], demand_pred)
    rmse = np.sqrt(mean_squared_error(test["target_volume"], demand_pred))

    print("\n========== MODEL EVALUATION ==========")
    print(f"Demand MAE  : {mae:.3f} kWh")
    print(f"Demand RMSE : {rmse:.3f} kWh")

    results = test[["datetime", "zone", "target_volume", "target_occupancy"]].copy()
    results["predicted_volume_kwh"] = demand_pred
    results["predicted_occupancy"] = occupancy_pred
    results.to_csv("prediction_results.csv", index=False)

    return demand_model, occupancy_model, feature_cols, data, results


def analyse_crowding_waiting_and_grid(data, results):
    # Predicted occupancy is treated as a crowding indicator.
    output = results.copy()
    occ_max = max(float(data["occupancy"].max()), 1.0)

    # Normalize occupancy to a 0..1 fraction for this rough indicator.
    occ_fraction = output["predicted_occupancy"] / occ_max
    output["crowding_status"] = np.where(
        occ_fraction >= 0.75, "High",
        np.where(occ_fraction >= 0.40, "Medium", "Low")
    )

    # Rough waiting proxy: occupancy fraction multiplied by typical duration.
    # This is NOT an actual queueing-theory or live-wait estimate.
    typical_duration = max(float(data["duration"].median()), 0.0)
    output["estimated_wait_hours"] = occ_fraction.clip(0, 1) * typical_duration

    # Grid indicator: compare predicted city/zone total with historical 95th percentile.
    hourly_actual_total = data.groupby("time_step")["volume"].sum()
    historical_peak_threshold = hourly_actual_total.quantile(0.95)

    predicted_total = output.groupby("datetime")["predicted_volume_kwh"].sum()
    grid = predicted_total.rename("predicted_total_kwh").to_frame()
    grid["historical_95th_percentile_kwh"] = historical_peak_threshold
    grid["grid_demand_indicator"] = np.where(
        grid["predicted_total_kwh"] >= historical_peak_threshold,
        "High demand period",
        "Normal demand period"
    )

    output.to_csv("crowding_waiting_results.csv", index=False)
    grid.to_csv("grid_impact_results.csv")

    print("\n========== CROWDING & WAITING ESTIMATE ==========")
    print(output[[
        "datetime", "zone", "predicted_occupancy",
        "crowding_status", "estimated_wait_hours"
    ]].head(10).to_string(index=False))

    print("\n========== GRID DEMAND INDICATOR ==========")
    print(grid.head(10).to_string())

    # Recommend less-crowded zones for each forecast hour.
    recommendations = (
        output.sort_values(["datetime", "predicted_occupancy"])
        .groupby("datetime")
        .head(3)
        [["datetime", "zone", "predicted_occupancy", "crowding_status"]]
    )
    recommendations.to_csv("station_recommendations.csv", index=False)

    print("\n========== LESS-CROWDED ZONE SUGGESTIONS ==========")
    print(recommendations.head(12).to_string(index=False))

    return output, grid


def create_graphs(data, results, grid):
    # Actual vs predicted demand for a sample of test records.
    sample = results.head(100)

    plt.figure(figsize=(11, 5))
    plt.plot(sample["target_volume"].to_numpy(), label="Actual demand")
    plt.plot(sample["predicted_volume_kwh"].to_numpy(), label="Predicted demand")
    plt.title("EV Charging Demand: Actual vs Predicted")
    plt.xlabel("Test samples")
    plt.ylabel("Charging volume (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("demand_prediction.png", dpi=300)
    plt.show()

    # Hourly demand trend across all zones.
    hourly = data.groupby("datetime")["volume"].sum().head(168)
    plt.figure(figsize=(11, 5))
    plt.plot(hourly.index, hourly.values)
    plt.title("EV Charging Demand Trend")
    plt.xlabel("Date and time")
    plt.ylabel("Total charging volume (kWh)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("charging_demand_trend.png", dpi=300)
    plt.show()

    # Historical-relative grid indicator.
    plt.figure(figsize=(11, 5))
    plt.plot(grid.index, grid["predicted_total_kwh"], label="Predicted total")
    plt.axhline(
        grid["historical_95th_percentile_kwh"].iloc[0],
        linestyle="--",
        label="Historical 95th percentile"
    )
    plt.title("Grid Demand Indicator (Historical Comparison)")
    plt.xlabel("Forecast hour")
    plt.ylabel("Total charging volume (kWh)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("grid_demand_indicator.png", dpi=300)
    plt.show()


def main():
    print("EV Charging Station Usage Forecasting and Grid Impact Modelling")
    print("Loading UrbanEV dataset...")

    data = build_dataset()
    print(f"Prepared records: {len(data):,}")
    print(f"Zones available: {data['zone'].nunique()}")

    _, _, _, prepared_data, results = train_and_evaluate(data)
    crowding, grid = analyse_crowding_waiting_and_grid(prepared_data, results)
    create_graphs(prepared_data, results, grid)

    print("\nCompleted! Check the generated CSV files and PNG graphs.")
    print("Note: This is a research/demo baseline, not a live charging or grid-control system.")


if __name__ == "__main__":
    main()
