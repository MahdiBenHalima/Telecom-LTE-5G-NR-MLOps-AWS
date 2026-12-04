
import argparse
import time

import pandas as pd
import requests


def replay_kpi(
    csv_path,
    technology,
    api_url,
    interval_seconds,
    max_predictions,
):
    technology = technology.upper()

    if technology not in ("LTE", "NR"):
        raise ValueError("Technology must be LTE or NR")

    df = pd.read_csv(csv_path)

    required = [
        "base_station",
        "sector",
        "timestamp",
        "rb_utilization",
    ]

    if technology == "LTE":
        required.append("rrc_users")

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise",
    )

    df = df.dropna(subset=required)

    df = df.sort_values(
        ["base_station", "sector", "timestamp"]
    )

    # Identifier une cellule ayant assez de mesures.
    # Le lag maximal du modele NR est 672.
    minimum_history = 700

    counts = (
        df.groupby(["base_station", "sector"])
        .size()
        .sort_values(ascending=False)
    )

    eligible = counts[counts >= minimum_history]

    if eligible.empty:
        raise ValueError(
            "No cell has sufficient historical observations"
        )

    base_station, sector = eligible.index[0]

    cell = df[
        (df["base_station"] == base_station)
        & (df["sector"] == sector)
    ].copy()

    cell = cell.sort_values("timestamp")
    cell = cell.drop_duplicates("timestamp")

    print("\nSELECTED CELL")
    print(f"Technology: {technology}")
    print(f"Base station: {base_station}")
    print(f"Sector: {sector}")
    print(f"Available observations: {len(cell)}")

    endpoint = api_url.rstrip("/") + "/predict/raw"

    # Historique initial.
    # LTE utilise notamment lag_96.
    # NR utilise lag_672.
    warmup_rows = 100 if technology == "LTE" else 673

    if len(cell) <= warmup_rows:
        raise ValueError("Insufficient rows for replay")

    session = requests.Session()

    successful_predictions = 0
    failed_predictions = 0
    warmup_requests = 0

    def send_row(row):
        payload = {
            "technology": technology,
            "base_station": str(row["base_station"]),
            "sector": str(row["sector"]),
            "timestamp": row["timestamp"].isoformat(),
            "rb_utilization": float(row["rb_utilization"]),
        }

        if technology == "LTE":
            payload["rrc_users"] = float(row["rrc_users"])

        response = session.post(
            endpoint,
            json=payload,
            timeout=30,
        )

        return response

    # --------------------------------------------------------
    # 1. PRECHARGEMENT DE L'HISTORIQUE
    # --------------------------------------------------------

    print("\nWARMUP STARTED")

    for _, row in cell.iloc[:warmup_rows].iterrows():
        response = send_row(row)
        warmup_requests += 1

        if response.status_code not in (200, 422):
            print(
                f"[WARMUP ERROR] "
                f"{response.status_code}: "
                f"{response.text[:200]}"
            )
            raise RuntimeError("Warmup failed")

        if warmup_requests % 50 == 0:
            print(f"Warmup: {warmup_requests}/{warmup_rows}")

    print("WARMUP COMPLETED")

    # --------------------------------------------------------
    # 2. STREAMING SIMULE
    # --------------------------------------------------------

    print("\nSTREAMING STARTED")

    streaming_rows = cell.iloc[
        warmup_rows:warmup_rows + max_predictions
    ]

    for _, row in streaming_rows.iterrows():
        response = send_row(row)

        if response.ok:
            successful_predictions += 1

            result = response.json()

            print(
                f"[PREDICTION] "
                f"{result['timestamp']} -> "
                f"{result['prediction_timestamp']} | "
                f"RB={result['predicted_rb_utilization']:.2f}% | "
                f"Champion={result['model_version']}"
            )

        else:
            failed_predictions += 1

            print(
                f"[ERROR] {response.status_code}: "
                f"{response.text[:300]}"
            )

        time.sleep(interval_seconds)

    print("\nREPLAY FINISHED")
    print(f"Warmup requests: {warmup_requests}")
    print(f"Successful predictions: {successful_predictions}")
    print(f"Failed predictions: {failed_predictions}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True)

    parser.add_argument(
        "--technology",
        choices=["LTE", "NR"],
        required=True,
    )

    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max-predictions",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    replay_kpi(
        csv_path=args.csv,
        technology=args.technology,
        api_url=args.api_url,
        interval_seconds=args.interval_seconds,
        max_predictions=args.max_predictions,
    )


if __name__ == "__main__":
    main()
