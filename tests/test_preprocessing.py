import pandas as pd

from preprocessing.pipeline import clean_and_engineer_time


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": [10.0, 11.0, 12.0, 9.0, 10.5, 5000.0, 10.0],
            "transaction_time": pd.date_range("2024-01-01", periods=6, freq="h").tolist()
            + [pd.Timestamp("2024-01-01")],
            "is_fraud": [0, 0, 0, 0, 1, 0, 0],
        }
    )


def test_unusual_normal_transactions_stay():
    assert 5000.0 in clean_and_engineer_time(frame())["amount"].tolist()


def test_identical_rows_are_kept_once():
    cleaned = clean_and_engineer_time(frame())
    assert len(cleaned) == 6
    assert not cleaned.duplicated().any()


def test_missing_values_are_filled():
    df = frame()
    df.loc[1, "amount"] = None
    assert clean_and_engineer_time(df)["amount"].notna().all()
