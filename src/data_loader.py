from ucimlrepo import fetch_ucirepo
import pandas as pd


COLUMN_NAMES = {
    "X1": "credit_limit",
    "X2": "gender",
    "X3": "education",
    "X4": "marital_status",
    "X5": "age",

    "X6": "repay_status_sep",
    "X7": "repay_status_aug",
    "X8": "repay_status_jul",
    "X9": "repay_status_jun",
    "X10": "repay_status_may",
    "X11": "repay_status_apr",

    "X12": "bill_sep",
    "X13": "bill_aug",
    "X14": "bill_jul",
    "X15": "bill_jun",
    "X16": "bill_may",
    "X17": "bill_apr",

    "X18": "payment_sep",
    "X19": "payment_aug",
    "X20": "payment_jul",
    "X21": "payment_jun",
    "X22": "payment_may",
    "X23": "payment_apr"
}


def load_credit_data():

    print("Downloading UCI Credit Card dataset...")

    dataset = fetch_ucirepo(id=350)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # Rename columns
    X = X.rename(columns=COLUMN_NAMES)

    # Rename target
    y = y.rename(columns={"Y": "default_next_month"})

    # Combine features and target
    df = pd.concat([X, y], axis=1)

    print("\nDataset loaded successfully!")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nTarget distribution:")
    print(df["default_next_month"].value_counts())

    print("\nTarget percentage:")
    print(
        df["default_next_month"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nFirst 5 rows:")
    print(df.head())

    return df


if __name__ == "__main__":
    load_credit_data()