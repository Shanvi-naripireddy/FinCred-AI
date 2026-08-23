from data_loader import load_credit_data


def create_features(df):

    df = df.copy()

    # --------------------------------------------------
    # 1. Identify monthly columns
    # --------------------------------------------------

    bill_columns = [
        "bill_sep",
        "bill_aug",
        "bill_jul",
        "bill_jun",
        "bill_may",
        "bill_apr"
    ]

    payment_columns = [
        "payment_sep",
        "payment_aug",
        "payment_jul",
        "payment_jun",
        "payment_may",
        "payment_apr"
    ]

    repay_columns = [
        "repay_status_sep",
        "repay_status_aug",
        "repay_status_jul",
        "repay_status_jun",
        "repay_status_may",
        "repay_status_apr"
    ]

    # --------------------------------------------------
    # 2. Clean bill/payment values
    # --------------------------------------------------

    # Credit card bills and payments cannot be negative.
    # Negative values in the source data are treated as zero.
    df[bill_columns] = df[bill_columns].clip(lower=0)
    df[payment_columns] = df[payment_columns].clip(lower=0)

    # --------------------------------------------------
    # 3. Average monthly bill
    # --------------------------------------------------

    df["average_bill"] = df[bill_columns].mean(axis=1)

    # --------------------------------------------------
    # 4. Average monthly payment
    # --------------------------------------------------

    df["average_payment"] = df[payment_columns].mean(axis=1)

    # --------------------------------------------------
    # 5. Credit utilization
    # --------------------------------------------------

    df["credit_utilization"] = (
        df["average_bill"] /
        df["credit_limit"].clip(lower=1)
    )

    # Cap extreme utilization values
    df["credit_utilization"] = df["credit_utilization"].clip(0, 2)

    # --------------------------------------------------
    # 6. Payment-to-bill ratio
    # --------------------------------------------------

    df["payment_to_bill_ratio"] = (
        df["average_payment"] /
        df["average_bill"].clip(lower=1)
    )

    # Cap extreme ratios
    df["payment_to_bill_ratio"] = (
        df["payment_to_bill_ratio"].clip(0, 5)
    )

    # --------------------------------------------------
    # 7. Maximum repayment delay
    # --------------------------------------------------

    df["max_repayment_delay"] = (
        df[repay_columns].clip(lower=0).max(axis=1)
    )

    # --------------------------------------------------
    # 8. Average repayment status
    # --------------------------------------------------

    df["average_repayment_status"] = (
        df[repay_columns].clip(lower=0).mean(axis=1)
    )

    # --------------------------------------------------
    # 9. Number of delayed payments
    # --------------------------------------------------

    df["delayed_payment_count"] = (
        df[repay_columns] > 0
    ).sum(axis=1)

    # --------------------------------------------------
    # 10. Severe delay count
    # --------------------------------------------------

    df["severe_delay_count"] = (
        df[repay_columns] >= 2
    ).sum(axis=1)

    # --------------------------------------------------
    # 11. Total payments
    # --------------------------------------------------

    df["total_payments"] = df[payment_columns].sum(axis=1)

    # --------------------------------------------------
    # 12. Total bills
    # --------------------------------------------------

    df["total_bills"] = df[bill_columns].sum(axis=1)

    # --------------------------------------------------
    # 13. Payment consistency
    # --------------------------------------------------

    df["payment_consistency"] = (
        (df[payment_columns] > 0).sum(axis=1) / len(payment_columns)
    )

    # --------------------------------------------------
    # 14. Recent payment behavior
    # --------------------------------------------------

    df["recent_payment_average"] = (
        df[
            [
                "payment_sep",
                "payment_aug",
                "payment_jul"
            ]
        ].mean(axis=1)
    )

    # --------------------------------------------------
    # 15. Recent repayment behavior
    # --------------------------------------------------

    df["recent_repayment_status"] = (
        df[
            [
                "repay_status_sep",
                "repay_status_aug",
                "repay_status_jul"
            ]
        ].clip(lower=0).mean(axis=1)
    )

    return df


if __name__ == "__main__":

    data = load_credit_data()

    engineered_data = create_features(data)

    print("\nFeature engineering completed!")

    print("\nDataset shape:")
    print(engineered_data.shape)

    print("\nEngineered features:")

    new_features = [
        "average_bill",
        "average_payment",
        "credit_utilization",
        "payment_to_bill_ratio",
        "max_repayment_delay",
        "average_repayment_status",
        "delayed_payment_count",
        "severe_delay_count",
        "total_payments",
        "total_bills",
        "payment_consistency",
        "recent_payment_average",
        "recent_repayment_status"
    ]

    print(engineered_data[new_features].head())

    print("\nChecking for invalid negative financial values...")

    financial_features = [
        "average_bill",
        "average_payment",
        "total_bills",
        "total_payments"
    ]

    for column in financial_features:
        print(
            f"{column}: "
            f"min={engineered_data[column].min():.2f}"
        )

    print("\nChecking for missing values...")
    print(
        "Total missing values:",
        engineered_data.isnull().sum().sum()
    )