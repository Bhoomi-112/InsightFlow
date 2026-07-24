import pandas as pd
import numpy as np

COL_MAP = {
    "Restaurant Name": "name",
    "Average Cost for two": "avg_cost",
    "Has Table booking": "has_table_booking",
    "Has Online delivery": "has_online_delivery",
    "Is delivering now": "is_delivering",
    "Switch to order menu": "switch_to_order",
    "Price range": "price_range",
    "Aggregate rating": "rating",
    "Rating text": "rating_text",
    "Rating color": "rating_color",
}


def clean_zomato(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.rename(columns=COL_MAP, inplace=True, errors="ignore")

    bool_cols = ["has_table_booking", "has_online_delivery", "is_delivering", "switch_to_order"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": True, "No": False, "yes": True, "no": False})

    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    if "avg_cost" in df.columns:
        df["avg_cost"] = pd.to_numeric(df["avg_cost"], errors="coerce")

    if "Votes" in df.columns:
        df.rename(columns={"Votes": "votes"}, inplace=True)
        df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)

    if "Cuisines" in df.columns:
        df.rename(columns={"Cuisines": "cuisines"}, inplace=True)

    if "Locality" in df.columns:
        df.rename(columns={"Locality": "locality"}, inplace=True)

    if "City" in df.columns:
        df.rename(columns={"City": "city"}, inplace=True)

    return df


def general_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
    return df
