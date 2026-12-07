"""Core data validation, cleaning, financial analytics, scenario modeling, and goal-seeking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Contribution_Profit_INR",
]

OPTIONAL_COLUMNS = [
    "Order_Hour",
    "Delivery_Distance_km",
    "Return_Reason",
    "Customer_Rating",
]

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}

DEFAULT_LEVER_SPECS: dict[str, dict[str, Any]] = {
    "discount_pct_delta": {
        "label": "Discount Rate Change (percentage points)",
        "unit": "pp",
        "min": -20.0,
        "max": 10.0,
        "step": 0.5,
        "beneficial_dir": -1,  # lower discount -> higher profit
    },
    "return_rate_rel_change_pct": {
        "label": "Return Rate Relative Change (%)",
        "unit": "%",
        "min": -60.0,
        "max": 20.0,
        "step": 1.0,
        "beneficial_dir": -1,  # lower returns -> higher profit
    },
    "unit_cost_rel_change_pct": {
        "label": "Unit Product Cost Change (%)",
        "unit": "%",
        "min": -20.0,
        "max": 15.0,
        "step": 0.5,
        "beneficial_dir": -1,
    },
    "delivery_cost_rel_change_pct": {
        "label": "Delivery Cost Change (%)",
        "unit": "%",
        "min": -30.0,
        "max": 20.0,
        "step": 1.0,
        "beneficial_dir": -1,
    },
    "return_handling_rel_change_pct": {
        "label": "Return Handling Cost Change (%)",
        "unit": "%",
        "min": -40.0,
        "max": 20.0,
        "step": 1.0,
        "beneficial_dir": -1,
    },
    "list_price_rel_change_pct": {
        "label": "List Price Change (%)",
        "unit": "%",
        "min": -15.0,
        "max": 20.0,
        "step": 0.5,
        "beneficial_dir": 1,  # higher price -> higher profit
    },
}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


def _normalize_city(series: pd.Series) -> tuple[pd.Series, int]:
    cleaned = series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    lower = cleaned.str.lower()
    mapped = lower.map(CITY_ALIASES)
    alias_count = int(mapped.notna().sum())
    result = mapped.fillna(cleaned)
    result = result.replace({"nan": "Unknown", "": "Unknown", "None": "Unknown"})
    return result, alias_count


def clean_and_prepare_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, and enrich an uploaded e-commerce orders DataFrame in memory."""
    if df_raw is None or df_raw.empty:
        raise DataValidationError("The uploaded CSV file is empty (0 rows).")

    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    for opt_col in OPTIONAL_COLUMNS:
        if opt_col not in df.columns:
            df[opt_col] = np.nan

    initial_rows = len(df)

    # Clean string dimensions
    for col in ["Order_ID", "Category", "Product", "Sales_Channel", "Campaign", "Returned"]:
        df[col] = df[col].astype(str).str.strip()

    df["City"], city_aliases_fixed = _normalize_city(df["City"])

    # Normalize Returned flag
    ret_norm = df["Returned"].str.lower()
    yes_mask = ret_norm.isin(["yes", "true", "1", "y"])
    no_mask = ret_norm.isin(["no", "false", "0", "n"])
    invalid_ret = int((~(yes_mask | no_mask)).sum())
    if invalid_ret == len(df):
        raise DataValidationError(
            "Column 'Returned' must contain Yes/No (or True/False, 1/0) values."
        )
    df = df[yes_mask | no_mask].copy()
    df["Is_Returned"] = yes_mask.loc[df.index]
    df["Returned"] = np.where(df["Is_Returned"], "Yes", "No")

    # Parse dates
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates = int(df["Order_Date"].isna().sum())
    if invalid_dates == len(df):
        raise DataValidationError(
            "Column 'Order_Date' contains no valid dates."
        )
    df = df.dropna(subset=["Order_Date"]).copy()

    # Coerce numeric columns
    numeric_cols = [
        "Units",
        "List_Price_INR",
        "Discount_Pct",
        "Gross_Sales_INR",
        "Net_Sales_INR",
        "Unit_Cost_INR",
        "Delivery_Cost_INR",
        "Return_Handling_Cost_INR",
        "Promised_Delivery_Hours",
        "Actual_Delivery_Hours",
        "Contribution_Profit_INR",
        "Order_Hour",
        "Delivery_Distance_km",
        "Customer_Rating",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    required_num = [
        "Units",
        "List_Price_INR",
        "Discount_Pct",
        "Gross_Sales_INR",
        "Net_Sales_INR",
        "Unit_Cost_INR",
        "Delivery_Cost_INR",
        "Return_Handling_Cost_INR",
        "Promised_Delivery_Hours",
        "Actual_Delivery_Hours",
        "Contribution_Profit_INR",
    ]
    before_num_drop = len(df)
    df = df.dropna(subset=required_num).copy()
    dropped_bad_num = before_num_drop - len(df)

    # Filter non-positive units or prices
    invalid_units = int((df["Units"] <= 0).sum())
    df = df[df["Units"] > 0].copy()

    if df.empty:
        raise DataValidationError(
            "No valid rows remain after data-quality validation."
        )

    # Deduplicate Order_ID if exact duplicates exist
    dup_order_ids = int(df["Order_ID"].duplicated(keep="first").sum())
    if dup_order_ids > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()

    # Clamp Discount_Pct to [0, 100] and Customer_Rating to [1, 5] where present
    df["Discount_Pct"] = df["Discount_Pct"].clip(0.0, 100.0)
    missing_ratings = int(df["Customer_Rating"].isna().sum())
    df["Customer_Rating"] = df["Customer_Rating"].clip(1.0, 5.0)

    # Return reason cleaning
    df["Return_Reason"] = df["Return_Reason"].fillna("").astype(str).str.strip()
    df.loc[~df["Is_Returned"], "Return_Reason"] = "Not Returned"
    df.loc[df["Is_Returned"] & (df["Return_Reason"].isin(["", "nan", "None"])), "Return_Reason"] = "Unspecified"

    # Derived financial & operational columns
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Realized_Net_Sales_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Returned_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Total_Unit_Cost_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Total_Cost_INR"] = (
        df["Total_Unit_Cost_INR"] + df["Delivery_Cost_INR"] + df["Return_Handling_Cost_INR"]
    )
    df["Reconciled_Profit_INR"] = df["Realized_Net_Sales_INR"] - df["Total_Cost_INR"]
    reconciliation_max_diff = float(
        (df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs().max()
    )

    df["Delivery_Delay_Hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    df["Is_Late_Delivery"] = df["Delivery_Delay_Hours"] > 0
    df["Order_Date_Str"] = df["Order_Date"].dt.strftime("%Y-%m-%d")

    quality_report = {
        "initial_rows": initial_rows,
        "valid_rows": len(df),
        "city_aliases_standardized": city_aliases_fixed,
        "duplicate_order_ids_removed": dup_order_ids,
        "invalid_dates_removed": invalid_dates,
        "invalid_returned_flags_removed": invalid_ret,
        "invalid_numeric_rows_removed": dropped_bad_num + invalid_units,
        "missing_customer_ratings": missing_ratings,
        "reconciliation_max_diff_inr": reconciliation_max_diff,
        "date_min": df["Order_Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Order_Date"].max().strftime("%Y-%m-%d"),
    }
    return df, quality_report


def compute_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute reconciled financial and operational KPIs for a DataFrame slice."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discounts": 0.0,
            "ordered_net_sales": 0.0,
            "returned_sales": 0.0,
            "realized_net_sales": 0.0,
            "product_cost": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "total_cost": 0.0,
            "contribution_profit": 0.0,
            "profit_margin_realized_pct": 0.0,
            "profit_margin_ordered_pct": 0.0,
            "return_rate_pct": 0.0,
            "returned_orders": 0,
            "returned_profit_impact": 0.0,
            "non_returned_profit": 0.0,
            "avg_discount_pct": 0.0,
            "on_time_delivery_pct": 0.0,
            "avg_delivery_delay_hrs": 0.0,
            "avg_customer_rating": float("nan"),
        }

    orders = int(len(df))
    units = int(df["Units"].sum())
    gross_sales = float(df["Gross_Sales_INR"].sum())
    discounts = float(df["Discount_Amount_INR"].sum())
    ordered_net_sales = float(df["Net_Sales_INR"].sum())
    returned_sales = float(df["Returned_Sales_INR"].sum())
    realized_net_sales = float(df["Realized_Net_Sales_INR"].sum())
    product_cost = float(df["Total_Unit_Cost_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    total_cost = product_cost + delivery_cost + return_handling_cost
    contribution_profit = float(df["Contribution_Profit_INR"].sum())

    margin_realized = (contribution_profit / realized_net_sales * 100.0) if realized_net_sales > 0 else 0.0
    margin_ordered = (contribution_profit / ordered_net_sales * 100.0) if ordered_net_sales > 0 else 0.0
    returned_orders = int(df["Is_Returned"].sum())
    return_rate_pct = returned_orders / orders * 100.0
    returned_profit_impact = float(df.loc[df["Is_Returned"], "Contribution_Profit_INR"].sum())
    non_returned_profit = float(df.loc[~df["Is_Returned"], "Contribution_Profit_INR"].sum())

    avg_discount_pct = float(df["Discount_Pct"].mean())
    on_time_delivery_pct = float((~df["Is_Late_Delivery"]).mean() * 100.0)
    avg_delivery_delay_hrs = float(df["Delivery_Delay_Hours"].mean())
    avg_rating = float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else float("nan")

    return {
        "orders": orders,
        "units": units,
        "gross_sales": gross_sales,
        "discounts": discounts,
        "ordered_net_sales": ordered_net_sales,
        "returned_sales": returned_sales,
        "realized_net_sales": realized_net_sales,
        "product_cost": product_cost,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "total_cost": total_cost,
        "contribution_profit": contribution_profit,
        "profit_margin_realized_pct": margin_realized,
        "profit_margin_ordered_pct": margin_ordered,
        "return_rate_pct": return_rate_pct,
        "returned_orders": returned_orders,
        "returned_profit_impact": returned_profit_impact,
        "non_returned_profit": non_returned_profit,
        "avg_discount_pct": avg_discount_pct,
        "on_time_delivery_pct": on_time_delivery_pct,
        "avg_delivery_delay_hrs": avg_delivery_delay_hrs,
        "avg_customer_rating": avg_rating,
    }


def compute_segment_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by a categorical dimension."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    agg = df.groupby(group_col, dropna=False).agg(
        Orders=("Order_ID", "count"),
        Units=("Units", "sum"),
        Gross_Sales_INR=("Gross_Sales_INR", "sum"),
        Ordered_Net_Sales_INR=("Net_Sales_INR", "sum"),
        Realized_Net_Sales_INR=("Realized_Net_Sales_INR", "sum"),
        Discounts_INR=("Discount_Amount_INR", "sum"),
        Product_Cost_INR=("Total_Unit_Cost_INR", "sum"),
        Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
        Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
        Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
        Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
        Avg_Discount_Pct=("Discount_Pct", "mean"),
        On_Time_Pct=("Is_Late_Delivery", lambda s: float((~s).mean() * 100.0)),
        Avg_Rating=("Customer_Rating", "mean"),
    ).reset_index()

    agg["Profit_Margin_Pct"] = np.where(
        agg["Realized_Net_Sales_INR"] > 0,
        agg["Contribution_Profit_INR"] / agg["Realized_Net_Sales_INR"] * 100.0,
        0.0,
    )
    agg["Ordered_Margin_Pct"] = np.where(
        agg["Ordered_Net_Sales_INR"] > 0,
        agg["Contribution_Profit_INR"] / agg["Ordered_Net_Sales_INR"] * 100.0,
        0.0,
    )
    agg["Profit_Per_Order_INR"] = agg["Contribution_Profit_INR"] / agg["Orders"]
    return agg.sort_values("Contribution_Profit_INR", ascending=True).reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame, kpis: dict[str, Any]) -> list[dict[str, str]]:
    """Dynamically derive data-backed managerial insights from the filtered dataset."""
    if df.empty:
        return [
            {
                "title": "No Data in Current Selection",
                "detail": "Adjust your sidebar filters to view segment insights.",
                "severity": "info",
            }
        ]

    insights: list[dict[str, str]] = []

    # 1. Return drag insight
    ret_orders = kpis["returned_orders"]
    ret_rate = kpis["return_rate_pct"]
    ret_loss = abs(kpis["returned_profit_impact"])
    kept_profit = kpis["non_returned_profit"]
    if ret_orders > 0:
        insights.append(
            {
                "title": f"Returns Erase {ret_loss:,.0f} INR of Contribution Profit",
                "detail": (
                    f"{ret_orders:,} returned orders ({ret_rate:.1f}% of orders) generated "
                    f"-{ret_loss:,.0f} INR in direct losses (unrecovered product, delivery, and return-handling costs), "
                    f"offsetting {kept_profit:,.0f} INR earned on non-returned orders."
                ),
                "severity": "warning",
            }
        )

    # 2. Campaign margin disparity
    camp_df = compute_segment_breakdown(df, "Campaign")
    if len(camp_df) > 1:
        worst_camp = camp_df.iloc[0]
        best_camp = camp_df.iloc[-1]
        insights.append(
            {
                "title": f"Campaign Margin Gap: '{worst_camp['Campaign']}' vs '{best_camp['Campaign']}'",
                "detail": (
                    f"'{worst_camp['Campaign']}' ({int(worst_camp['Orders']):,} orders, avg discount "
                    f"{worst_camp['Avg_Discount_Pct']:.1f}%, return rate {worst_camp['Return_Rate_Pct']:.1f}%) "
                    f"delivered {worst_camp['Contribution_Profit_INR']:,.0f} INR profit "
                    f"({worst_camp['Profit_Margin_Pct']:.1f}% realized margin), compared with "
                    f"'{best_camp['Campaign']}' at {best_camp['Contribution_Profit_INR']:,.0f} INR "
                    f"({best_camp['Profit_Margin_Pct']:.1f}% realized margin)."
                ),
                "severity": "warning" if worst_camp["Contribution_Profit_INR"] < 0 else "info",
            }
        )

    # 3. Category & product profitability
    cat_df = compute_segment_breakdown(df, "Category")
    if len(cat_df) > 1:
        worst_cat = cat_df.sort_values("Profit_Margin_Pct").iloc[0]
        best_cat = cat_df.sort_values("Profit_Margin_Pct").iloc[-1]
        insights.append(
            {
                "title": f"Category Performance: '{worst_cat['Category']}' Trails on Margin",
                "detail": (
                    f"'{worst_cat['Category']}' has the lowest realized margin at "
                    f"{worst_cat['Profit_Margin_Pct']:.1f}% (return rate {worst_cat['Return_Rate_Pct']:.1f}%), "
                    f"while '{best_cat['Category']}' leads at {best_cat['Profit_Margin_Pct']:.1f}% "
                    f"(return rate {best_cat['Return_Rate_Pct']:.1f}%)."
                ),
                "severity": "info",
            }
        )

    # 4. Delivery timeliness association
    late_df = df[df["Is_Late_Delivery"]]
    ontime_df = df[~df["Is_Late_Delivery"]]
    if not late_df.empty and not ontime_df.empty:
        late_pct = len(late_df) / len(df) * 100.0
        late_ret = late_df["Is_Returned"].mean() * 100.0
        ontime_ret = ontime_df["Is_Returned"].mean() * 100.0
        late_rat = late_df["Customer_Rating"].mean()
        ontime_rat = ontime_df["Customer_Rating"].mean()
        rating_note = (
            f" and lower customer ratings ({late_rat:.2f} vs {ontime_rat:.2f})"
            if pd.notna(late_rat) and pd.notna(ontime_rat)
            else ""
        )
        insights.append(
            {
                "title": f"Late Deliveries ({late_pct:.1f}% of Orders) Correlate with Higher Returns",
                "detail": (
                    f"Orders delivered after the promised window show a {late_ret:.1f}% return rate "
                    f"vs {ontime_ret:.1f}% for on-time deliveries{rating_note}. "
                    f"(Note: historical association does not by itself prove causation.)"
                ),
                "severity": "info",
            }
        )

    # 5. Top return reason
    ret_only = df[df["Is_Returned"]]
    if not ret_only.empty:
        reason_stats = (
            ret_only.groupby("Return_Reason")
            .agg(Orders=("Order_ID", "count"), Profit_Impact=("Contribution_Profit_INR", "sum"))
            .sort_values("Orders", ascending=False)
        )
        top_reason = reason_stats.index[0]
        top_cnt = int(reason_stats.iloc[0]["Orders"])
        top_loss = abs(float(reason_stats.iloc[0]["Profit_Impact"]))
        insights.append(
            {
                "title": f"Top Return Driver: '{top_reason}' ({top_cnt:,} Returns)",
                "detail": (
                    f"'{top_reason}' accounts for {top_cnt / len(ret_only) * 100.0:.1f}% of all returns "
                    f"and -{top_loss:,.0f} INR in negative contribution profit."
                ),
                "severity": "info",
            }
        )

    # 6. Channel comparison
    chan_df = compute_segment_breakdown(df, "Sales_Channel")
    if len(chan_df) > 1:
        worst_ch = chan_df.sort_values("Profit_Margin_Pct").iloc[0]
        best_ch = chan_df.sort_values("Profit_Margin_Pct").iloc[-1]
        insights.append(
            {
                "title": f"Channel Mix: '{worst_ch['Sales_Channel']}' vs '{best_ch['Sales_Channel']}'",
                "detail": (
                    f"'{worst_ch['Sales_Channel']}' realizes {worst_ch['Profit_Margin_Pct']:.1f}% margin "
                    f"across {int(worst_ch['Orders']):,} orders, compared with "
                    f"'{best_ch['Sales_Channel']}' at {best_ch['Profit_Margin_Pct']:.1f}%."
                ),
                "severity": "info",
            }
        )

    return insights


def simulate_scenario(
    df: pd.DataFrame,
    discount_pct_delta: float = 0.0,
    return_rate_rel_change_pct: float = 0.0,
    unit_cost_rel_change_pct: float = 0.0,
    delivery_cost_rel_change_pct: float = 0.0,
    return_handling_rel_change_pct: float = 0.0,
    list_price_rel_change_pct: float = 0.0,
    scope_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """
    Evaluate a hypothetical scenario against the baseline DataFrame.

    Zero changes across all levers reproduce the exact historical baseline.
    Interactions between price/discount and return-rate changes are modeled
    jointly so realized revenue is only credited on non-returned orders without
    double-counting.
    """
    baseline = compute_kpis(df)
    if df.empty:
        return {"baseline": baseline, "scenario": baseline, "deltas": {}}

    if scope_mask is None:
        mask = np.ones(len(df), dtype=bool)
    else:
        mask = scope_mask.reindex(df.index, fill_value=False).to_numpy(dtype=bool)

    # Extract arrays for fast, vectorized scenario evaluation
    list_price = df["List_Price_INR"].to_numpy(dtype=float)
    units = df["Units"].to_numpy(dtype=float)
    disc_pct = df["Discount_Pct"].to_numpy(dtype=float)
    gross_sales = df["Gross_Sales_INR"].to_numpy(dtype=float)
    net_sales = df["Net_Sales_INR"].to_numpy(dtype=float)
    unit_cost = df["Total_Unit_Cost_INR"].to_numpy(dtype=float)
    deliv_cost = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    ret_hand_cost = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)

    # 1. Price & discount changes
    price_changed = (list_price_rel_change_pct != 0.0)
    disc_changed = (discount_pct_delta != 0.0)

    new_gross = np.where(
        mask & price_changed,
        units * list_price * (1.0 + list_price_rel_change_pct / 100.0),
        gross_sales,
    )
    new_disc_pct = np.where(
        mask & disc_changed,
        np.clip(disc_pct + discount_pct_delta, 0.0, 100.0),
        disc_pct,
    )
    new_ordered_net = np.where(
        mask & (price_changed | disc_changed),
        new_gross * (1.0 - new_disc_pct / 100.0),
        net_sales,
    )
    new_discounts = new_gross - new_ordered_net

    # 2. Cost changes
    new_unit_cost = np.where(
        mask,
        unit_cost * (1.0 + unit_cost_rel_change_pct / 100.0),
        unit_cost,
    )
    new_deliv_cost = np.where(
        mask,
        deliv_cost * (1.0 + delivery_cost_rel_change_pct / 100.0),
        deliv_cost,
    )

    # 3. Return rate & return handling cost changes
    base_ret_prob = is_ret.astype(float)
    new_ret_prob = base_ret_prob.copy()
    avg_ret_hand_on_returns = float(ret_hand_cost[is_ret].mean()) if is_ret.any() else 0.0

    if return_rate_rel_change_pct < 0.0:
        reduction_frac = np.clip(-return_rate_rel_change_pct / 100.0, 0.0, 1.0)
        new_ret_prob = np.where(mask & is_ret, 1.0 - reduction_frac, base_ret_prob)
        expected_ret_hand = (
            new_ret_prob
            * ret_hand_cost
            * np.where(mask, 1.0 + return_handling_rel_change_pct / 100.0, 1.0)
        )
    elif return_rate_rel_change_pct > 0.0:
        base_rate = float(base_ret_prob[mask].mean()) if mask.any() else 0.0
        target_rate = np.clip(base_rate * (1.0 + return_rate_rel_change_pct / 100.0), 0.0, 1.0)
        if base_rate < 1.0 and (~is_ret & mask).any():
            extra_prob = (target_rate - base_rate) / (1.0 - base_rate)
            new_ret_prob = np.where(mask & (~is_ret), np.clip(extra_prob, 0.0, 1.0), base_ret_prob)
        base_hand_for_extra = np.where(is_ret, ret_hand_cost, avg_ret_hand_on_returns)
        expected_ret_hand = (
            new_ret_prob
            * base_hand_for_extra
            * np.where(mask, 1.0 + return_handling_rel_change_pct / 100.0, 1.0)
        )
    else:
        expected_ret_hand = ret_hand_cost * np.where(
            mask, 1.0 + return_handling_rel_change_pct / 100.0, 1.0
        )

    # 4. Joint realized sales & contribution profit (no double-counting)
    expected_realized_net = new_ordered_net * (1.0 - new_ret_prob)
    expected_returned_sales = new_ordered_net * new_ret_prob
    expected_total_cost = new_unit_cost + new_deliv_cost + expected_ret_hand
    expected_profit = expected_realized_net - expected_total_cost

    sc_gross = float(new_gross.sum())
    sc_discounts = float(new_discounts.sum())
    sc_ordered_net = float(new_ordered_net.sum())
    sc_returned_sales = float(expected_returned_sales.sum())
    sc_realized_net = float(expected_realized_net.sum())
    sc_product_cost = float(new_unit_cost.sum())
    sc_delivery_cost = float(new_deliv_cost.sum())
    sc_ret_hand_cost = float(expected_ret_hand.sum())
    sc_total_cost = float(expected_total_cost.sum())
    sc_profit = float(expected_profit.sum())
    sc_margin_realized = (sc_profit / sc_realized_net * 100.0) if sc_realized_net > 0 else 0.0
    sc_margin_ordered = (sc_profit / sc_ordered_net * 100.0) if sc_ordered_net > 0 else 0.0
    sc_return_rate = float(new_ret_prob.mean() * 100.0)

    scenario = {
        "orders": baseline["orders"],
        "units": baseline["units"],
        "gross_sales": sc_gross,
        "discounts": sc_discounts,
        "ordered_net_sales": sc_ordered_net,
        "returned_sales": sc_returned_sales,
        "realized_net_sales": sc_realized_net,
        "product_cost": sc_product_cost,
        "delivery_cost": sc_delivery_cost,
        "return_handling_cost": sc_ret_hand_cost,
        "total_cost": sc_total_cost,
        "contribution_profit": sc_profit,
        "profit_margin_realized_pct": sc_margin_realized,
        "profit_margin_ordered_pct": sc_margin_ordered,
        "return_rate_pct": sc_return_rate,
    }

    deltas = {
        "contribution_profit": sc_profit - baseline["contribution_profit"],
        "profit_margin_realized_pp": sc_margin_realized - baseline["profit_margin_realized_pct"],
        "realized_net_sales": sc_realized_net - baseline["realized_net_sales"],
        "return_rate_pp": sc_return_rate - baseline["return_rate_pct"],
        "total_cost": sc_total_cost - baseline["total_cost"],
    }

    return {"baseline": baseline, "scenario": scenario, "deltas": deltas}


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    enabled_levers: list[str],
    lever_bounds: dict[str, tuple[float, float]] | None = None,
    scope_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """
    Search for the minimum-effort combination of enabled decision levers that
    achieves a target Contribution Profit (INR) or Profit Margin (%).

    Distinguishes:
    - 'already_met': baseline already meets or exceeds target
    - 'achieved': feasible lever combination found within bounds
    - 'unattainable': proven unattainable even at maximum beneficial bounds
    - 'not_found': max bounds can reach target, but search did not converge
    """
    if df.empty:
        return {"status": "unattainable", "message": "Dataset selection is empty."}

    valid_levers = [k for k in enabled_levers if k in DEFAULT_LEVER_SPECS]
    if not valid_levers:
        return {
            "status": "unattainable",
            "message": "Select at least one decision lever for goal-seeking.",
        }

    bounds = {}
    for k in valid_levers:
        spec = DEFAULT_LEVER_SPECS[k]
        lo, hi = lever_bounds[k] if (lever_bounds and k in lever_bounds) else (spec["min"], spec["max"])
        bounds[k] = (float(min(lo, hi)), float(max(lo, hi)))

    metric_key = (
        "contribution_profit"
        if target_metric == "Contribution Profit (INR)"
        else "profit_margin_realized_pct"
    )

    base_res = simulate_scenario(df, scope_mask=scope_mask)
    base_val = base_res["baseline"][metric_key]

    if base_val >= target_value:
        return {
            "status": "already_met",
            "message": f"Current baseline ({base_val:,.2f}) already meets or exceeds target ({target_value:,.2f}).",
            "levers": {k: 0.0 for k in valid_levers},
            "result": base_res,
            "max_achievable": base_val,
        }

    # Check extreme beneficial corner of the enabled bounds
    max_params = {}
    for k in valid_levers:
        lo, hi = bounds[k]
        beneficial_dir = DEFAULT_LEVER_SPECS[k]["beneficial_dir"]
        max_params[k] = hi if beneficial_dir > 0 else lo

    max_res = simulate_scenario(df, scope_mask=scope_mask, **max_params)
    max_val = max_res["scenario"][metric_key]

    if max_val < target_value - 1e-6:
        return {
            "status": "unattainable",
            "message": (
                f"Proven unattainable within the allowed bounds: even at maximum beneficial "
                f"interventions across all selected levers, the achievable {target_metric} is "
                f"{max_val:,.2f} (below target {target_value:,.2f})."
            ),
            "levers": max_params,
            "result": max_res,
            "max_achievable": max_val,
        }

    # Single-lever exact bisection if only 1 lever is enabled
    if len(valid_levers) == 1:
        k = valid_levers[0]
        lo_val = 0.0
        hi_val = max_params[k]
        for _ in range(40):
            mid = 0.5 * (lo_val + hi_val)
            res = simulate_scenario(df, scope_mask=scope_mask, **{k: mid})
            if res["scenario"][metric_key] >= target_value:
                hi_val = mid
            else:
                lo_val = mid
        final_res = simulate_scenario(df, scope_mask=scope_mask, **{k: hi_val})
        if final_res["scenario"][metric_key] >= target_value - 1e-3:
            return {
                "status": "achieved",
                "message": "Target achieved with minimum single-lever adjustment.",
                "levers": {k: round(hi_val, 2)},
                "result": final_res,
                "max_achievable": max_val,
            }

    # Multi-lever: first bisect along the proportional ray from 0 -> max_params,
    # then refine with coordinate descent to minimize normalized L2 effort.
    lo_t, hi_t = 0.0, 1.0
    for _ in range(32):
        mid_t = 0.5 * (lo_t + hi_t)
        params = {k: mid_t * max_params[k] for k in valid_levers}
        res = simulate_scenario(df, scope_mask=scope_mask, **params)
        if res["scenario"][metric_key] >= target_value:
            hi_t = mid_t
        else:
            lo_t = mid_t

    best_params = {k: hi_t * max_params[k] for k in valid_levers}
    best_res = simulate_scenario(df, scope_mask=scope_mask, **best_params)

    # Coordinate refinement: shrink each lever toward 0 while keeping target met
    for _ in range(4):
        for k in valid_levers:
            cur = best_params[k]
            if abs(cur) < 1e-4:
                continue
            lo_k, hi_k = 0.0, cur
            for _ in range(14):
                mid_k = 0.5 * (lo_k + hi_k)
                trial = dict(best_params)
                trial[k] = mid_k
                res = simulate_scenario(df, scope_mask=scope_mask, **trial)
                if res["scenario"][metric_key] >= target_value:
                    hi_k = mid_k
                    best_params = trial
                    best_res = res
                else:
                    lo_k = mid_k

    if best_res["scenario"][metric_key] >= target_value - 1e-2:
        return {
            "status": "achieved",
            "message": "Feasible intervention combination found within bounds.",
            "levers": {k: round(v, 2) for k, v in best_params.items()},
            "result": best_res,
            "max_achievable": max_val,
        }

    return {
        "status": "not_found",
        "message": (
            "Maximum bounds can reach the target, but the numerical search did not "
            "converge to a clean solution. Try widening bounds or enabling fewer levers."
        ),
        "levers": {k: round(v, 2) for k, v in best_params.items()},
        "result": best_res,
        "max_achievable": max_val,
    }
