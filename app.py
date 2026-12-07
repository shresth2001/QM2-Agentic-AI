"""Interactive E-Commerce Profitability & Management Decision-Support App."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    DEFAULT_LEVER_SPECS,
    REQUIRED_COLUMNS,
    DataValidationError,
    clean_and_prepare_data,
    compute_kpis,
    compute_segment_breakdown,
    generate_management_insights,
    simulate_scenario,
    solve_goal_seek,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clear_upload_state() -> None:
    """Clear all session-specific uploaded data and derived state."""
    for key in ["upload_sig", "df_clean", "quality_report", "upload_error"]:
        st.session_state.pop(key, None)


def _handle_upload(uploaded_file) -> None:
    """Process an uploaded CSV strictly in server memory per session."""
    if uploaded_file is None:
        _clear_upload_state()
        return

    raw_bytes = uploaded_file.getvalue()
    sig = f"{uploaded_file.name}:{len(raw_bytes)}:{hashlib.sha256(raw_bytes).hexdigest()}"
    if st.session_state.get("upload_sig") == sig:
        return

    # New or replaced upload: clear previous state first
    _clear_upload_state()
    st.session_state["upload_sig"] = sig

    try:
        df_raw = pd.read_csv(io.BytesIO(raw_bytes))
        df_clean, quality_report = clean_and_prepare_data(df_raw)
        st.session_state["df_clean"] = df_clean
        st.session_state["quality_report"] = quality_report
    except DataValidationError as exc:
        st.session_state["upload_error"] = str(exc)
    except UnicodeDecodeError:
        st.session_state["upload_error"] = (
            "Could not decode the file as UTF-8 CSV. Please export as a standard UTF-8 CSV."
        )
    except Exception as exc:
        st.session_state["upload_error"] = f"Unable to parse CSV file: {exc}"


def _fmt_inr(val: float) -> str:
    return f"₹{val:,.0f}"


def _build_waterfall(kpis: dict) -> go.Figure:
    """Build a financial reconciliation waterfall from Gross Sales to Contribution Profit."""
    labels = [
        "Gross Sales",
        "Discounts",
        "Ordered Net Sales",
        "Returned Sales",
        "Realized Net Sales",
        "Product Cost (COGS)",
        "Delivery Cost",
        "Return Handling",
        "Contribution Profit",
    ]
    measures = [
        "absolute",
        "relative",
        "total",
        "relative",
        "total",
        "relative",
        "relative",
        "relative",
        "total",
    ]
    values = [
        kpis["gross_sales"],
        -kpis["discounts"],
        0,
        -kpis["returned_sales"],
        0,
        -kpis["product_cost"],
        -kpis["delivery_cost"],
        -kpis["return_handling_cost"],
        0,
    ]
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            connector={"line": {"color": "rgba(120,120,120,0.4)"}},
            increasing={"marker": {"color": "#1f77b4"}},
            decreasing={"marker": {"color": "#d62728"}},
            totals={"marker": {"color": "#2ca02c"}},
        )
    )
    fig.update_layout(
        title="Financial Reconciliation Bridge (INR)",
        yaxis_title="Amount (INR)",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def main() -> None:
    st.title("📊 E-Commerce Profitability & Decision-Support Dashboard")
    st.warning(
        "**Privacy Notice:** Please do not upload confidential or personally identifiable "
        "data to this public classroom application. Uploaded files are processed in memory "
        "for your current session only and are never saved to disk or shared."
    )

    with st.sidebar:
        st.header("1. Upload Dataset")
        uploaded_file = st.file_uploader(
            "Upload an e-commerce orders CSV",
            type=["csv"],
            help="Any compatible CSV filename is accepted.",
        )
        _handle_upload(uploaded_file)

    if "upload_error" in st.session_state:
        st.error(f"**Dataset Validation Error:** {st.session_state['upload_error']}")
        st.info(
            "Required columns: `" + "`, `".join(REQUIRED_COLUMNS) + "`"
        )
        return

    if "df_clean" not in st.session_state:
        st.info(
            "### Get Started\n"
            "Upload a compatible e-commerce orders `.csv` file using the **Upload Dataset** "
            "control in the left sidebar.\n\n"
            "**Required columns:**\n"
            + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
        )
        return

    df: pd.DataFrame = st.session_state["df_clean"]
    q_report: dict = st.session_state["quality_report"]

    # Sidebar filters
    with st.sidebar:
        st.header("2. Segment Filters")
        min_d = df["Order_Date"].min().date()
        max_d = df["Order_Date"].max().date()
        date_range = st.date_input(
            "Order Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )

        cities = sorted(df["City"].unique().tolist())
        sel_cities = st.multiselect("City", cities, default=cities)

        categories = sorted(df["Category"].unique().tolist())
        sel_categories = st.multiselect("Category", categories, default=categories)

        campaigns = sorted(df["Campaign"].unique().tolist())
        sel_campaigns = st.multiselect("Campaign", campaigns, default=campaigns)

        channels = sorted(df["Sales_Channel"].unique().tolist())
        sel_channels = st.multiselect("Sales Channel", channels, default=channels)

        ret_filter = st.selectbox("Return Status", ["All", "Not Returned Only", "Returned Only"])
        deliv_filter = st.selectbox("Delivery Timeliness", ["All", "On-Time Only", "Late Only"])

    # Apply filters
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_d, max_d

    mask = (
        (df["Order_Date"].dt.date >= start_d)
        & (df["Order_Date"].dt.date <= end_d)
        & (df["City"].isin(sel_cities))
        & (df["Category"].isin(sel_categories))
        & (df["Campaign"].isin(sel_campaigns))
        & (df["Sales_Channel"].isin(sel_channels))
    )
    if ret_filter == "Not Returned Only":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]

    if deliv_filter == "On-Time Only":
        mask &= ~df["Is_Late_Delivery"]
    elif deliv_filter == "Late Only":
        mask &= df["Is_Late_Delivery"]

    df_filt = df[mask].copy()

    if df_filt.empty:
        st.warning(
            "No orders match the current filter selection. Please broaden one or more "
            "filters in the sidebar."
        )
        return

    kpis = compute_kpis(df_filt)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Executive Overview",
            "🔍 Segment & Driver Diagnostics",
            "🎛️ What-If & Sensitivity",
            "🎯 Goal-Seeking & Decision Support",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Executive Overview & Financial Reconciliation
    # ------------------------------------------------------------------
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Gross Sales", _fmt_inr(kpis["gross_sales"]), f"{kpis['orders']:,} orders")
        c2.metric(
            "Realized Net Sales",
            _fmt_inr(kpis["realized_net_sales"]),
            f"Ordered Net: {_fmt_inr(kpis['ordered_net_sales'])}",
        )
        c3.metric(
            "Contribution Profit",
            _fmt_inr(kpis["contribution_profit"]),
            f"Realized Margin: {kpis['profit_margin_realized_pct']:.2f}%",
        )
        c4.metric(
            "Return Rate",
            f"{kpis['return_rate_pct']:.2f}%",
            f"{kpis['returned_orders']:,} returned orders",
            delta_color="inverse",
        )

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Avg Discount", f"{kpis['avg_discount_pct']:.1f}%", f"-{_fmt_inr(kpis['discounts'])}")
        c6.metric(
            "On-Time Delivery",
            f"{kpis['on_time_delivery_pct']:.1f}%",
            f"Avg delay: {kpis['avg_delivery_delay_hrs']:+.1f} hrs",
        )
        rating_str = (
            f"{kpis['avg_customer_rating']:.2f} / 5.0"
            if pd.notna(kpis["avg_customer_rating"])
            else "N/A"
        )
        c7.metric("Avg Customer Rating", rating_str)
        c8.metric(
            "Ordered Margin",
            f"{kpis['profit_margin_ordered_pct']:.2f}%",
            "Profit / Ordered Net Sales",
        )

        with st.expander("Financial Definitions & Data Quality Summary", expanded=False):
            st.markdown(
                """
                **Financial Reconciliation Logic:**
                - **Gross Sales** = `Units × List_Price_INR`
                - **Discounts** = `Gross_Sales_INR − Net_Sales_INR`
                - **Ordered Net Sales** = `Net_Sales_INR` across all orders
                - **Realized Net Sales** = `Net_Sales_INR` on **non-returned** orders only (returned orders forfeit sales revenue while still incurring product, delivery, and return-handling costs)
                - **Contribution Profit** = `Realized Net Sales − (Units × Unit_Cost_INR) − Delivery_Cost_INR − Return_Handling_Cost_INR`
                - **Profit Margin (%)** *(primary)* = `Contribution Profit / Realized Net Sales`
                """
            )
            st.json(q_report)

        st.plotly_chart(_build_waterfall(kpis), use_container_width=True)

        # Daily trend
        daily = (
            df_filt.groupby("Order_Date", as_index=False)
            .agg(
                Realized_Net_Sales=("Realized_Net_Sales_INR", "sum"),
                Contribution_Profit=("Contribution_Profit_INR", "sum"),
            )
            .sort_values("Order_Date")
        )
        fig_trend = px.line(
            daily,
            x="Order_Date",
            y=["Realized_Net_Sales", "Contribution_Profit"],
            title="Daily Realized Net Sales vs. Contribution Profit",
            labels={"value": "INR", "Order_Date": "Date", "variable": "Metric"},
        )
        fig_trend.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_trend, use_container_width=True)

        # Management Insights
        st.subheader("Management Insights")
        insights = generate_management_insights(df_filt, kpis)
        for item in insights:
            if item["severity"] == "warning":
                st.warning(f"**{item['title']}** — {item['detail']}")
            else:
                st.info(f"**{item['title']}** — {item['detail']}")

    # ------------------------------------------------------------------
    # TAB 2: Segment & Driver Diagnostics
    # ------------------------------------------------------------------
    with tab2:
        dim = st.selectbox(
            "Analyze Profitability By",
            ["Campaign", "Category", "Product", "Sales_Channel", "City"],
        )
        seg_df = compute_segment_breakdown(df_filt, dim)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_prof = px.bar(
                seg_df,
                x="Contribution_Profit_INR",
                y=dim,
                orientation="h",
                color="Profit_Margin_Pct",
                color_continuous_scale="RdYlGn",
                title=f"Contribution Profit & Margin (%) by {dim}",
                labels={"Contribution_Profit_INR": "Contribution Profit (INR)"},
            )
            fig_prof.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_prof, use_container_width=True)

        with col_r:
            fig_ret = px.scatter(
                seg_df,
                x="Avg_Discount_Pct",
                y="Return_Rate_Pct",
                size="Orders",
                color="Profit_Margin_Pct",
                color_continuous_scale="RdYlGn",
                text=dim,
                title=f"Discount % vs. Return Rate % by {dim} (bubble = orders)",
                labels={
                    "Avg_Discount_Pct": "Avg Discount (%)",
                    "Return_Rate_Pct": "Return Rate (%)",
                },
            )
            fig_ret.update_traces(textposition="top center")
            fig_ret.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_ret, use_container_width=True)

        st.dataframe(
            seg_df[
                [
                    dim,
                    "Orders",
                    "Realized_Net_Sales_INR",
                    "Contribution_Profit_INR",
                    "Profit_Margin_Pct",
                    "Avg_Discount_Pct",
                    "Return_Rate_Pct",
                    "On_Time_Pct",
                    "Avg_Rating",
                ]
            ].style.format(
                {
                    "Orders": "{:,}",
                    "Realized_Net_Sales_INR": "₹{:,.0f}",
                    "Contribution_Profit_INR": "₹{:,.0f}",
                    "Profit_Margin_Pct": "{:.2f}%",
                    "Avg_Discount_Pct": "{:.1f}%",
                    "Return_Rate_Pct": "{:.1f}%",
                    "On_Time_Pct": "{:.1f}%",
                    "Avg_Rating": "{:.2f}",
                }
            ),
            use_container_width=True,
        )

        # Return reasons & Delivery performance
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            ret_only = df_filt[df_filt["Is_Returned"]]
            if not ret_only.empty:
                rr = (
                    ret_only.groupby("Return_Reason", as_index=False)
                    .agg(Orders=("Order_ID", "count"), Loss_INR=("Contribution_Profit_INR", "sum"))
                    .sort_values("Loss_INR")
                )
                fig_rr = px.bar(
                    rr,
                    x="Orders",
                    y="Return_Reason",
                    orientation="h",
                    title="Returned Orders by Reason",
                    color="Loss_INR",
                    color_continuous_scale="Reds_r",
                )
                fig_rr.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
                st.plotly_chart(fig_rr, use_container_width=True)
            else:
                st.info("No returned orders in the current filter selection.")

        with col_d2:
            deliv_df = df_filt.copy()
            deliv_df["Delivery_Status"] = np.where(
                deliv_df["Is_Late_Delivery"], "Late Delivery", "On-Time Delivery"
            )
            ds = compute_segment_breakdown(deliv_df, "Delivery_Status")
            fig_ds = px.bar(
                ds,
                x="Delivery_Status",
                y=["Profit_Margin_Pct", "Return_Rate_Pct"],
                barmode="group",
                title="On-Time vs. Late Delivery: Margin & Return Rate (%)",
                labels={"value": "Percentage (%)", "variable": "Metric"},
            )
            fig_ds.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_ds, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: What-If & Sensitivity Analysis
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Interactive Scenario Simulator")
        st.caption(
            "Model hypothetical operational and pricing interventions on the currently "
            "filtered orders. Setting all sliders to 0 reproduces the exact historical baseline."
        )

        scope_col, scope_val_col = st.columns(2)
        with scope_col:
            scope_type = st.selectbox(
                "Apply Interventions To",
                ["All Filtered Orders", "Specific Campaign", "Specific Category"],
            )
        scope_mask = None
        with scope_val_col:
            if scope_type == "Specific Campaign":
                target_camp = st.selectbox("Select Campaign", sorted(df_filt["Campaign"].unique()))
                scope_mask = df_filt["Campaign"] == target_camp
            elif scope_type == "Specific Category":
                target_cat = st.selectbox("Select Category", sorted(df_filt["Category"].unique()))
                scope_mask = df_filt["Category"] == target_cat
            else:
                st.write("Scope: All filtered orders")

        if st.button("Reset All Levers to Baseline (0)"):
            for k in DEFAULT_LEVER_SPECS:
                st.session_state[f"whatif_{k}"] = 0.0

        s1, s2, s3 = st.columns(3)
        with s1:
            disc_delta = st.slider(
                DEFAULT_LEVER_SPECS["discount_pct_delta"]["label"],
                min_value=-20.0,
                max_value=10.0,
                value=float(st.session_state.get("whatif_discount_pct_delta", 0.0)),
                step=0.5,
                key="whatif_discount_pct_delta",
            )
            ret_change = st.slider(
                DEFAULT_LEVER_SPECS["return_rate_rel_change_pct"]["label"],
                min_value=-60.0,
                max_value=20.0,
                value=float(st.session_state.get("whatif_return_rate_rel_change_pct", 0.0)),
                step=1.0,
                key="whatif_return_rate_rel_change_pct",
            )
        with s2:
            price_change = st.slider(
                DEFAULT_LEVER_SPECS["list_price_rel_change_pct"]["label"],
                min_value=-15.0,
                max_value=20.0,
                value=float(st.session_state.get("whatif_list_price_rel_change_pct", 0.0)),
                step=0.5,
                key="whatif_list_price_rel_change_pct",
            )
            unit_cost_change = st.slider(
                DEFAULT_LEVER_SPECS["unit_cost_rel_change_pct"]["label"],
                min_value=-20.0,
                max_value=15.0,
                value=float(st.session_state.get("whatif_unit_cost_rel_change_pct", 0.0)),
                step=0.5,
                key="whatif_unit_cost_rel_change_pct",
            )
        with s3:
            deliv_change = st.slider(
                DEFAULT_LEVER_SPECS["delivery_cost_rel_change_pct"]["label"],
                min_value=-30.0,
                max_value=20.0,
                value=float(st.session_state.get("whatif_delivery_cost_rel_change_pct", 0.0)),
                step=1.0,
                key="whatif_delivery_cost_rel_change_pct",
            )
            ret_hand_change = st.slider(
                DEFAULT_LEVER_SPECS["return_handling_rel_change_pct"]["label"],
                min_value=-40.0,
                max_value=20.0,
                value=float(st.session_state.get("whatif_return_handling_rel_change_pct", 0.0)),
                step=1.0,
                key="whatif_return_handling_rel_change_pct",
            )

        sim = simulate_scenario(
            df_filt,
            discount_pct_delta=disc_delta,
            return_rate_rel_change_pct=ret_change,
            unit_cost_rel_change_pct=unit_cost_change,
            delivery_cost_rel_change_pct=deliv_change,
            return_handling_rel_change_pct=ret_hand_change,
            list_price_rel_change_pct=price_change,
            scope_mask=scope_mask,
        )
        b_res, sc_res, d_res = sim["baseline"], sim["scenario"], sim["deltas"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Scenario Contribution Profit",
            _fmt_inr(sc_res["contribution_profit"]),
            f"{d_res['contribution_profit']:+,.0f} INR vs baseline",
        )
        m2.metric(
            "Scenario Profit Margin",
            f"{sc_res['profit_margin_realized_pct']:.2f}%",
            f"{d_res['profit_margin_realized_pp']:+.2f} pp",
        )
        m3.metric(
            "Scenario Realized Net Sales",
            _fmt_inr(sc_res["realized_net_sales"]),
            f"{d_res['realized_net_sales']:+,.0f} INR",
        )
        m4.metric(
            "Scenario Return Rate",
            f"{sc_res['return_rate_pct']:.2f}%",
            f"{d_res['return_rate_pp']:+.2f} pp",
            delta_color="inverse",
        )

        comp_df = pd.DataFrame(
            {
                "Metric": [
                    "Gross Sales",
                    "Discounts",
                    "Realized Net Sales",
                    "Product Cost",
                    "Delivery Cost",
                    "Return Handling Cost",
                    "Contribution Profit",
                ],
                "Historical Baseline (INR)": [
                    b_res["gross_sales"],
                    b_res["discounts"],
                    b_res["realized_net_sales"],
                    b_res["product_cost"],
                    b_res["delivery_cost"],
                    b_res["return_handling_cost"],
                    b_res["contribution_profit"],
                ],
                "Hypothetical Scenario (INR)": [
                    sc_res["gross_sales"],
                    sc_res["discounts"],
                    sc_res["realized_net_sales"],
                    sc_res["product_cost"],
                    sc_res["delivery_cost"],
                    sc_res["return_handling_cost"],
                    sc_res["contribution_profit"],
                ],
            }
        )
        comp_df["Difference (INR)"] = (
            comp_df["Hypothetical Scenario (INR)"] - comp_df["Historical Baseline (INR)"]
        )
        st.dataframe(
            comp_df.style.format(
                {
                    "Historical Baseline (INR)": "₹{:,.0f}",
                    "Hypothetical Scenario (INR)": "₹{:,.0f}",
                    "Difference (INR)": "{:+,.0f}",
                }
            ),
            use_container_width=True,
        )

        st.info(
            "**Model Assumptions & Limitations:** Historical patterns are associative, not "
            "guaranteed causal effects. Order volume (`Units`) is held constant when simulating "
            "price or discount changes (demand elasticity is not modeled). Price/discount and "
            "return-rate changes are evaluated jointly so realized revenue is only credited on "
            "expected non-returned orders without double-counting."
        )

    # ------------------------------------------------------------------
    # TAB 4: Goal-Seeking & Decision Support
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Goal-Seeking Solver")
        st.caption(
            "Specify a target Contribution Profit or Profit Margin and select which levers "
            "management is willing to adjust within operational bounds."
        )

        g1, g2 = st.columns(2)
        with g1:
            target_metric = st.selectbox(
                "Target Metric",
                ["Profit Margin (% of Realized Net Sales)", "Contribution Profit (INR)"],
            )
        with g2:
            if target_metric == "Profit Margin (% of Realized Net Sales)":
                default_target = round(kpis["profit_margin_realized_pct"] + 4.0, 1)
                target_val = st.number_input("Target Profit Margin (%)", value=default_target, step=0.5)
            else:
                default_target = round(kpis["contribution_profit"] * 1.25, -3)
                target_val = st.number_input(
                    "Target Contribution Profit (INR)", value=float(default_target), step=50000.0
                )

        enabled_levers = st.multiselect(
            "Allowed Decision Levers",
            options=list(DEFAULT_LEVER_SPECS.keys()),
            default=[
                "discount_pct_delta",
                "return_rate_rel_change_pct",
                "delivery_cost_rel_change_pct",
            ],
            format_func=lambda k: DEFAULT_LEVER_SPECS[k]["label"],
        )

        lever_bounds = {}
        if enabled_levers:
            st.markdown("**Intervention Bounds (Min / Max):**")
            b_cols = st.columns(min(len(enabled_levers), 3))
            for idx, k in enumerate(enabled_levers):
                spec = DEFAULT_LEVER_SPECS[k]
                with b_cols[idx % len(b_cols)]:
                    lo, hi = st.slider(
                        spec["label"],
                        min_value=float(spec["min"]),
                        max_value=float(spec["max"]),
                        value=(float(spec["min"]), float(spec["max"])),
                        step=float(spec["step"]),
                        key=f"gs_bound_{k}",
                    )
                    lever_bounds[k] = (lo, hi)

        if st.button("Find Feasible Plan", type="primary"):
            gs_res = solve_goal_seek(
                df_filt,
                target_metric=target_metric,
                target_value=float(target_val),
                enabled_levers=enabled_levers,
                lever_bounds=lever_bounds,
            )
            status = gs_res["status"]
            if status in ("achieved", "already_met"):
                st.success(gs_res["message"])
                rec_rows = [
                    {
                        "Decision Lever": DEFAULT_LEVER_SPECS[k]["label"],
                        "Recommended Change": f"{v:+.2f} {DEFAULT_LEVER_SPECS[k]['unit']}",
                    }
                    for k, v in gs_res["levers"].items()
                ]
                st.table(pd.DataFrame(rec_rows))
                sc = gs_res["result"]["scenario"]
                st.write(
                    f"**Projected Outcome (Hypothetical):** Contribution Profit = "
                    f"**{_fmt_inr(sc['contribution_profit'])}**, Realized Profit Margin = "
                    f"**{sc['profit_margin_realized_pct']:.2f}%**, Return Rate = "
                    f"**{sc['return_rate_pct']:.2f}%**."
                )
            elif status == "unattainable":
                st.error(gs_res["message"])
            else:
                st.warning(gs_res["message"])

        st.divider()
        st.subheader("Prioritized Lever Sensitivity (Single-Lever Impact)")
        st.caption(
            "Estimated standalone impact of a moderate improvement in each lever on the "
            "current filtered dataset (assuming constant order volume)."
        )
        sensitivity_tests = [
            ("Reduce Discount by 5 pp", {"discount_pct_delta": -5.0}),
            ("Reduce Return Rate by 25% (relative)", {"return_rate_rel_change_pct": -25.0}),
            ("Increase List Price by 5%", {"list_price_rel_change_pct": 5.0}),
            ("Reduce Unit Product Cost by 5%", {"unit_cost_rel_change_pct": -5.0}),
            ("Reduce Delivery Cost by 15%", {"delivery_cost_rel_change_pct": -15.0}),
            ("Reduce Return Handling Cost by 25%", {"return_handling_rel_change_pct": -25.0}),
        ]
        sens_rows = []
        for label, params in sensitivity_tests:
            r = simulate_scenario(df_filt, **params)
            sens_rows.append(
                {
                    "Intervention": label,
                    "Profit Gain (INR)": r["deltas"]["contribution_profit"],
                    "Margin Change (pp)": r["deltas"]["profit_margin_realized_pp"],
                    "New Profit (INR)": r["scenario"]["contribution_profit"],
                    "New Margin (%)": r["scenario"]["profit_margin_realized_pct"],
                }
            )
        sens_df = pd.DataFrame(sens_rows).sort_values("Profit Gain (INR)", ascending=False)
        st.dataframe(
            sens_df.style.format(
                {
                    "Profit Gain (INR)": "+₹{:,.0f}",
                    "Margin Change (pp)": "{:+.2f} pp",
                    "New Profit (INR)": "₹{:,.0f}",
                    "New Margin (%)": "{:.2f}%",
                }
            ),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
