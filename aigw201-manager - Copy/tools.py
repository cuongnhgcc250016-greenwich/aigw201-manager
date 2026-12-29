import joblib
import pandas as pd


def create_tools(
    data_path: str = "data/cleaned_superstore.csv",
    model_path: str = "models/profitability_model.joblib",
) -> list:
    """Load dataset, ML model, and lookup variables inside a single scope,
    then return the list of tool functions for the Gemini API.
    """
    # Shared variables live inside create_tools() instead of as globals
    clean_df = pd.read_csv(data_path)
    profitability_model = joblib.load(model_path)

    # Matches the 99th-percentile Sales cap (Winsorization) applied in pipeline.py
    sales_cap = float(clean_df["Sales"].quantile(0.99))

    # Canonical case lookup maps so lowercase LLM arguments still match cleanly
    valid_regions = {v.lower(): v for v in clean_df["Region"].unique()}
    valid_categories = {v.lower(): v for v in clean_df["Category"].unique()}
    valid_sub_categories = {v.lower(): v for v in clean_df["Sub-Category"].unique()}
    valid_segments = {v.lower(): v for v in clean_df["Segment"].unique()}
    valid_ship_modes = {v.lower(): v for v in clean_df["Ship Mode"].unique()}

    def analyze_sales_data(
        region: str = "All",
        category: str = "All",
        sub_category: str = "All",
        segment: str = "All",
        month: int = 0,
        year: int = 0,
    ) -> dict:
        """Analyze historical Superstore order data (2011-2014) and return summary KPIs.

        Use this tool when the manager asks about historical sales, total profit,
        profit margins, average discounts, loss-making orders, or top/worst sub-categories.

        Args:
            region: 'Central', 'East', 'South', 'West', or 'All'.
            category: 'Furniture', 'Office Supplies', 'Technology', or 'All'.
            sub_category: Specific sub-category (e.g., 'Phones', 'Chairs', 'Binders',
                'Tables', 'Bookcases', 'Copiers', 'Machines', 'Paper'), or 'All'.
            segment: 'Consumer', 'Corporate', 'Home Office', or 'All'.
            month: Month number 1-12, or 0 for all months.
            year: Year (2011, 2012, 2013, or 2014), or 0 for all years.

        Returns:
            Dictionary with order line count, total/average sales, total profit,
            profit margin %, average discount %, loss order stats, and top/lowest sub-categories.
        """
        print(
            f"[TOOL CALLED] analyze_sales_data(region={region}, category={category}, "
            f"sub_category={sub_category}, segment={segment}, month={month}, year={year})"
        )
        filtered = clean_df.copy()

        if region.lower() != "all":
            filtered = filtered[filtered["Region"].str.lower() == region.lower()]
        if category.lower() != "all":
            filtered = filtered[filtered["Category"].str.lower() == category.lower()]
        if sub_category.lower() != "all":
            filtered = filtered[filtered["Sub-Category"].str.lower() == sub_category.lower()]
        if segment.lower() != "all":
            filtered = filtered[filtered["Segment"].str.lower() == segment.lower()]
        if 1 <= month <= 12:
            filtered = filtered[filtered["OrderMonth"] == month]
        if year > 0:
            filtered = filtered[filtered["OrderYear"] == year]

        if filtered.empty:
            return {"error": "No matching records found for those filters."}

        total_sales = float(filtered["Sales"].sum())
        total_profit = float(filtered["Profit"].sum())
        profit_margin = (total_profit / total_sales * 100) if total_sales else 0.0
        loss_orders = int((filtered["Profit"] <= 0).sum())
        top_sub = filtered.groupby("Sub-Category")["Sales"].sum().idxmax()
        worst_sub = filtered.groupby("Sub-Category")["Profit"].sum().idxmin()

        return {
            "filters_applied": {
                "region": region,
                "category": category,
                "sub_category": sub_category,
                "segment": segment,
                "month": month,
                "year": year,
            },
            "order_line_count": int(len(filtered)),
            "total_sales": round(total_sales, 2),
            "average_sales": round(float(filtered["Sales"].mean()), 2),
            "total_profit": round(total_profit, 2),
            "profit_margin_pct": round(profit_margin, 2),
            "average_discount_pct": round(float(filtered["Discount"].mean() * 100), 2),
            "loss_order_count": loss_orders,
            "loss_order_pct": round(loss_orders / len(filtered) * 100, 2),
            "top_sub_category_by_sales": str(top_sub),
            "lowest_profit_sub_category": str(worst_sub),
        }

    def predict_profitability(
        sales: float,
        quantity: int,
        discount: float,
        region: str,
        category: str,
        sub_category: str,
        segment: str = "Consumer",
        ship_mode: str = "Standard Class",
        ship_days: int = 4,
        order_month: int = 1,
    ) -> dict:
        """Predict whether a planned order will be Profitable or result in a Loss.

        Use this tool when the manager asks to predict, assess, or check if an order
        or discount level will be profitable or lose money.

        Args:
            sales: Total dollar sales value for the order line (not per-unit price).
            quantity: Number of units ordered (positive integer, typically 1-14).
            discount: Discount rate as a decimal between 0.0 and 1.0 (e.g., 0.2 for 20%).
            region: One of 'Central', 'East', 'South', 'West'.
            category: One of 'Furniture', 'Office Supplies', 'Technology'.
            sub_category: One of 'Accessories', 'Appliances', 'Art', 'Binders',
                'Bookcases', 'Chairs', 'Copiers', 'Envelopes', 'Fasteners',
                'Furnishings', 'Labels', 'Machines', 'Paper', 'Phones',
                'Storage', 'Supplies', 'Tables'.
            segment: One of 'Consumer', 'Corporate', 'Home Office'. Defaults to 'Consumer'.
            ship_mode: One of 'First Class', 'Same Day', 'Second Class', 'Standard Class'.
                Defaults to 'Standard Class'.
            ship_days: Days between order and shipping (0-7). Defaults to 4 (dataset median).
            order_month: Month number (1-12). Defaults to 1.

        Returns:
            Dictionary with prediction ('Profitable' or 'Loss'), class probabilities (%),
            inputs used, and any validation warnings.
        """
        print(
            f"[TOOL CALLED] predict_profitability(sales={sales}, quantity={quantity}, "
            f"discount={discount}, region={region}, category={category}, sub_category={sub_category})"
        )

        if quantity <= 0:
            return {"error": "quantity must be a positive integer."}
        if sales < 0:
            return {"error": "sales cannot be negative."}
        if not (0.0 <= discount <= 1.0):
            return {"error": "discount must be a decimal between 0.0 and 1.0 (e.g., 0.2 for 20%)."}
        if not (1 <= order_month <= 12):
            return {"error": "order_month must be between 1 and 12."}

        region_val = valid_regions.get(region.lower(), region)
        cat_val = valid_categories.get(category.lower(), category)
        sub_val = valid_sub_categories.get(sub_category.lower(), sub_category)
        seg_val = valid_segments.get(segment.lower(), segment)
        ship_val = valid_ship_modes.get(ship_mode.lower(), ship_mode)

        warnings = []
        if region.lower() not in valid_regions:
            warnings.append(f"Unknown region '{region}'. Valid: {sorted(valid_regions.values())}")
        if category.lower() not in valid_categories:
            warnings.append(f"Unknown category '{category}'. Valid: {sorted(valid_categories.values())}")
        if sub_category.lower() not in valid_sub_categories:
            warnings.append(f"Unknown sub_category '{sub_category}'. Valid: {sorted(valid_sub_categories.values())}")
        if segment.lower() not in valid_segments:
            warnings.append(f"Unknown segment '{segment}'. Valid: {sorted(valid_segments.values())}")
        if ship_mode.lower() not in valid_ship_modes:
            warnings.append(f"Unknown ship_mode '{ship_mode}'. Valid: {sorted(valid_ship_modes.values())}")

        capped_sales = min(float(sales), sales_cap)
        if sales > sales_cap:
            warnings.append(f"sales was capped at ${sales_cap:.2f} (99th-percentile training cap).")

        unit_price = capped_sales / quantity
        ship_days_clamped = max(0, int(ship_days))

        input_df = pd.DataFrame([{
            "Sales": capped_sales,
            "Quantity": int(quantity),
            "Discount": float(discount),
            "ShipDays": ship_days_clamped,
            "OrderMonth": int(order_month),
            "UnitPrice": unit_price,
            "Region": region_val,
            "Category": cat_val,
            "Sub-Category": sub_val,
            "Segment": seg_val,
            "Ship Mode": ship_val,
        }])

        pred_class = int(profitability_model.predict(input_df)[0])
        proba = profitability_model.predict_proba(input_df)[0]
        classes = list(profitability_model.classes_)
        prob_loss = float(proba[classes.index(0)])
        prob_profit = float(proba[classes.index(1)])

        result = {
            "prediction": "Profitable" if pred_class == 1 else "Loss",
            "is_profitable": bool(pred_class == 1),
            "probability_profitable_pct": round(prob_profit * 100, 1),
            "probability_loss_pct": round(prob_loss * 100, 1),
            "inputs_used": {
                **input_df.to_dict(orient="records")[0],
                "Sales": round(capped_sales, 2),
                "UnitPrice": round(unit_price, 2),
            },
        }
        if warnings:
            result["warnings"] = warnings
        return result

    return [analyze_sales_data, predict_profitability]