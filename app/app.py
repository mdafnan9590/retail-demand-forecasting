"""
Superstore Sales Dashboard + Sales Prediction
=============================================

RUN:
    streamlit run app.py
"""

# =========================================================
# IMPORTS
# =========================================================
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
import io
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Retail Demand Forecasting Dashboard",
    page_icon="🛒",
    layout="wide"
)

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    import os

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    csv_path = os.path.join(BASE_DIR, "..", "data", "train.csv")

    df = pd.read_csv(csv_path)

    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        dayfirst=True,
        errors="coerce"
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"],
        dayfirst=True,
        errors="coerce"
    )

    df["Order Month"] = df["Order Date"].dt.strftime("%Y-%m")

    df["Month"] = df["Order Date"].dt.month

    df["Day"] = df["Order Date"].dt.day

    return df


df_full = load_data()

# =========================================================
# SIDEBAR FILTERS
# =========================================================

with st.sidebar:

    st.title("🔍 Dashboard Filters")

    regions = st.multiselect(
        "Region",
        sorted(df_full["Region"].dropna().unique()),
        default=sorted(df_full["Region"].dropna().unique())
    )

    segments = st.multiselect(
        "Segment",
        sorted(df_full["Segment"].dropna().unique()),
        default=sorted(df_full["Segment"].dropna().unique())
    )

    categories = st.multiselect(
        "Category",
        sorted(df_full["Category"].dropna().unique()),
        default=sorted(df_full["Category"].dropna().unique())
    )

    ship_modes = st.multiselect(
        "Ship Mode",
        sorted(df_full["Ship Mode"].dropna().unique()),
        default=sorted(df_full["Ship Mode"].dropna().unique())
    )

# =========================================================
# APPLY FILTERS
# =========================================================

df = df_full[
    (df_full["Region"].isin(regions)) &
    (df_full["Segment"].isin(segments)) &
    (df_full["Category"].isin(categories)) &
    (df_full["Ship Mode"].isin(ship_modes))
]

# =========================================================
# TITLE
# =========================================================

st.title("🛒 Retail Demand Forecasting Dashboard")

st.markdown("""
Interactive dashboard for retail sales analysis and AI-based sales tier prediction.
""")

# =========================================================
# KPI METRICS
# =========================================================

total_sales = df["Sales"].sum()

total_orders = df["Order ID"].nunique()

avg_order = df.groupby("Order ID")["Sales"].sum().mean()

customers = df["Customer ID"].nunique()

c1, c2, c3, c4 = st.columns(4)

c1.metric("💰 Total Sales", f"${total_sales:,.0f}")

c2.metric("📦 Orders", f"{total_orders:,}")

c3.metric("🧾 Avg Order", f"${avg_order:,.2f}")

c4.metric("👤 Customers", f"{customers:,}")

st.divider()

# =========================================================
# MONTHLY SALES TREND
# =========================================================

st.subheader("📈 Monthly Sales Trend")

monthly = (
    df.groupby("Order Month")["Sales"]
    .sum()
    .reset_index()
)

fig_line = px.line(
    monthly,
    x="Order Month",
    y="Sales",
    markers=True,
    template="plotly_white"
)

st.plotly_chart(fig_line, use_container_width=True)

st.divider()

# =========================================================
# CATEGORY + REGION
# =========================================================

left, right = st.columns(2)

with left:

    st.subheader("🗂️ Sales by Category")

    cat_df = (
        df.groupby(["Category", "Sub-Category"])["Sales"]
        .sum()
        .reset_index()
    )

    fig_tree = px.treemap(
        cat_df,
        path=["Category", "Sub-Category"],
        values="Sales",
        color="Sales",
        template="plotly_white"
    )

    st.plotly_chart(fig_tree, use_container_width=True)

with right:

    st.subheader("🌍 Sales by Region & Segment")

    reg_df = (
        df.groupby(["Region", "Segment"])["Sales"]
        .sum()
        .reset_index()
    )

    fig_bar = px.bar(
        reg_df,
        x="Region",
        y="Sales",
        color="Segment",
        barmode="group",
        template="plotly_white"
    )

    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# =========================================================
# SHIP MODE DISTRIBUTION
# =========================================================

st.subheader("🚚 Sales Distribution by Ship Mode")

fig_box = px.box(
    df,
    x="Ship Mode",
    y="Sales",
    color="Ship Mode",
    points="outliers",
    template="plotly_white"
)

st.plotly_chart(fig_box, use_container_width=True)

st.divider()

# =========================================================
# TOP STATES
# =========================================================

st.subheader("🏆 Top 10 States by Sales")

top_states = (
    df.groupby("State")["Sales"]
    .sum()
    .reset_index()
    .nlargest(10, "Sales")
)

fig_states = px.bar(
    top_states.sort_values("Sales"),
    x="Sales",
    y="State",
    orientation="h",
    color="Sales",
    template="plotly_white"
)

st.plotly_chart(fig_states, use_container_width=True)

st.divider()

# =========================================================
# LOAD MODEL
# =========================================================

try:

    import os

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(BASE_DIR, "..", "models", "model.pkl")

    model = joblib.load(model_path)

except:

    model = None

# =========================================================
# SALES PREDICTION (BASED ON DASHBOARD FILTERS)
# =========================================================

st.header("🤖 Sales Tier Prediction")

st.markdown("""
Prediction is automatically generated using the current dashboard filters.
""")

if model is None:

    st.error("❌ model.pkl not found. Run train.py first.")

else:

    try:

        # =====================================================
        # USE FILTERED DATA
        # =====================================================

        filtered_df = df.copy()

        # =====================================================
        # CHECK EMPTY DATA
        # =====================================================

        if len(filtered_df) == 0:

            st.warning("⚠️ No data available for selected filters.")

        else:

            # =====================================================
            # CREATE ENCODINGS
            # =====================================================

            filtered_df["Ship_Mode_enc"] = (
                filtered_df["Ship Mode"]
                .astype("category")
                .cat.codes
            )

            filtered_df["Segment_enc"] = (
                filtered_df["Segment"]
                .astype("category")
                .cat.codes
            )

            filtered_df["Region_enc"] = (
                filtered_df["Region"]
                .astype("category")
                .cat.codes
            )

            filtered_df["Category_enc"] = (
                filtered_df["Category"]
                .astype("category")
                .cat.codes
            )

            filtered_df["Sub_Category_enc"] = (
                filtered_df["Sub-Category"]
                .astype("category")
                .cat.codes
            )

            # =====================================================
            # CREATE MODEL INPUT
            # =====================================================

            input_data = pd.DataFrame([{

                "Ship_Mode_enc":
                    int(filtered_df["Ship_Mode_enc"].mean()),

                "Segment_enc":
                    int(filtered_df["Segment_enc"].mean()),

                "Region_enc":
                    int(filtered_df["Region_enc"].mean()),

                "Category_enc":
                    int(filtered_df["Category_enc"].mean()),

                "Sub_Category_enc":
                    int(filtered_df["Sub_Category_enc"].mean()),

                "Month":
                    int(filtered_df["Month"].mean()),

                "Day":
                    int(filtered_df["Day"].mean())

            }])

            # =====================================================
            # PREDICT
            # =====================================================

            prediction = model.predict(input_data)[0]

            # =====================================================
            # SHOW ACTIVE FILTERS
            # =====================================================

            st.subheader("📌 Active Dashboard Filters")

            c1, c2, c3, c4 = st.columns(4)

            c1.info(f"🌍 Regions: {', '.join(regions)}")

            c2.info(f"👤 Segments: {', '.join(segments)}")

            c3.info(f"🛒 Categories: {', '.join(categories)}")

            c4.info(f"🚚 Ship Modes: {', '.join(ship_modes)}")

            # =====================================================
            # PREDICTION DISPLAY
            # =====================================================

            st.subheader("🎯 Predicted Sales Tier")

            if prediction == "High":

                st.success(f"✅ Predicted Sales Tier: {prediction}")

            elif prediction == "Medium":

                st.warning(f"⚠️ Predicted Sales Tier: {prediction}")

            else:

                st.error(f"❌ Predicted Sales Tier: {prediction}")

    except Exception as e:

        st.error(f"❌ Prediction Error: {e}")

st.divider()
# =========================================================
# FUTURE SALES FORECAST
# =========================================================

st.divider()

st.header("📈 Future Sales Forecast")

st.markdown("""
This section predicts future monthly sales trends using historical sales data.

The dashboard estimates whether future demand will be:

- Low
- Medium
- High
""")

# =========================================================
# PREPARE MONTHLY SALES DATA
# =========================================================

forecast_df = (
    df_full.groupby("Order Month")["Sales"]
    .sum()
    .reset_index()
)

forecast_df["Order Month"] = pd.to_datetime(
    forecast_df["Order Month"]
)

forecast_df = forecast_df.sort_values("Order Month")

# =========================================================
# CREATE FUTURE 12 MONTHS
# =========================================================

last_month = forecast_df["Order Month"].max()

future_months = pd.date_range(
    start=last_month,
    periods=13,
    freq="ME"
)[1:]

# =========================================================
# FORECASTING LOGIC
# =========================================================

recent_avg = forecast_df["Sales"].tail(12).mean()

growth_rate = 0.03

future_sales = []

for i in range(len(future_months)):

    predicted_value = recent_avg * ((1 + growth_rate) ** i)

    future_sales.append(round(predicted_value))

# =========================================================
# FUTURE DATAFRAME
# =========================================================

future_df = pd.DataFrame({
    "Order Month": future_months,
    "Predicted Sales": future_sales
})

# =========================================================
# SALES LEVEL CLASSIFICATION
# =========================================================

low_threshold = forecast_df["Sales"].quantile(0.33)

medium_threshold = forecast_df["Sales"].quantile(0.66)

sales_levels = []

for val in future_df["Predicted Sales"]:

    if val <= low_threshold:

        sales_levels.append("Low")

    elif val <= medium_threshold:

        sales_levels.append("Medium")

    else:

        sales_levels.append("High")

future_df["Sales Level"] = sales_levels

# =========================================================
# DISPLAY TABLE
# =========================================================

st.subheader("📋 Predicted Future Sales")

show_df = future_df.copy()

show_df["Order Month"] = (
    show_df["Order Month"]
    .dt.strftime("%Y-%m")
)

show_df["Predicted Sales"] = (
    show_df["Predicted Sales"]
    .astype(int)
)

st.dataframe(
    show_df,
    use_container_width=True
)

# =========================================================
# HISTORICAL + FORECAST CHART
# =========================================================

historical_chart = forecast_df.copy()

historical_chart.columns = [
    "Order Month",
    "Sales"
]

historical_chart["Type"] = "Historical"

future_chart = future_df.copy()

future_chart.columns = [
    "Order Month",
    "Sales",
    "Sales Level"
]

future_chart["Type"] = "Forecast"

combined_chart = pd.concat([
    historical_chart[[
        "Order Month",
        "Sales",
        "Type"
    ]],

    future_chart[[
        "Order Month",
        "Sales",
        "Type"
    ]]
])

# =========================================================
# FORECAST TREND GRAPH
# =========================================================

st.subheader("📊 Historical + Future Sales Trend")

fig_future = px.line(
    combined_chart,
    x="Order Month",
    y="Sales",
    color="Type",
    markers=True,
    template="plotly_white"
)

fig_future.update_layout(
    xaxis_title="Month",
    yaxis_title="Sales",
    hovermode="x unified"
)

st.plotly_chart(
    fig_future,
    use_container_width=True
)
# =========================================================
# =========================================================
# DOWNLOAD PDF REPORT
# =========================================================

st.divider()

st.header("📄 Download Full PDF Report")

# ---------------------------------------------------------
# CREATE REPORT DATA
# ---------------------------------------------------------

report_df = df[[
    "Order ID",
    "Order Date",
    "Region",
    "Segment",
    "Category",
    "Sub-Category",
    "Sales"
]].copy()
# ---------------------------------------------------------
# GENERATE PDF
# ---------------------------------------------------------

pdf_buffer = io.BytesIO()

pdf = SimpleDocTemplate(
    pdf_buffer,
    pagesize=letter
)

styles = getSampleStyleSheet()

elements = []

# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------

heading = Paragraph(
    "Retail Demand Forecasting Report",
    styles['Title']
)

elements.append(heading)

elements.append(Spacer(1, 12))

# ---------------------------------------------------------
# KPI SUMMARY
# ---------------------------------------------------------

summary_text = f"""
<b>Total Sales:</b> ${total_sales:,.0f}<br/>
<b>Total Orders:</b> {total_orders:,}<br/>
<b>Average Order Value:</b> ${avg_order:,.2f}<br/>
<b>Total Customers:</b> {customers:,}
"""

summary = Paragraph(summary_text, styles['BodyText'])

elements.append(summary)

elements.append(Spacer(1, 20))

# ---------------------------------------------------------
# TOP STATES TABLE
# ---------------------------------------------------------

pdf_table_data = [[
    "State",
    "Sales"
]]

for _, row in top_states.iterrows():

    pdf_table_data.append([
        row["State"],
        f"${row['Sales']:,.0f}"
    ])

pdf_table = Table(pdf_table_data)
pdf_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
    ('GRID', (0, 0), (-1, -1), 1, colors.black)
]))

elements.append(Paragraph(
    "Top 10 States by Sales",
    styles['Heading2']
))

elements.append(Spacer(1, 10))

elements.append(pdf_table)

elements.append(Spacer(1, 20))

# ---------------------------------------------------------
# FUTURE SALES FORECAST TABLE
# ---------------------------------------------------------

forecast_table_data = [[
    "Month",
    "Predicted Sales",
    "Sales Level"
]]

for _, row in show_df.iterrows():

    forecast_table_data.append([
        row["Order Month"],
        str(row["Predicted Sales"]),
        row["Sales Level"]
    ])

forecast_table = Table(forecast_table_data)

forecast_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
    ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey),
    ('GRID', (0, 0), (-1, -1), 1, colors.black)
]))

elements.append(Paragraph(
    "Future Sales Forecast",
    styles['Heading2']
))

elements.append(Spacer(1, 10))

elements.append(forecast_table)
# ---------------------------------------------------------
# BUILD PDF
# ---------------------------------------------------------

pdf.build(elements)

pdf_data = pdf_buffer.getvalue()

# ---------------------------------------------------------
# DOWNLOAD BUTTON
# ---------------------------------------------------------

st.download_button(
    label="⬇️ Download Full PDF Report",
    data=pdf_data,
    file_name="Retail_Demand_Report.pdf",
    mime="application/pdf"
)