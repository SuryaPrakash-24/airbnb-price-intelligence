import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, FunctionTransformer
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Airbnb Price Intelligence", layout="wide", page_icon="🏠"
)

CONFIG = {
    "dataset_path": "dataSP23.csv",
    "target_column": "price",
    "random_state": 77,
    "test_size": 0.20,
    "val_size": 0.20,
}


# ---------------------------------------------------------------------------
# Data + model pipeline (ported from rental_price_prediction_improved.ipynb)
# ---------------------------------------------------------------------------


@st.cache_data
def load_raw_data():
    df = pd.read_csv(Path(__file__).parent / CONFIG["dataset_path"])
    df = df.drop_duplicates().reset_index(drop=True)
    return df


@st.cache_data
def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    review_dt = pd.to_datetime(df["last_review"], errors="coerce")
    latest_review = review_dt.max()
    df["days_since_last_review"] = (latest_review - review_dt).dt.days
    df["days_since_last_review"] = df["days_since_last_review"].fillna(
        df["days_since_last_review"].median()
    )
    df["review_month"] = review_dt.dt.month.fillna(0).astype(int).astype(str)
    df["review_year"] = review_dt.dt.year.fillna(0).astype(int).astype(str)

    center_lat, center_lon = df["latitude"].median(), df["longitude"].median()
    df["distance_to_center"] = np.sqrt(
        (df["latitude"] - center_lat) ** 2 + (df["longitude"] - center_lon) ** 2
    )

    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    df["host_listing_bucket"] = pd.cut(
        df["calculated_host_listings_count"],
        bins=[-np.inf, 1, 3, 10, np.inf],
        labels=["1", "2-3", "4-10", "10+"],
    ).astype(str)

    df = df.drop(columns=["id", "name", "host_id", "host_name", "last_review"])

    if (raw_df[CONFIG["target_column"]] < 0).any():
        raise ValueError("Negative prices found")

    df[CONFIG["target_column"]] = np.log1p(df[CONFIG["target_column"]])
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def evaluate_regression_scales(y_true_log, y_pred_log) -> dict:
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return {
        "rmse_price": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae_price": float(mean_absolute_error(y_true, y_pred)),
        "medae_price": float(median_absolute_error(y_true, y_pred)),
        "r2_price": float(r2_score(y_true, y_pred)),
    }


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df.drop(columns=[CONFIG["target_column"]])
    y = df[CONFIG["target_column"]]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=CONFIG["test_size"], random_state=CONFIG["random_state"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=CONFIG["val_size"],
        random_state=CONFIG["random_state"],
    )

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "log_skewed",
                            FunctionTransformer(
                                lambda z: np.log1p(np.clip(z, a_min=0, a_max=None)),
                                feature_names_out="one-to-one",
                            ),
                        ),
                        ("scaler", RobustScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
    )

    # Use a single well-performing model (Gradient Boosting) for the dashboard
    # to keep load time fast; full model comparison lives in the notebook.
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.08,
        max_depth=3,
        random_state=CONFIG["random_state"],
    )
    pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train_val, y_train_val)

    y_test_pred = pipe.predict(X_test)
    test_eval = evaluate_regression_scales(y_test, y_test_pred)

    perm = permutation_importance(
        pipe,
        X_val,
        y_val,
        n_repeats=5,
        random_state=CONFIG["random_state"],
        scoring="neg_root_mean_squared_error",
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": pipe.feature_names_in_,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .head(15)
    )

    val_actual = np.expm1(y_val)
    val_pred_actual = np.expm1(pipe.predict(X_val))
    residuals_df = pd.DataFrame(
        {
            "actual": val_actual.values,
            "predicted": val_pred_actual,
            "residual": val_actual.values - val_pred_actual,
            "room_type": X_val["room_type"].values,
            "neighbourhood_group": X_val["neighbourhood_group"].values,
        }
    )

    return pipe, test_eval, perm_df, residuals_df, X.columns.tolist()


# ---------------------------------------------------------------------------
# Load + train
# ---------------------------------------------------------------------------

raw_df = load_raw_data()
df = engineer_features(raw_df)
model, test_eval, perm_df, residuals_df, feature_columns = train_model(df)

raw_df_clean = raw_df.copy()


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------

st.sidebar.title("🏠 Airbnb Price Intelligence")
st.sidebar.markdown("Filter the listing universe shown across all tabs.")

ng_options = ["All"] + sorted(
    raw_df_clean["neighbourhood_group"].dropna().unique().tolist()
)
selected_ng = st.sidebar.selectbox("Neighbourhood group", ng_options)

if selected_ng != "All":
    nbhd_pool = raw_df_clean.loc[
        raw_df_clean["neighbourhood_group"] == selected_ng, "neighbourhood"
    ]
else:
    nbhd_pool = raw_df_clean["neighbourhood"]
nbhd_options = ["All"] + sorted(nbhd_pool.dropna().unique().tolist())
selected_nbhd = st.sidebar.selectbox("Neighbourhood", nbhd_options)

room_options = ["All"] + sorted(raw_df_clean["room_type"].dropna().unique().tolist())
selected_room = st.sidebar.selectbox("Room type", room_options)

price_min, price_max = int(raw_df_clean["price"].min()), int(
    min(raw_df_clean["price"].max(), 1000)
)
selected_price_range = st.sidebar.slider(
    "Price range ($)", price_min, price_max, (price_min, price_max), step=10
)

min_nights = st.sidebar.slider("Max 'minimum nights' to include", 1, 30, 30)

host_bucket_options = ["All"] + sorted(df["host_listing_bucket"].unique().tolist())
selected_host_bucket = st.sidebar.selectbox("Host listing bucket", host_bucket_options)


def apply_filters(raw_data, eng_data):
    mask = pd.Series(True, index=raw_data.index)
    if selected_ng != "All":
        mask &= raw_data["neighbourhood_group"] == selected_ng
    if selected_nbhd != "All":
        mask &= raw_data["neighbourhood"] == selected_nbhd
    if selected_room != "All":
        mask &= raw_data["room_type"] == selected_room
    mask &= raw_data["price"].between(*selected_price_range)
    mask &= raw_data["minimum_nights"] <= min_nights
    if selected_host_bucket != "All":
        mask &= eng_data["host_listing_bucket"] == selected_host_bucket
    return raw_data[mask], eng_data[mask]


filtered_raw, filtered_eng = apply_filters(raw_df_clean, df)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Showing **{len(filtered_raw):,}** of {len(raw_df_clean):,} listings"
)
st.sidebar.caption("Model: Gradient Boosting Regressor (log-price target)")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_estimator, tab_performance, tab_drivers = st.tabs(
    [
        "📊 Market Overview",
        "💰 Price Estimator",
        "🎯 Model Performance",
        "🔍 Feature Drivers",
    ]
)

# --- Market Overview -------------------------------------------------------
with tab_overview:
    st.header("Market Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings (filtered)", f"{len(filtered_raw):,}")
    c2.metric("Median Price", f"${filtered_raw['price'].median():,.0f}")
    c3.metric("Mean Price", f"${filtered_raw['price'].mean():,.0f}")
    c4.metric("Median Min. Nights", f"{filtered_raw['minimum_nights'].median():,.0f}")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Listings Map")
        map_df = (
            filtered_raw.sample(min(3000, len(filtered_raw)), random_state=1)
            if len(filtered_raw) > 0
            else filtered_raw
        )
        if len(map_df) > 0:
            fig_map = px.scatter_mapbox(
                map_df,
                lat="latitude",
                lon="longitude",
                color="price",
                color_continuous_scale="Viridis",
                range_color=(price_min, min(price_max, 500)),
                hover_data=["neighbourhood", "room_type", "price"],
                zoom=9,
                height=450,
                opacity=0.6,
            )
            fig_map.update_layout(
                mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0)
            )
            st.plotly_chart(fig_map, width="stretch")
        else:
            st.info("No listings match the current filters.")

    with col_right:
        st.subheader("Price Distribution")
        if len(filtered_raw) > 0:
            fig_hist = px.histogram(
                filtered_raw, x="price", nbins=50, color_discrete_sequence=["#3182bd"]
            )
            fig_hist.update_layout(
                height=450, xaxis_title="Price ($)", yaxis_title="Count"
            )
            st.plotly_chart(fig_hist, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Price by Neighbourhood Group")
        if len(filtered_raw) > 0:
            fig_box1 = px.box(
                filtered_raw,
                x="neighbourhood_group",
                y="price",
                color="neighbourhood_group",
            )
            fig_box1.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_box1, width="stretch")

    with col_b:
        st.subheader("Price by Room Type")
        if len(filtered_raw) > 0:
            fig_box2 = px.box(filtered_raw, x="room_type", y="price", color="room_type")
            fig_box2.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_box2, width="stretch")

    st.subheader("Top Neighbourhoods by Median Price")
    if len(filtered_raw) > 0:
        top_nbhd = (
            filtered_raw.groupby("neighbourhood")["price"]
            .agg(median_price="median", listings="count")
            .query("listings >= 5")
            .sort_values("median_price", ascending=False)
            .head(10)
            .reset_index()
        )
        st.dataframe(top_nbhd, width="stretch", hide_index=True)


# --- Price Estimator ---------------------------------------------------------
with tab_estimator:
    st.header("Price Estimator")
    st.markdown("Enter listing attributes to get a model-based price estimate.")

    input_col, result_col = st.columns([2, 3])

    with input_col:
        est_ng = st.selectbox(
            "Neighbourhood group",
            sorted(raw_df_clean["neighbourhood_group"].unique()),
            key="est_ng",
        )
        nbhd_pool_est = raw_df_clean.loc[
            raw_df_clean["neighbourhood_group"] == est_ng, "neighbourhood"
        ]
        est_nbhd = st.selectbox(
            "Neighbourhood", sorted(nbhd_pool_est.unique()), key="est_nbhd"
        )
        est_room = st.selectbox(
            "Room type", sorted(raw_df_clean["room_type"].unique()), key="est_room"
        )

        default_lat = raw_df_clean.loc[
            raw_df_clean["neighbourhood"] == est_nbhd, "latitude"
        ].median()
        default_lon = raw_df_clean.loc[
            raw_df_clean["neighbourhood"] == est_nbhd, "longitude"
        ].median()
        est_lat = st.number_input("Latitude", value=float(default_lat), format="%.5f")
        est_lon = st.number_input("Longitude", value=float(default_lon), format="%.5f")

        est_min_nights = st.number_input(
            "Minimum nights", min_value=1, max_value=365, value=2
        )
        est_num_reviews = st.number_input(
            "Number of reviews", min_value=0, max_value=1000, value=10
        )
        est_reviews_per_month = st.number_input(
            "Reviews per month", min_value=0.0, max_value=30.0, value=1.0, step=0.1
        )
        est_availability = st.number_input(
            "Availability (days/365)", min_value=0, max_value=365, value=180
        )
        est_host_listings = st.number_input(
            "Host's total listings", min_value=1, max_value=500, value=1
        )
        est_last_review = st.date_input(
            "Last review date", value=pd.Timestamp("2019-06-01")
        )

        estimate_clicked = st.button("Estimate Price", type="primary", width="stretch")

    with result_col:
        if estimate_clicked:
            latest_review = pd.to_datetime(
                raw_df_clean["last_review"], errors="coerce"
            ).max()
            review_dt = pd.to_datetime(est_last_review)
            days_since = (latest_review - review_dt).days

            center_lat, center_lon = (
                raw_df_clean["latitude"].median(),
                raw_df_clean["longitude"].median(),
            )
            distance = np.sqrt(
                (est_lat - center_lat) ** 2 + (est_lon - center_lon) ** 2
            )

            if est_host_listings <= 1:
                bucket = "1"
            elif est_host_listings <= 3:
                bucket = "2-3"
            elif est_host_listings <= 10:
                bucket = "4-10"
            else:
                bucket = "10+"

            input_row = pd.DataFrame(
                [
                    {
                        "neighbourhood_group": est_ng,
                        "neighbourhood": est_nbhd,
                        "latitude": est_lat,
                        "longitude": est_lon,
                        "room_type": est_room,
                        "minimum_nights": est_min_nights,
                        "number_of_reviews": est_num_reviews,
                        "reviews_per_month": est_reviews_per_month,
                        "calculated_host_listings_count": est_host_listings,
                        "availability_365": est_availability,
                        "days_since_last_review": days_since,
                        "review_month": str(review_dt.month),
                        "review_year": str(review_dt.year),
                        "distance_to_center": distance,
                        "host_listing_bucket": bucket,
                    }
                ]
            )[feature_columns]

            pred_log = model.predict(input_row)[0]
            pred_price = np.expm1(pred_log)
            mae = test_eval["mae_price"]

            st.metric(
                "Estimated Price",
                f"${pred_price:,.0f}",
                help="Point estimate from the Gradient Boosting model",
            )
            st.caption(f"Typical model error (test MAE): ± ${mae:,.0f}")

            comp = raw_df_clean[
                (raw_df_clean["neighbourhood"] == est_nbhd)
                & (raw_df_clean["room_type"] == est_room)
            ]
            if len(comp) > 0:
                fig_comp = px.histogram(
                    comp, x="price", nbins=30, color_discrete_sequence=["#9ecae1"]
                )
                fig_comp.add_vline(
                    x=pred_price,
                    line_color="red",
                    line_dash="dash",
                    annotation_text="Estimate",
                )
                fig_comp.update_layout(
                    title=f"Comparable listings in {est_nbhd} ({est_room})",
                    xaxis_title="Price ($)",
                    yaxis_title="Count",
                    height=350,
                )
                st.plotly_chart(fig_comp, width="stretch")

                comp_median = comp["price"].median()
                st.write(
                    f"Median price for comparable listings: **${comp_median:,.0f}**"
                )
                diff_pct = (pred_price - comp_median) / comp_median * 100
                if diff_pct > 15:
                    st.warning(
                        f"Estimate is **{diff_pct:.0f}% above** the comparable median."
                    )
                elif diff_pct < -15:
                    st.warning(
                        f"Estimate is **{abs(diff_pct):.0f}% below** the comparable median."
                    )
                else:
                    st.success("Estimate is in line with comparable listings.")

                st.dataframe(
                    comp[
                        [
                            "name",
                            "room_type",
                            "price",
                            "minimum_nights",
                            "number_of_reviews",
                            "availability_365",
                        ]
                    ]
                    .sort_values("price")
                    .head(10),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info(
                    "No comparable listings found for this neighbourhood/room type combination."
                )
        else:
            st.info("Fill in the listing attributes and click **Estimate Price**.")


# --- Model Performance -------------------------------------------------------
with tab_performance:
    st.header("Model Performance (Test Set)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"${test_eval['rmse_price']:,.2f}")
    c2.metric("MAE", f"${test_eval['mae_price']:,.2f}")
    c3.metric("Median AE", f"${test_eval['medae_price']:,.2f}")
    c4.metric("R²", f"{test_eval['r2_price']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Actual vs Predicted (Validation)")
        fig_scatter = px.scatter(
            residuals_df.sample(min(2000, len(residuals_df)), random_state=1),
            x="actual",
            y="predicted",
            opacity=0.4,
            color_discrete_sequence=["#3182bd"],
        )
        max_val = residuals_df[["actual", "predicted"]].max().max()
        fig_scatter.add_trace(
            go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode="lines",
                line=dict(color="red", dash="dash"),
                name="Perfect prediction",
            )
        )
        fig_scatter.update_layout(
            height=400,
            xaxis_title="Actual price ($)",
            yaxis_title="Predicted price ($)",
        )
        st.plotly_chart(fig_scatter, width="stretch")

    with col2:
        st.subheader("Residual Distribution")
        fig_resid = px.histogram(
            residuals_df, x="residual", nbins=50, color_discrete_sequence=["#74c476"]
        )
        fig_resid.update_layout(
            height=400, xaxis_title="Actual - Predicted ($)", yaxis_title="Count"
        )
        st.plotly_chart(fig_resid, width="stretch")

    st.subheader("Residuals by Room Type")
    fig_resid_room = px.box(
        residuals_df, x="room_type", y="residual", color="room_type"
    )
    fig_resid_room.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_resid_room.update_layout(
        showlegend=False, height=380, yaxis_title="Residual ($)"
    )
    st.plotly_chart(fig_resid_room, width="stretch")

    st.subheader("Residuals by Neighbourhood Group")
    fig_resid_ng = px.box(
        residuals_df, x="neighbourhood_group", y="residual", color="neighbourhood_group"
    )
    fig_resid_ng.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_resid_ng.update_layout(showlegend=False, height=380, yaxis_title="Residual ($)")
    st.plotly_chart(fig_resid_ng, width="stretch")


# --- Feature Drivers -------------------------------------------------------
with tab_drivers:
    st.header("Feature Drivers")

    st.subheader("Permutation Importance (Top 15)")
    fig_perm = px.bar(
        perm_df.sort_values("importance_mean"),
        x="importance_mean",
        y="feature",
        error_x="importance_std",
        orientation="h",
        color_discrete_sequence=["#2ca25f"],
    )
    fig_perm.update_layout(
        height=500, xaxis_title="Importance (RMSE increase, log scale)", yaxis_title=""
    )
    st.plotly_chart(fig_perm, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distance to Center vs Price")
        sample = df.sample(min(3000, len(df)), random_state=1)
        fig_dist = px.scatter(
            sample,
            x="distance_to_center",
            y=np.expm1(sample["price"]),
            opacity=0.3,
            color_discrete_sequence=["#3182bd"],
            labels={"y": "price"},
        )
        fig_dist.update_layout(height=380, yaxis_title="Price ($)")
        st.plotly_chart(fig_dist, width="stretch")

    with col2:
        st.subheader("Average Price by Host Listing Bucket")
        bucket_price = (
            df.assign(price_actual=np.expm1(df["price"]))
            .groupby("host_listing_bucket")["price_actual"]
            .mean()
            .reindex(["1", "2-3", "4-10", "10+"])
            .reset_index()
        )
        fig_bucket = px.bar(
            bucket_price,
            x="host_listing_bucket",
            y="price_actual",
            color_discrete_sequence=["#fd8d3c"],
        )
        fig_bucket.update_layout(
            height=380, xaxis_title="Host listing bucket", yaxis_title="Avg price ($)"
        )
        st.plotly_chart(fig_bucket, width="stretch")

    st.subheader("Days Since Last Review vs Availability")
    sample2 = df.assign(price_actual=np.expm1(df["price"])).sample(
        min(3000, len(df)), random_state=1
    )
    fig_review = px.scatter(
        sample2,
        x="days_since_last_review",
        y="availability_365",
        color="price_actual",
        color_continuous_scale="Viridis",
        opacity=0.4,
        labels={"price_actual": "Price ($)"},
    )
    fig_review.update_layout(height=420)
    st.plotly_chart(fig_review, width="stretch")

    st.markdown("""
**Recommendations**
- Listings with very high `days_since_last_review` combined with high `availability_365` may be stale or underperforming
  and could benefit from a pricing/promotion review.
- Location (`distance_to_center`, `neighbourhood`) and `room_type` are typically the strongest price drivers; hosts in
  high-residual segments (see Model Performance tab) should treat estimates as directional and validate against
  local comparables.
- Hosts with very few listings (`host_listing_bucket = 1`) may benefit from professional photography/listing
  optimization to compete with multi-listing hosts.
""")
