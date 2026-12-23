# ==========================================
# IMPORT LIBRARIES
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MovieIQ | Film Success Analytics",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PROJECT PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data" / "Processed"
MODELS_DIR = BASE_DIR / "Models"
ASSETS_DIR = BASE_DIR / "Assets"


# ==========================================
# CHART THEME CONFIGURATION
# ==========================================

BACKGROUND_COLOR = "#0F172A"
PANEL_COLOR = "#1E293B"
TEXT_COLOR = "#F8FAFC"
SUCCESS_COLOR = "#22C55E"
FAILURE_COLOR = "#EF4444"
ACCENT_COLOR = "#38BDF8"

SUCCESS_PALETTE = {
    "Successful": SUCCESS_COLOR,
    "Unsuccessful": FAILURE_COLOR
}

sns.set_theme(style="darkgrid")

plt.rcParams.update({
    "figure.facecolor": BACKGROUND_COLOR,
    "axes.facecolor": PANEL_COLOR,
    "axes.edgecolor": "#475569",
    "axes.labelcolor": TEXT_COLOR,
    "axes.titlecolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "grid.color": "#475569",
    "grid.alpha": 0.3,
    "legend.facecolor": PANEL_COLOR,
    "legend.edgecolor": "#475569",
    "font.size": 10
})


# ==========================================
# DATA LOADING FUNCTIONS
# ==========================================

@st.cache_data
def load_datasets():

    movies_df = pd.read_csv(
        DATA_DIR / "movies_cleaned.csv"
    )

    genre_df = pd.read_csv(
        DATA_DIR / "movies_genre.csv"
    )

    statistical_results = pd.read_csv(
        DATA_DIR / "statistical_test_results.csv"
    )

    model_performance = pd.read_csv(
        DATA_DIR / "model_performance_comparison.csv",
        index_col=0
    )

    feature_importance = pd.read_csv(
        DATA_DIR / "feature_importance_original.csv",
        index_col=0
    )

    return (
        movies_df,
        genre_df,
        statistical_results,
        model_performance,
        feature_importance
    )


@st.cache_resource
def load_model():

    return joblib.load(
        MODELS_DIR / "random_forest_pipeline.joblib"
    )


@st.cache_data
def load_metadata():

    with open(
        MODELS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==========================================
# LOAD PROJECT RESOURCES
# ==========================================

try:

    (
        movies_df,
        genre_df,
        statistical_results,
        model_performance,
        feature_importance
    ) = load_datasets()

    model = load_model()
    metadata = load_metadata()

except Exception as error:

    st.error("Failed to load project resources.")
    st.exception(error)
    st.stop()


# ==========================================
# FILTER RESET FUNCTION
# ==========================================

def reset_filters():

    st.session_state["genre_filter"] = "All Genres"
    st.session_state["rating_filter"] = 0.0


# ==========================================
# KPI CALCULATION FUNCTION
# ==========================================

def calculate_kpis(data):

    total_movies = len(data)

    successful_movies = int(
        data["success"].sum()
    )

    unsuccessful_movies = (
        total_movies - successful_movies
    )

    success_rate = (
        successful_movies / total_movies * 100
        if total_movies > 0
        else None
    )

    return {
        "total_movies": total_movies,
        "successful_movies": successful_movies,
        "unsuccessful_movies": unsuccessful_movies,
        "success_rate": success_rate,
        "average_budget": data["budget"].mean(),
        "average_revenue": data["revenue"].mean(),
        "average_rating": data["vote_average"].mean(),
        "average_runtime": data["runtime"].mean()
    }


# ==========================================
# NUMBER FORMATTING FUNCTION
# ==========================================

def format_number(value):

    if pd.isna(value):
        return "N/A"

    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"

    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"

    if abs(value) >= 1_000:
        return f"{value / 1_000:.2f}K"

    return f"{value:,.2f}"


# ==========================================
# CHART DISPLAY FUNCTION
# ==========================================

def display_chart(fig):

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==========================================
# CHART 1: BUDGET VS REVENUE
# ==========================================

def plot_budget_revenue(data):

    plot_data = data.copy()

    plot_data["Budget_Millions"] = (
        plot_data["budget"] / 1_000_000
    )

    plot_data["Revenue_Millions"] = (
        plot_data["revenue"] / 1_000_000
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=plot_data,
        x="Budget_Millions",
        y="Revenue_Millions",
        hue="Success_Label",
        hue_order=[
            "Successful",
            "Unsuccessful"
        ],
        palette=SUCCESS_PALETTE,
        alpha=0.65,
        s=35,
        edgecolor=None,
        ax=ax
    )

    max_value = max(
        plot_data["Budget_Millions"].max(),
        plot_data["Revenue_Millions"].max()
    )

    ax.plot(
        [0, max_value],
        [0, max_value],
        linestyle="--",
        color="#FBBF24",
        linewidth=1.5,
        label="Break-even line"
    )

    ax.set_title("Budget vs Revenue")

    ax.set_xlabel("Budget (Millions)")
    ax.set_ylabel("Revenue (Millions)")

    ax.legend(title="Movie Outcome")

    return fig


# ==========================================
# CHART 2: GENRE DISTRIBUTION
# ==========================================

def plot_genre_distribution(data):

    genre_counts = (
        data["genre"]
        .value_counts()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.barh(
        genre_counts.index,
        genre_counts.values,
        color=ACCENT_COLOR
    )

    ax.bar_label(
        bars,
        padding=4,
        color=TEXT_COLOR
    )

    ax.set_xlim(
        0,
        genre_counts.max() * 1.18
    )

    ax.set_title("Movie Distribution by Genre")
    ax.set_xlabel("Number of Movies")
    ax.set_ylabel("Genre")

    return fig


# ==========================================
# CHART 3: GENRE SUCCESS RATE
# ==========================================

def plot_genre_success_rate(data):

    genre_summary = (
        data.groupby("genre")
        .agg(
            Total_Movies=("success", "size"),
            Successful_Movies=("success", "sum")
        )
    )

    genre_summary["Success_Rate"] = (
        genre_summary["Successful_Movies"]
        / genre_summary["Total_Movies"]
        * 100
    )

    genre_summary = genre_summary.sort_values(
        "Success_Rate"
    )

    overall_rate = data["success"].mean() * 100

    colors = [
        "#FBBF24"
        if genre == "Unknown"
        else SUCCESS_COLOR
        if rate >= overall_rate
        else FAILURE_COLOR

        for genre, rate in zip(
            genre_summary.index,
            genre_summary["Success_Rate"]
        )
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.barh(
        genre_summary.index,
        genre_summary["Success_Rate"],
        color=colors
    )

    ax.bar_label(
        bars,
        labels=[
            f"{rate:.2f}%"
            for rate in genre_summary["Success_Rate"]
        ],
        padding=4,
        color=TEXT_COLOR
    )

    ax.axvline(
        overall_rate,
        color="#FBBF24",
        linestyle="--",
        label=f"Filtered overall rate: {overall_rate:.2f}%"
    )

    ax.set_xlim(0, 115)

    ax.set_xticks(
        [0, 20, 40, 60, 80, 100]
    )

    ax.set_title("Success Rate by Genre")
    ax.set_xlabel("Success Rate (%)")
    ax.set_ylabel("Genre")

    ax.legend(fontsize=8)

    return fig, genre_summary


# ==========================================
# CHARTS 4, 5 AND 6: FEATURE BOXPLOTS
# ==========================================

def plot_feature_success(data, feature, label):

    fig, ax = plt.subplots(figsize=(6, 4.5))

    sns.boxplot(
        data=data,
        x="Success_Label",
        y=feature,
        hue="Success_Label",
        order=[
            "Unsuccessful",
            "Successful"
        ],
        palette=SUCCESS_PALETTE,
        legend=False,
        ax=ax
    )

    ax.set_title(f"{label} vs Movie Success")
    ax.set_xlabel("Movie Outcome")
    ax.set_ylabel(label)

    return fig


# ==========================================
# CHART 7: CORRELATION HEATMAP
# ==========================================

def plot_correlation_heatmap(data):

    numeric_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "success"
    ]

    correlation_matrix = (
        data[numeric_columns].corr()
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        mask=correlation_matrix.isna(),
        ax=ax
    )

    ax.set_title("Numerical Feature Correlation")

    ax.tick_params(
        axis="x",
        rotation=30
    )

    ax.tick_params(
        axis="y",
        rotation=0
    )

    return fig, correlation_matrix


# ==========================================
# SIDEBAR NAVIGATION AND FILTERS
# ==========================================

with st.sidebar:

    st.title("🎬 MovieIQ")

    st.caption("Film Success Analytics")

    st.divider()

    st.subheader("Navigation")

    selected_page = st.radio(
        "Select a section",
        [
            "🏠 Overview",
            "📊 Exploratory Analysis",
            "🧪 Statistical Tests",
            "🤖 Model Performance",
            "🎯 Predict Success"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("🎛️ Movie Filters")

    genre_options = ["All Genres"] + sorted(
        genre_df["genre"].dropna().unique().tolist()
    )

    selected_genre = st.selectbox(
        "Select Genre",
        options=genre_options,
        key="genre_filter"
    )

    minimum_rating = st.slider(
        "Minimum Vote Average",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.1,
        key="rating_filter"
    )

    st.button(
        "🔄 Reset Filters",
        on_click=reset_filters,
        width="stretch"
    )

    st.caption(
        "Filters apply to Overview and "
        "Exploratory Analysis."
    )

    st.divider()

    st.caption("About MovieIQ")

    st.write(
        "An interactive movie analytics "
        "and machine learning dashboard."
    )

    st.caption("MovieIQ v1.0")


# ==========================================
# APPLY MOVIE FILTERS
# ==========================================

filtered_df = genre_df.copy()

if selected_genre != "All Genres":

    filtered_df = filtered_df[
        filtered_df["genre"] == selected_genre
    ]

filtered_df = filtered_df[
    filtered_df["vote_average"] >= minimum_rating
].copy()

filtered_df["Success_Label"] = (
    filtered_df["success"].map({
        1: "Successful",
        0: "Unsuccessful"
    })
)


# ==========================================
# CALCULATE DYNAMIC KPIs
# ==========================================

kpis = calculate_kpis(filtered_df)


# ==========================================
# SIDEBAR FILTER SUMMARY
# ==========================================

with st.sidebar:

    st.divider()

    st.metric(
        "Matching Movies",
        f"{kpis['total_movies']:,}"
    )

    st.caption(
        f"Out of {len(movies_df):,} total movies"
    )


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("🎬 MovieIQ")

st.caption(
    "Predictive Analytics on Film Success"
)

st.divider()


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if selected_page == "🏠 Overview":

    st.header("🏠 Dashboard Overview")

    st.markdown(
        """
        Welcome to **MovieIQ**, an interactive
        analytics platform designed to explore
        movie performance and investigate the
        factors associated with film success.
        """
    )

    st.caption(
        f"Genre: {selected_genre} | "
        f"Minimum rating: {minimum_rating:.1f}"
    )

    st.subheader("📈 Key Performance Indicators")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🎬 Total Movies",
        f"{kpis['total_movies']:,}",
        border=True
    )

    col2.metric(
        "✅ Successful Movies",
        f"{kpis['successful_movies']:,}",
        border=True
    )

    col3.metric(
        "❌ Unsuccessful Movies",
        f"{kpis['unsuccessful_movies']:,}",
        border=True
    )

    success_rate_display = (
        f"{kpis['success_rate']:.2f}%"
        if kpis["success_rate"] is not None
        else "N/A"
    )

    col4.metric(
        "🎯 Success Rate",
        success_rate_display,
        border=True
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "💰 Average Budget",
        format_number(kpis["average_budget"]),
        border=True
    )

    col6.metric(
        "💵 Average Revenue",
        format_number(kpis["average_revenue"]),
        border=True
    )

    average_rating_display = (
        f"{kpis['average_rating']:.2f}/10"
        if not pd.isna(kpis["average_rating"])
        else "N/A"
    )

    col7.metric(
        "⭐ Average Rating",
        average_rating_display,
        border=True
    )

    average_runtime_display = (
        f"{kpis['average_runtime']:.2f} min"
        if not pd.isna(kpis["average_runtime"])
        else "N/A"
    )

    col8.metric(
        "⏱️ Average Runtime",
        average_runtime_display,
        border=True
    )

    st.caption(
        "Budget and revenue are displayed in "
        "the original dataset's monetary units."
    )

    st.divider()

    st.subheader("🎯 Movie Success Distribution")

    if filtered_df.empty:

        st.warning(
            "No movies match the selected filters. "
            "Try changing or resetting the filters."
        )

    else:

        success_rate = kpis["success_rate"]
        failure_rate = 100 - success_rate

        st.progress(
            success_rate / 100,
            text=f"Successful movies: {success_rate:.2f}%"
        )

        success_col, failure_col = st.columns(2)

        with success_col:

            st.success(
                f"Successful: "
                f"{kpis['successful_movies']:,} "
                f"({success_rate:.2f}%)"
            )

        with failure_col:

            st.error(
                f"Unsuccessful: "
                f"{kpis['unsuccessful_movies']:,} "
                f"({failure_rate:.2f}%)"
            )

    st.divider()

    st.subheader("📌 Project Objective")

    st.write(
        "Analyze movie characteristics and "
        "demonstrate movie success prediction "
        "using machine learning."
    )

    st.info(
        "A movie is classified as successful "
        "when its revenue exceeds its budget."
    )

    st.subheader("📋 Filtered Dataset Preview")

    if not filtered_df.empty:

        preview_columns = [
            "title",
            "genre",
            "budget",
            "revenue",
            "popularity",
            "runtime",
            "vote_average",
            "Success_Label"
        ]

        preview_df = filtered_df[
            preview_columns
        ].copy()

        preview_df = preview_df.rename(
            columns={
                "Success_Label": "Outcome"
            }
        )

        st.dataframe(
            preview_df.head(20),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            f"Showing {min(20, len(preview_df))} "
            f"of {len(preview_df):,} matching movies."
        )


# ==========================================
# PAGE 2: EXPLORATORY ANALYSIS
# ==========================================

elif selected_page == "📊 Exploratory Analysis":

    st.header("📊 Exploratory Data Analysis")

    st.write(
        "Explore financial performance, genre "
        "distribution and the relationships "
        "between movie characteristics and success."
    )

    st.caption(
        f"Genre: {selected_genre} | "
        f"Minimum rating: {minimum_rating:.1f}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Matching Movies",
        f"{len(filtered_df):,}",
        border=True
    )

    col2.metric(
        "Genres",
        filtered_df["genre"].nunique(),
        border=True
    )

    col3.metric(
        "Success Rate",
        (
            f"{kpis['success_rate']:.2f}%"
            if kpis["success_rate"] is not None
            else "N/A"
        ),
        border=True
    )

    if filtered_df.empty:

        st.warning(
            "No movies match the selected filters. "
            "Try changing or resetting the filters."
        )

    else:

        # Organize charts into tabs

        financial_tab, genre_tab, feature_tab, correlation_tab = (
            st.tabs([
                "💰 Financial Analysis",
                "🎭 Genre Analysis",
                "📦 Feature Analysis",
                "🔥 Correlation Analysis"
            ])
        )

        # ----------------------------------
        # TAB 1: FINANCIAL ANALYSIS
        # ----------------------------------

        with financial_tab:

            st.subheader("Budget vs Revenue")

            display_chart(
                plot_budget_revenue(filtered_df)
            )

            correlation = filtered_df[
                "budget"
            ].corr(
                filtered_df["revenue"]
            ) if len(filtered_df) >= 2 else np.nan

            if pd.notna(correlation):

                st.metric(
                    "Pearson Correlation",
                    f"{correlation:.4f}"
                )

            else:

                st.info(
                    "Correlation is undefined for "
                    "the selected observations."
                )

            st.caption(
                "Movies above the break-even line "
                "have revenue greater than budget. "
                "Movies on or below the line are "
                "classified as unsuccessful."
            )

            st.info(
                "Correlation does not establish "
                "causation or guarantee profitability."
            )

        # ----------------------------------
        # TAB 2: GENRE ANALYSIS
        # ----------------------------------

        with genre_tab:

            st.subheader("Genre Performance")

            genre_col1, genre_col2 = st.columns(2)

            with genre_col1:

                display_chart(
                    plot_genre_distribution(
                        filtered_df
                    )
                )

            with genre_col2:

                genre_fig, genre_summary = (
                    plot_genre_success_rate(
                        filtered_df
                    )
                )

                display_chart(genre_fig)

            st.caption(
                "Green indicates a success rate "
                "at or above the filtered overall "
                "rate. Red indicates below-average "
                "performance. Yellow represents "
                "the Unknown genre."
            )

            st.subheader("Genre Performance Summary")

            genre_table = (
                genre_summary
                .sort_values(
                    "Success_Rate",
                    ascending=False
                )
                .reset_index()
            )

            genre_table["Success_Rate"] = (
                genre_table["Success_Rate"]
                .map(lambda value: f"{value:.2f}%")
            )

            st.dataframe(
                genre_table,
                hide_index=True,
                width="stretch"
            )

            st.caption(
                "Small genre samples can produce "
                "unstable success-rate estimates."
            )

        # ----------------------------------
        # TAB 3: FEATURE ANALYSIS
        # ----------------------------------

        with feature_tab:

            st.subheader(
                "Movie Characteristics vs Success"
            )

            if filtered_df["success"].nunique() < 2:

                st.warning(
                    "Only one outcome class is "
                    "present in the filtered data. "
                    "A two-class comparison is "
                    "not possible."
                )

            feature_col1, feature_col2 = (
                st.columns(2)
            )

            with feature_col1:

                display_chart(
                    plot_feature_success(
                        filtered_df,
                        "popularity",
                        "Popularity"
                    )
                )

            with feature_col2:

                display_chart(
                    plot_feature_success(
                        filtered_df,
                        "runtime",
                        "Runtime (Minutes)"
                    )
                )

            display_chart(
                plot_feature_success(
                    filtered_df,
                    "vote_average",
                    "Vote Average"
                )
            )

            st.subheader("Feature Mean Comparison")

            feature_summary = (
                filtered_df.groupby("Success_Label")[
                    [
                        "popularity",
                        "runtime",
                        "vote_average"
                    ]
                ]
                .mean()
                .round(4)
            )

            st.dataframe(
                feature_summary,
                width="stretch"
            )

            st.caption(
                "Box plots display the median, "
                "quartiles, spread and potential "
                "outliers of each feature."
            )

        # ----------------------------------
        # TAB 4: CORRELATION ANALYSIS
        # ----------------------------------

        with correlation_tab:

            st.subheader("Correlation Heatmap")

            if len(filtered_df) < 2:

                st.warning(
                    "At least two observations "
                    "are required to calculate "
                    "correlations."
                )

            else:

                heatmap_fig, correlation_matrix = (
                    plot_correlation_heatmap(
                        filtered_df
                    )
                )

                display_chart(heatmap_fig)

                st.caption(
                    "Pearson correlation ranges "
                    "from -1 to +1. Blank cells "
                    "represent undefined correlations."
                )

                st.subheader(
                    "Correlation with Movie Success"
                )

                feature_correlations = (
                    correlation_matrix["success"]
                    .drop("success")
                    .rename("Correlation")
                    .to_frame()
                )

                feature_correlations[
                    "Absolute_Correlation"
                ] = feature_correlations[
                    "Correlation"
                ].abs()

                feature_correlations = (
                    feature_correlations
                    .sort_values(
                        "Absolute_Correlation",
                        ascending=False
                    )
                    .round(4)
                )

                st.dataframe(
                    feature_correlations,
                    width="stretch"
                )

                st.warning(
                    "Revenue is included for "
                    "exploratory analysis only. "
                    "It must not be used as a "
                    "prediction feature because "
                    "it directly determines the "
                    "target variable."
                )


# ==========================================
# PAGE 3: STATISTICAL TESTS
# ==========================================

elif selected_page == "🧪 Statistical Tests":

    st.header("🧪 Statistical Hypothesis Testing")

    st.write(
        "Investigate statistical relationships "
        "between movie characteristics and success."
    )

    st.info(
        "Statistical results are based on the "
        "original full dataset. Sidebar filters "
        "do not modify these results."
    )

    # --------------------------------------
    # LOAD STATISTICAL RESOURCES
    # --------------------------------------

    @st.cache_data
    def load_statistical_frequencies():

        observed = pd.read_csv(
            DATA_DIR / "genre_observed_frequencies.csv"
        )

        expected = pd.read_csv(
            DATA_DIR / "genre_expected_frequencies.csv"
        )

        return observed, expected

    try:

        observed_frequencies, expected_frequencies = (
            load_statistical_frequencies()
        )

    except Exception as error:

        st.error(
            "Unable to load statistical frequency tables."
        )

        st.exception(error)
        st.stop()

    # --------------------------------------
    # STATISTICAL KPI CARDS
    # --------------------------------------

    alpha = 0.05

    total_tests = len(statistical_results)

    significant_tests = int(
        (statistical_results["P_Value"] < alpha).sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Movies Analyzed",
        f"{len(movies_df):,}",
        border=True
    )

    col2.metric(
        "Significance Level",
        f"{alpha:.2f}",
        border=True
    )

    col3.metric(
        "Tests Performed",
        total_tests,
        border=True
    )

    col4.metric(
        "Significant Tests",
        significant_tests,
        border=True
    )

    st.divider()

    # --------------------------------------
    # STATISTICAL NAVIGATION TABS
    # --------------------------------------

    summary_tab, ttest_tab, chi_tab, interpretation_tab = (
        st.tabs([
            "📋 Test Summary",
            "📈 Welch's T-Test",
            "🎭 Chi-Square Test",
            "💡 Interpretation"
        ])
    )

    # --------------------------------------
    # TAB 1: STATISTICAL SUMMARY
    # --------------------------------------

    with summary_tab:

        st.subheader("Statistical Test Results")

        summary_columns = [
            "Test",
            "Feature",
            "Observations",
            "Test_Statistic",
            "P_Value",
            "Effect_Size_Metric",
            "Effect_Size",
            "Decision"
        ]

        st.dataframe(
            statistical_results[summary_columns],
            hide_index=True,
            width="stretch",
            column_config={
                "P_Value": st.column_config.NumberColumn(
                    "P-value",
                    format="%.6f"
                ),
                "Test_Statistic":
                    st.column_config.NumberColumn(
                        "Test Statistic",
                        format="%.6f"
                    ),
                "Effect_Size":
                    st.column_config.NumberColumn(
                        "Effect Size",
                        format="%.6f"
                    )
            }
        )

        st.subheader("P-value Comparison")

        plot_data = statistical_results.copy()

        colors = [
            SUCCESS_COLOR if p < alpha
            else FAILURE_COLOR
            for p in plot_data["P_Value"]
        ]

        fig, ax = plt.subplots(figsize=(10, 4))

        bars = ax.barh(
            plot_data["Test"],
            plot_data["P_Value"],
            color=colors
        )

        ax.bar_label(
            bars,
            labels=[
                f"{p:.6f}"
                for p in plot_data["P_Value"]
            ],
            padding=5,
            color=TEXT_COLOR
        )

        ax.axvline(
            alpha,
            color="#FBBF24",
            linestyle="--",
            linewidth=2,
            label="Significance threshold (0.05)"
        )

        ax.set_xlim(0, 1.15)

        ax.set_xticks(
            [0, 0.25, 0.50, 0.75, 1.00]
        )

        ax.set_xlabel("P-value")
        ax.set_ylabel("Statistical Test")
        ax.set_title("Statistical Significance Comparison")

        ax.invert_yaxis()

        ax.legend()

        display_chart(fig)

        st.caption(
            "Green indicates statistical significance "
            "at the nominal 5% threshold. Red indicates "
            "that the threshold was not met."
        )

    # --------------------------------------
    # TAB 2: WELCH'S T-TEST
    # --------------------------------------

    with ttest_tab:

        st.subheader(
            "Welch's Independent Two-Sample T-Test"
        )

        st.write(
            "This test investigates whether the "
            "mean popularity differs between "
            "successful and unsuccessful movies."
        )

        st.markdown(
            """
            **Null hypothesis (H₀):**

            The mean popularity of successful and
            unsuccessful movies is equal.

            **Alternative hypothesis (H₁):**

            The mean popularity of successful and
            unsuccessful movies is different.
            """
        )

        ttest_result = statistical_results.loc[
            statistical_results["Test"] == "Welch's T-Test"
        ].iloc[0]

        t_statistic = float(
            ttest_result["Test_Statistic"]
        )

        t_pvalue = float(
            ttest_result["P_Value"]
        )

        cohens_d = float(
            ttest_result["Effect_Size"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "T-Statistic",
            f"{t_statistic:.6f}",
            border=True
        )

        col2.metric(
            "P-value",
            f"{t_pvalue:.6f}",
            border=True
        )

        col3.metric(
            "Cohen's d",
            f"{cohens_d:.6f}",
            border=True
        )

        # Popularity comparison

        popularity_summary = (
            movies_df.groupby("success")["popularity"]
            .agg(["count", "mean", "std", "median"])
            .rename(index={
                0: "Unsuccessful",
                1: "Successful"
            })
            .rename(columns={
                "count": "Movies",
                "mean": "Mean Popularity",
                "std": "Standard Deviation",
                "median": "Median Popularity"
            })
        )

        st.subheader("Popularity Group Statistics")

        st.dataframe(
            popularity_summary.round(4),
            width="stretch"
        )

        successful_mean = movies_df.loc[
            movies_df["success"] == 1,
            "popularity"
        ].mean()

        unsuccessful_mean = movies_df.loc[
            movies_df["success"] == 0,
            "popularity"
        ].mean()

        mean_difference = (
            successful_mean - unsuccessful_mean
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Successful Mean",
            f"{successful_mean:.4f}"
        )

        col2.metric(
            "Unsuccessful Mean",
            f"{unsuccessful_mean:.4f}"
        )

        col3.metric(
            "Mean Difference",
            f"{mean_difference:.4f}"
        )

        # Full dataset popularity box plot

        ttest_plot_data = movies_df.copy()

        ttest_plot_data["Success_Label"] = (
            ttest_plot_data["success"].map({
                0: "Unsuccessful",
                1: "Successful"
            })
        )

        display_chart(
            plot_feature_success(
                ttest_plot_data,
                "popularity",
                "Popularity"
            )
        )

        st.subheader("Test Conclusion")

        if t_pvalue < alpha:

            st.success(
                "Reject the null hypothesis at "
                "the nominal 5% significance level."
            )

        else:

            st.info(
                "Fail to reject the null hypothesis."
            )

        st.warning(
            "Although the difference is statistically "
            "significant, Cohen's d indicates a very "
            "small practical effect. Popularity alone "
            "is not a strong predictor of movie success."
        )

        st.caption(
            "Popularity was selected after exploratory "
            "analysis. This result should therefore be "
            "treated as exploratory rather than independent "
            "confirmatory evidence."
        )

    # --------------------------------------
    # TAB 3: CHI-SQUARE TEST
    # --------------------------------------

    with chi_tab:

        st.subheader("Chi-Square Test of Independence")

        st.write(
            "This test investigates whether movie "
            "genre and success are statistically associated."
        )

        st.markdown(
            """
            **Null hypothesis (H₀):**

            Movie genre and success are independent.

            **Alternative hypothesis (H₁):**

            Movie genre and success are associated.
            """
        )

        chi_result = statistical_results.loc[
            statistical_results["Test"] == "Chi-Square Test"
        ].iloc[0]

        chi_statistic = float(
            chi_result["Test_Statistic"]
        )

        chi_pvalue = float(
            chi_result["P_Value"]
        )

        cramers_v = float(
            chi_result["Effect_Size"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Chi-Square Statistic",
            f"{chi_statistic:.6f}",
            border=True
        )

        col2.metric(
            "P-value",
            f"{chi_pvalue:.6f}",
            border=True
        )

        col3.metric(
            "Cramér's V",
            f"{cramers_v:.6f}",
            border=True
        )

        st.subheader("Observed Frequencies")

        st.dataframe(
            observed_frequencies,
            hide_index=True,
            width="stretch"
        )

        st.subheader("Expected Frequencies")

        st.dataframe(
            expected_frequencies.round(4),
            hide_index=True,
            width="stretch"
        )

        # Observed frequency visualization

        contingency = pd.crosstab(
            genre_df["genre"],
            genre_df["success"]
        ).reindex(
            columns=[0, 1],
            fill_value=0
        )

        contingency.columns = [
            "Unsuccessful",
            "Successful"
        ]

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            contingency,
            annot=True,
            fmt="d",
            cmap="Blues",
            linewidths=0.5,
            ax=ax
        )

        ax.set_title(
            "Observed Genre and Success Frequencies"
        )

        ax.set_xlabel("Movie Outcome")
        ax.set_ylabel("Genre")

        display_chart(fig)

        st.subheader("Test Conclusion")

        if chi_pvalue < alpha:

            st.success(
                "Reject the null hypothesis."
            )

        else:

            st.info(
                "Fail to reject the null hypothesis. "
                "There is insufficient evidence of an "
                "association between genre and success."
            )

        st.write(
            "Cramér's V indicates a negligible "
            "association between genre and success."
        )

        st.subheader(
            "Sensitivity Analysis — Excluding Unknown"
        )

        sensitivity_result = statistical_results.loc[
            statistical_results["Test"]
            == "Chi-Square Sensitivity Test"
        ].iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Movies Included",
            f"{int(sensitivity_result['Observations']):,}",
            border=True
        )

        col2.metric(
            "P-value",
            f"{sensitivity_result['P_Value']:.6f}",
            border=True
        )

        col3.metric(
            "Cramér's V",
            f"{sensitivity_result['Effect_Size']:.6f}",
            border=True
        )

        st.info(
            "Excluding the Unknown genre does not "
            "change the statistical conclusion."
        )

    # --------------------------------------
    # TAB 4: INTERPRETATION
    # --------------------------------------

    with interpretation_tab:

        st.subheader("Understanding Statistical Results")

        with st.expander(
            "What is a null hypothesis?",
            expanded=True
        ):

            st.write(
                "A null hypothesis represents a default "
                "assumption, such as no difference between "
                "groups or no association between variables."
            )

        with st.expander("What is a p-value?"):

            st.write(
                "A p-value is the probability, assuming "
                "the null hypothesis and test assumptions "
                "are true, of observing a test statistic "
                "at least as extreme as the one obtained."
            )

            st.warning(
                "A p-value is not the probability "
                "that the null hypothesis is true."
            )

        with st.expander("What is statistical significance?"):

            st.write(
                "When the p-value is below the selected "
                "significance level of 0.05, the null "
                "hypothesis is rejected."
            )

        with st.expander("What is effect size?"):

            st.write(
                "Effect size measures the magnitude "
                "of a difference or association."
            )

            st.write(
                "Cohen's d measures a standardized "
                "difference between group means."
            )

            st.write(
                "Cramér's V measures the strength "
                "of association between categorical variables."
            )

        st.divider()

        st.subheader("Key Statistical Findings")

        st.markdown(
            """
            - Popularity shows a nominally significant
              difference between success groups.

            - The practical effect of popularity is
              very small.

            - Genre does not demonstrate a statistically
              significant association with movie success.

            - Excluding the Unknown genre does not
              change the conclusion.

            - Statistical significance does not imply
              strong predictive performance or causation.
            """
        )

        st.warning(
            "These results depend on the dataset and "
            "statistical assumptions. Independence and "
            "external representativeness have not been "
            "independently established."
        )

# ==========================================
# PAGE 4: MODEL PERFORMANCE
# ==========================================

elif selected_page == "🤖 Model Performance":

    st.header("🤖 Machine Learning Performance")

    st.write(
        "Evaluate the Random Forest model against "
        "the majority-class baseline and investigate "
        "its predictive capabilities."
    )

    st.info(
        "Model evaluation is based on the original "
        "held-out testing dataset of 400 movies. "
        "Sidebar filters do not modify these results."
    )

    # --------------------------------------
    # LOAD MODEL EVALUATION RESOURCES
    # --------------------------------------

    @st.cache_data
    def load_evaluation_resources():

        filenames = {
            "predictions": "model_predictions.csv",
            "classification_report": "classification_report.csv",
            "transformed_importance": "feature_importance_transformed.csv",
            "tuning_results": "hyperparameter_tuning_results.csv",
            "overfitting": "overfitting_summary.csv",
            "misclassified": "misclassified_movies.csv",
            "error_rates": "classification_error_rates.csv",
            "minority_performance": "minority_class_performance.csv"
        }

        return {
            name: pd.read_csv(
                DATA_DIR / filename,
                index_col=0
            )
            for name, filename in filenames.items()
        }

    try:

        evaluation = load_evaluation_resources()

    except Exception as error:

        st.error("Unable to load model evaluation files.")
        st.exception(error)
        st.stop()

    # --------------------------------------
    # EXTRACT MODEL INFORMATION
    # --------------------------------------

    metrics = metadata["test_metrics"]

    dataset_summary = metadata["dataset_summary"]

    cv_information = metadata["cross_validation"]

    predictions = evaluation["predictions"]

    # --------------------------------------
    # MODEL KPI CARDS
    # --------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['Accuracy'] * 100:.2f}%",
        border=True
    )

    col2.metric(
        "Precision",
        f"{metrics['Precision'] * 100:.2f}%",
        border=True
    )

    col3.metric(
        "Recall",
        f"{metrics['Recall'] * 100:.2f}%",
        border=True
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "F1 Score",
        f"{metrics['F1_Score'] * 100:.2f}%",
        border=True
    )

    col5.metric(
        "Balanced Accuracy",
        f"{metrics['Balanced_Accuracy'] * 100:.2f}%",
        border=True
    )

    col6.metric(
        "ROC-AUC",
        f"{metrics['ROC_AUC'] * 100:.2f}%",
        border=True
    )

    st.caption(
        "Precision, recall and F1 score use "
        "Successful as the positive class."
    )

    st.warning(
        "High accuracy does not necessarily indicate "
        "a reliable model. Balanced accuracy is close "
        "to the 50% chance-level benchmark."
    )

    st.divider()

    # --------------------------------------
    # MODEL PERFORMANCE TABS
    # --------------------------------------

    (
        performance_tab,
        confusion_tab,
        importance_tab,
        tuning_tab,
        limitations_tab
    ) = st.tabs([
        "📊 Performance Overview",
        "🎯 Confusion Matrix",
        "🏆 Feature Importance",
        "⚙️ Hyperparameter Tuning",
        "⚠️ Model Limitations"
    ])

    # --------------------------------------
    # TAB 1: PERFORMANCE OVERVIEW
    # --------------------------------------

    with performance_tab:

        st.subheader("Model Information")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Movies",
            f"{dataset_summary['total_movies']:,}",
            border=True
        )

        col2.metric(
            "Training Movies",
            f"{dataset_summary['training_movies']:,}",
            border=True
        )

        col3.metric(
            "Testing Movies",
            f"{dataset_summary['testing_movies']:,}",
            border=True
        )

        st.write(
            "**Algorithm:**",
            metadata["model_name"]
        )

        st.write(
            "**Target variable:**",
            metadata["target_variable"]
        )

        st.write(
            "**Training-testing split:** 80:20"
        )

        st.write(
            "**Random state:**",
            metadata["random_state"]
        )

        st.subheader("Model Performance Comparison")

        st.dataframe(
            model_performance.round(4),
            width="stretch"
        )

        # Display selected evaluation metrics

        selected_metrics = [
            "Accuracy",
            "Balanced_Accuracy",
            "Macro_F1",
            "ROC_AUC"
        ]

        comparison = model_performance.loc[
            selected_metrics,
            [
                "Dummy Classifier",
                "Random Forest",
                "Tuned Random Forest"
            ]
        ] * 100

        comparison.index = [
            "Accuracy",
            "Balanced Accuracy",
            "Macro F1",
            "ROC-AUC"
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        comparison.plot(
            kind="bar",
            color=[
                "#64748B",
                ACCENT_COLOR,
                SUCCESS_COLOR
            ],
            width=0.75,
            ax=ax
        )

        ax.set_title("Model Performance Comparison")
        ax.set_ylabel("Score (%)")
        ax.set_xlabel("Evaluation Metric")
        ax.set_ylim(0, 110)

        ax.tick_params(
            axis="x",
            rotation=0
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.1f",
                padding=3,
                fontsize=8,
                color=TEXT_COLOR
            )

        ax.legend(fontsize=9)

        display_chart(fig)

        # ROC curve

        st.subheader("ROC Curve")

        roc_path = ASSETS_DIR / "roc_curve.png"

        if roc_path.exists():

            st.image(
                str(roc_path),
                width="stretch"
            )

        else:

            st.warning("Saved ROC curve is unavailable.")

        st.caption(
            "ROC-AUC measures how well the model "
            "ranks successful movies above "
            "unsuccessful movies."
        )

        st.subheader("Performance Interpretation")

        st.markdown(
            """
            - Random Forest achieves the same accuracy
              as the majority-class baseline.

            - Balanced accuracy is only slightly above
              the chance-level benchmark.

            - ROC-AUC indicates weak discrimination
              between the two outcome classes.

            - Hyperparameter tuning did not improve
              held-out model performance.
            """
        )

    # --------------------------------------
    # TAB 2: CONFUSION MATRIX
    # --------------------------------------

    with confusion_tab:

        st.subheader("Random Forest Confusion Matrix")

        actual = predictions["actual_success"]

        predicted = predictions["predicted_success"]

        tn = int(
            ((actual == 0) & (predicted == 0)).sum()
        )

        fp = int(
            ((actual == 0) & (predicted == 1)).sum()
        )

        fn = int(
            ((actual == 1) & (predicted == 0)).sum()
        )

        tp = int(
            ((actual == 1) & (predicted == 1)).sum()
        )

        confusion_matrix = np.array([
            [tn, fp],
            [fn, tp]
        ])

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "True Negatives",
            tn,
            border=True
        )

        col2.metric(
            "False Positives",
            fp,
            border=True
        )

        col3.metric(
            "False Negatives",
            fn,
            border=True
        )

        col4.metric(
            "True Positives",
            tp,
            border=True
        )

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[
                "Unsuccessful",
                "Successful"
            ],
            yticklabels=[
                "Unsuccessful",
                "Successful"
            ],
            linewidths=0.5,
            annot_kws={"size": 16},
            ax=ax
        )

        ax.set_title("Random Forest Confusion Matrix")
        ax.set_xlabel("Predicted Outcome")
        ax.set_ylabel("Actual Outcome")

        display_chart(fig)

        # Classification summary

        correct_predictions = tn + tp

        incorrect_predictions = fp + fn

        col1, col2 = st.columns(2)

        col1.metric(
            "Correct Predictions",
            correct_predictions,
            border=True
        )

        col2.metric(
            "Incorrect Predictions",
            incorrect_predictions,
            border=True
        )

        st.subheader("Classification Report")

        report = evaluation[
            "classification_report"
        ].copy()

        # Remove the accuracy row because its
        # support value is not a class count.

        report = report.drop(
            index="accuracy",
            errors="ignore"
        )

        st.dataframe(
            report.round(4),
            width="stretch"
        )

        st.subheader("Minority Class Performance")

        st.dataframe(
            evaluation[
                "minority_performance"
            ].round(4),
            width="stretch"
        )

        unsuccessful_recall = (
            tn / (tn + fp)
            if tn + fp > 0
            else 0
        )

        st.error(
            f"The model correctly identifies only "
            f"{tn} of {tn + fp} unsuccessful movies "
            f"({unsuccessful_recall * 100:.2f}% recall)."
        )

        st.subheader("Classification Error Rates")

        st.dataframe(
            evaluation["error_rates"].round(4),
            width="stretch"
        )

        # Misclassified movies

        st.subheader("Misclassified Movies")

        error_filter = st.selectbox(
            "Select prediction error type",
            [
                "All Errors",
                "False Positives",
                "False Negatives"
            ],
            key="model_error_filter"
        )

        errors = evaluation["misclassified"].copy()

        if error_filter == "False Positives":

            errors = errors[
                (errors["actual_success"] == 0)
                & (errors["predicted_success"] == 1)
            ]

        elif error_filter == "False Negatives":

            errors = errors[
                (errors["actual_success"] == 1)
                & (errors["predicted_success"] == 0)
            ]

        st.metric(
            "Matching Prediction Errors",
            len(errors)
        )

        st.dataframe(
            errors,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            label="Download Prediction Errors",
            data=errors.to_csv(index=False),
            file_name="movieiq_prediction_errors.csv",
            mime="text/csv"
        )

    # --------------------------------------
    # TAB 3: FEATURE IMPORTANCE
    # --------------------------------------

    with importance_tab:

        st.subheader("Original Feature Importance")

        st.write(
            "Feature importance describes how much "
            "each input contributes to impurity "
            "reduction across the Random Forest."
        )

        importance_data = (
            feature_importance
            .sort_values("Importance_Percentage")
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        bars = ax.barh(
            importance_data["Original_Feature"],
            importance_data["Importance_Percentage"],
            color=ACCENT_COLOR
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:.2f}%"
                for value in importance_data[
                    "Importance_Percentage"
                ]
            ],
            padding=5,
            color=TEXT_COLOR
        )

        ax.set_xlim(
            0,
            importance_data[
                "Importance_Percentage"
            ].max() * 1.25
        )

        ax.set_title("Random Forest Feature Importance")
        ax.set_xlabel("Importance (%)")
        ax.set_ylabel("Feature")

        display_chart(fig)

        st.subheader("Feature Importance Rankings")

        st.dataframe(
            feature_importance
            .sort_values("Rank")
            .round(4),
            hide_index=True,
            width="stretch"
        )

        st.subheader("Transformed Feature Importance")

        with st.expander(
            "View all 14 transformed features"
        ):

            st.dataframe(
                evaluation[
                    "transformed_importance"
                ].round(4),
                hide_index=True,
                width="stretch"
            )

        st.subheader("Comparison with EDA and Statistics")

        st.markdown(
            """
            - **Budget:** Highest model importance,
              but only marginally above popularity.

            - **Popularity:** Strongest observed
              linear relationship among popularity,
              runtime and vote average, although
              the relationship remains very weak.

            - **Vote average and runtime:** Receive
              substantial model importance despite
              weak marginal correlations.

            - **Genre:** Lowest aggregated importance,
              consistent with the chi-square findings.
            """
        )

        st.warning(
            "Impurity-based importance can favor "
            "continuous features. Importance does "
            "not establish causation or demonstrate "
            "strong standalone predictive ability."
        )

    # --------------------------------------
    # TAB 4: HYPERPARAMETER TUNING
    # --------------------------------------

    with tuning_tab:

        st.subheader("GridSearchCV Optimization")

        st.write(
            "Hyperparameter tuning was performed "
            "using stratified five-fold cross-validation "
            "on the training dataset."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Configurations",
            cv_information["configurations"],
            border=True
        )

        col2.metric(
            "CV Folds",
            cv_information["folds"],
            border=True
        )

        col3.metric(
            "Total CV Fits",
            cv_information["total_cv_fits"],
            border=True
        )

        st.subheader("Best Hyperparameters")

        parameter_table = pd.DataFrame([
            {
                "Parameter": name.replace(
                    "classifier__", ""
                ),
                "Selected Value": (
                    str(value)
                    if value is not None
                    else "None"
                )
            }
            for name, value in metadata[
                "best_hyperparameters"
            ].items()
        ])

        st.dataframe(
            parameter_table,
            hide_index=True,
            width="stretch"
        )

        st.subheader("Overfitting Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Training Balanced Accuracy",
            f"{cv_information['training_balanced_accuracy'] * 100:.2f}%",
            border=True
        )

        col2.metric(
            "Validation Balanced Accuracy",
            f"{cv_information['best_balanced_accuracy'] * 100:.2f}%",
            border=True
        )

        col3.metric(
            "Generalization Gap",
            f"{cv_information['generalization_gap'] * 100:.2f} pp",
            border=True
        )

        st.dataframe(
            evaluation["overfitting"].round(4),
            hide_index=True,
            width="stretch"
        )

        tuning_chart = (
            ASSETS_DIR /
            "hyperparameter_tuning_analysis.png"
        )

        if tuning_chart.exists():

            st.image(
                str(tuning_chart),
                width="stretch"
            )

        else:

            st.warning(
                "Saved tuning chart is unavailable."
            )

        st.caption(
            "The chart uses a narrow validation-score "
            "axis to distinguish small differences "
            "between configurations."
        )

        with st.expander(
            "View all hyperparameter configurations"
        ):

            st.dataframe(
                evaluation[
                    "tuning_results"
                ].round(4),
                hide_index=True,
                width="stretch"
            )

        st.warning(
            "The large difference between training "
            "and validation balanced accuracy indicates "
            "substantial overfitting."
        )

        st.info(
            "The selected hyperparameters match the "
            "original Random Forest configuration. "
            "Tuning produced no improvement."
        )

    # --------------------------------------
    # TAB 5: MODEL LIMITATIONS
    # --------------------------------------

    with limitations_tab:

        st.subheader("Documented Model Limitations")

        for limitation in metadata["limitations"]:

            st.markdown(f"- {limitation}")

        st.divider()

        st.subheader("Target Leakage Prevention")

        st.write(
            "Revenue was excluded from model inputs "
            "because it directly determines whether "
            "a movie is successful."
        )

        st.write(
            "Movie title was excluded because it "
            "acts primarily as an identifier in "
            "this dataset."
        )

        st.subheader("Input Features")

        st.dataframe(
            pd.DataFrame({
                "Feature": metadata["feature_columns"]
            }),
            hide_index=True,
            width="stretch"
        )

        st.subheader("Potential Future Improvements")

        st.markdown(
            """
            - Collect a larger and more representative
              movie dataset.

            - Include relevant pre-release features
              such as cast, director, marketing budget,
              release timing and competition.

            - Investigate class imbalance using
              training-only resampling or alternative
              classification algorithms.

            - Evaluate probability calibration.

            - Validate the model on an independent
              external dataset.

            - Use features available at the intended
              prediction time.
            """
        )

        st.subheader("Final Model Assessment")

        st.warning(
            "The model demonstrates a complete machine "
            "learning workflow but is not sufficiently "
            "reliable for real-world financial or "
            "film production decisions."
        )

        st.caption(
            "The held-out dataset was examined during "
            "model development. Independent external "
            "validation has not been performed."
        )

# ==========================================
# PAGE 5: PREDICT SUCCESS
# ==========================================

elif selected_page == "🎯 Predict Success":

    st.header("🎯 Movie Success Prediction")

    st.write(
        "Enter movie characteristics to generate "
        "a prediction using the trained Random "
        "Forest classification pipeline."
    )

    st.warning(
        "This model is intended for educational "
        "demonstration. It has limited predictive "
        "reliability and should not be used for "
        "real-world financial decisions."
    )

    st.caption(
        "Sidebar movie filters do not affect "
        "individual movie predictions."
    )

    # --------------------------------------
    # MODEL PERFORMANCE SUMMARY
    # --------------------------------------

    metrics = metadata["test_metrics"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Accuracy",
        f"{metrics['Accuracy'] * 100:.2f}%",
        border=True
    )

    col2.metric(
        "Balanced Accuracy",
        f"{metrics['Balanced_Accuracy'] * 100:.2f}%",
        border=True
    )

    col3.metric(
        "ROC-AUC",
        f"{metrics['ROC_AUC']:.4f}",
        border=True
    )

    st.divider()

    # --------------------------------------
    # PREDICTION INPUT FORM
    # --------------------------------------

    st.subheader("🎬 Enter Movie Details")

    with st.form("movie_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            budget = st.number_input(
                "Movie Budget",
                min_value=1,
                value=75000000,
                step=1000000,
                help=(
                    "Enter the budget in the same "
                    "monetary units as the dataset."
                )
            )

            popularity = st.slider(
                "Popularity Score",
                min_value=0.0,
                max_value=100.0,
                value=72.5,
                step=0.1
            )

        with col2:

            runtime = st.number_input(
                "Runtime (Minutes)",
                min_value=1,
                value=125,
                step=1
            )

            vote_average = st.slider(
                "Vote Average",
                min_value=0.0,
                max_value=10.0,
                value=7.8,
                step=0.1
            )

        genre = st.selectbox(
            "Movie Genre",
            options=metadata["genre_categories"]
        )

        st.caption(
            "Popularity and vote average may "
            "not be available before a movie "
            "is released."
        )

        submitted = st.form_submit_button(
            "🎯 Predict Movie Success",
            type="primary",
            width="stretch"
        )

    # --------------------------------------
    # GENERATE PREDICTION
    # --------------------------------------

    if submitted:

        input_data = pd.DataFrame({
            "budget": [budget],
            "popularity": [popularity],
            "runtime": [runtime],
            "vote_average": [vote_average],
            "genre": [genre]
        })

        # Maintain the original feature order

        input_data = input_data[
            metadata["feature_columns"]
        ]

        # ----------------------------------
        # CHECK INPUT RANGES
        # ----------------------------------

        numerical_features = metadata[
            "numerical_features"
        ]

        outside_range = []

        for feature in numerical_features:

            observed_min = movies_df[
                feature
            ].min()

            observed_max = movies_df[
                feature
            ].max()

            entered_value = input_data[
                feature
            ].iloc[0]

            if not (
                observed_min
                <= entered_value
                <= observed_max
            ):

                outside_range.append(feature)

        if outside_range:

            st.warning(
                "The following inputs are outside "
                "the observed dataset ranges: "
                + ", ".join(outside_range)
                + ". Predictions may be even "
                "less reliable for these inputs."
            )

        # ----------------------------------
        # MODEL INFERENCE
        # ----------------------------------

        try:

            with st.spinner(
                "Analyzing movie characteristics..."
            ):

                predicted_class = int(
                    model.predict(input_data)[0]
                )

                probabilities = model.predict_proba(
                    input_data
                )[0]

                probability_map = dict(
                    zip(
                        model.classes_,
                        probabilities
                    )
                )

                failure_probability = float(
                    probability_map[0]
                )

                success_probability = float(
                    probability_map[1]
                )

                predicted_outcome = metadata[
                    "class_labels"
                ][str(predicted_class)]

        except Exception as error:

            st.error(
                "Unable to generate the prediction."
            )

            st.exception(error)
            st.stop()

        st.divider()

        # ----------------------------------
        # DISPLAY PREDICTION RESULT
        # ----------------------------------

        st.subheader("📊 Prediction Result")

        if predicted_class == 1:

            st.success(
                "Predicted Outcome: Successful"
            )

        else:

            st.error(
                "Predicted Outcome: Unsuccessful"
            )

        col1, col2 = st.columns(2)

        col1.metric(
            "Success Probability",
            f"{success_probability * 100:.2f}%",
            border=True
        )

        col2.metric(
            "Failure Probability",
            f"{failure_probability * 100:.2f}%",
            border=True
        )

        st.progress(
            success_probability,
            text=(
                f"Estimated success probability: "
                f"{success_probability * 100:.2f}%"
            )
        )

        # ----------------------------------
        # PROBABILITY DONUT CHART
        # ----------------------------------

        fig, ax = plt.subplots(figsize=(6, 4))

        probability_values = [
            success_probability,
            failure_probability
        ]

        ax.pie(
            probability_values,
            labels=[
                "Successful",
                "Unsuccessful"
            ],
            colors=[
                SUCCESS_COLOR,
                FAILURE_COLOR
            ],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={
                "width": 0.35,
                "edgecolor": BACKGROUND_COLOR
            },
            textprops={
                "color": TEXT_COLOR
            }
        )

        ax.text(
            0,
            0,
            f"{success_probability * 100:.1f}%",
            ha="center",
            va="center",
            fontsize=22,
            fontweight="bold",
            color=TEXT_COLOR
        )

        ax.set_title(
            "Predicted Outcome Probabilities"
        )

        ax.set_aspect("equal")

        chart_col1, chart_col2, chart_col3 = (
            st.columns([1, 2, 1])
        )

        with chart_col2:

            display_chart(fig)

        # ----------------------------------
        # INPUT SUMMARY
        # ----------------------------------

        st.subheader("📋 Movie Input Summary")

        st.dataframe(
            input_data,
            hide_index=True,
            width="stretch"
        )

        # ----------------------------------
        # DOWNLOAD PREDICTION RESULT
        # ----------------------------------

        prediction_result = input_data.copy()

        prediction_result[
            "predicted_class"
        ] = predicted_class

        prediction_result[
            "predicted_outcome"
        ] = predicted_outcome

        prediction_result[
            "success_probability"
        ] = success_probability

        prediction_result[
            "failure_probability"
        ] = failure_probability

        st.download_button(
            label="📥 Download Prediction Result",
            data=prediction_result.to_csv(
                index=False
            ),
            file_name="movieiq_prediction_result.csv",
            mime="text/csv"
        )

        # ----------------------------------
        # PREDICTION INTERPRETATION
        # ----------------------------------

        st.subheader("💡 Understanding the Prediction")

        st.write(
            "The predicted outcome is generated "
            "from the Random Forest's aggregated "
            "class probability estimates."
        )

        st.info(
            "A successful prediction means the "
            "model predicts that revenue will "
            "exceed budget. It does not predict "
            "the actual revenue or profit amount."
        )

        st.warning(
            "The displayed probabilities are not "
            "calibrated. A predicted success "
            "probability of 73% does not guarantee "
            "a 73% real-world chance of success."
        )

        st.warning(
            "During testing, the model correctly "
            "identified only 1 of 77 unsuccessful "
            "movies. Treat successful predictions "
            "with particular caution."
        )

    # --------------------------------------
    # DATASET REFERENCE RANGES
    # --------------------------------------

    st.divider()

    with st.expander(
        "📚 View Dataset Reference Ranges"
    ):

        reference_ranges = movies_df[
            metadata["numerical_features"]
        ].agg([
            "min",
            "max",
            "mean",
            "median"
        ]).T

        reference_ranges.columns = [
            "Minimum",
            "Maximum",
            "Mean",
            "Median"
        ]

        st.dataframe(
            reference_ranges.round(4),
            width="stretch"
        )

        st.caption(
            "These values describe the observed "
            "dataset and are not universal limits "
            "for movie characteristics."
        )

    # --------------------------------------
    # HOW THE PREDICTION WORKS
    # --------------------------------------

    with st.expander(
        "🤖 How does the prediction work?"
    ):

        st.markdown(
            """
            1. The user enters five movie features.

            2. The inputs are converted into a
               Pandas DataFrame.

            3. The saved preprocessing pipeline
               transforms the genre into numerical
               one-hot encoded features.

            4. The Random Forest evaluates the
               transformed movie characteristics.

            5. Class probabilities are aggregated
               across the decision trees.

            6. The predicted class and probability
               estimates are displayed.
            """
        )


# ==========================================
# APPLICATION FOOTER
# ==========================================

st.divider()

st.caption(
    "MovieIQ | Predictive Analytics on Film Success "
    "| Labmentix Data Analyst Internship"
)