# app.py

import streamlit as st
import pandas as pd
import joblib

from config import MODEL_PATH, ATTRACTIONS_CSV, WEATHER_CSV

@st.cache_data
def load_attractions():
    return pd.read_csv(ATTRACTIONS_CSV)

@st.cache_data
def load_weather():
    return pd.read_csv(WEATHER_CSV)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def get_weather_for_month(weather_df, month: int):
    row = weather_df[weather_df["month"] == month].iloc[0]
    return row["season"], row["avg_temp_c"], row["avg_precip_mm"]


def main():
    st.set_page_config(
        page_title="R2Tour - Real-Time Context-Aware Tourism Recommender",
        page_icon="🧭",
        layout="centered",
    )

    st.title("🧭 R2Tour (Base Version)")
    st.caption("Real-time context + tourist profile → top-5 attractions (no budget logic yet).")

    attractions_df = load_attractions()
    weather_df = load_weather()
    model = load_model()

    st.sidebar.header("User Profile")
    age_group = st.sidebar.selectbox(
        "Age Group",
        ["10s", "20s", "30s", "40s", "50s"],
        index=1,
    )
    sex = st.sidebar.radio("Sex", ["Male", "Female"], horizontal=True)
    companion = st.sidebar.selectbox(
        "Companion Type",
        ["Alone", "Friends", "Family", "Spouse", "Parents"],
    )
    tour_type = st.sidebar.selectbox(
        "Preferred Tour Type",
        ["Cultural", "Nature", "Shopping", "Leisure", "Adventure"],
    )

    st.sidebar.header("Context (Weather / Season)")
    month = st.sidebar.slider("Month of Visit", 1, 12, 8)
    season, avg_temp_c, avg_precip_mm = get_weather_for_month(weather_df, month)

    st.sidebar.write(f"**Season (auto from month):** {season}")
    st.sidebar.write(f"**Avg Temp (°C):** {avg_temp_c:.1f}")
    st.sidebar.write(f"**Avg Precip (mm):** {avg_precip_mm:.1f}")

    st.markdown("### Input Summary")
    st.write(
        f"- Age group: **{age_group}**  \n"
        f"- Sex: **{sex}**  \n"
        f"- Companion: **{companion}**  \n"
        f"- Tour type: **{tour_type}**  \n"
        f"- Season: **{season}**  \n"
        f"- Avg Temp: **{avg_temp_c:.1f} °C**  \n"
        f"- Avg Precip: **{avg_precip_mm:.1f} mm**"
    )

    if st.button("🔍 Get Recommendations"):
        # Build feature dataframe
        input_df = pd.DataFrame(
            [
                {
                    "age_group": age_group,
                    "sex": sex,
                    "companion": companion,
                    "tour_type": tour_type,
                    "season": season,
                    "avg_temp_c": avg_temp_c,
                    "avg_precip_mm": avg_precip_mm,
                }
            ]
        )

        # Predict probabilities for each attraction class
        clf = model  # pipeline
        proba = clf.predict_proba(input_df)[0]
        classes = clf.named_steps["model"].classes_

        # Top-5 indices
        top_k = 5
        top_indices = proba.argsort()[::-1][:top_k]
        top_attraction_ids = classes[top_indices]
        top_scores = proba[top_indices]

        st.subheader("Top-5 Recommended Attractions (Base R2Tour)")
        results = []
        for aid, score in zip(top_attraction_ids, top_scores):
            row = attractions_df[attractions_df["attraction_id"] == aid].iloc[0]
            results.append(
                {
                    "Attraction ID": aid,
                    "Name": row["name"],
                    "Category": row["category"],
                    "Region": row["city_region"],
                    "Model Confidence": f"{score:.3f}",
                }
            )

        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)

        st.info(
            "This is the **base R2Tour model** using context (season, weather) "
            "and tourist profile (age, sex, companion, tour type) to rank attractions.\n\n"
            "Later, you can extend this with **budget-aware re-ranking** and show "
            "side-by-side comparison."
        )


if __name__ == "__main__":
    main()
