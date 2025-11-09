import json
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from typing import Any, Dict
import streamlit as st
from st_aggrid import AgGrid, GridOptionsBuilder
from baselines.raw_sentiment import baseline_sentiment_json
from config import LLM_CONFIG, LLM_PROVIDER # Importer le nouveau sélecteur
from llm_interface.base_llm import BaseLLM # Importer la classe de base
from llm_interface import GeminiLLM
# from llm_interface.openai_llm import OpenAILLM # Importer la nouvelle classe
import pandas as pd
from analysis.sentiment import metamind_sentiment_json
from analysis.recommendation_text import recommendation_text_from_result


# --- Configuration and Model Loading ---

def ensure_api_key(config: Dict[str, Any]) -> None:
    api_key = config.get("api_key")
    if not api_key or api_key in {"your_api_key_here", "replace_me"}:
        raise ValueError(
            "Missing Gemini API key. Set the GEMINI_API_KEY environment variable or update config.py."
        )


@st.cache_resource
def load_llm() -> BaseLLM:  # <-- Le type de retour est la 'BaseLLM' générique
    """
    Charge et met en cache l'instance LLM appropriée (Gemini ou OpenAI)
    en fonction du paramètre LLM_PROVIDER dans config.py.
    """
    try:
        if LLM_PROVIDER == "gemini":
            st.caption("LLM Provider: Gemini")  # Info pour l'utilisateur
            return GeminiLLM(LLM_CONFIG)

        elif LLM_PROVIDER == "openai":
            st.caption("LLM Provider: OpenAI")  # Info pour l'utilisateur
            # Assurez-vous que le fichier 'llm_interface/openai_llm.py' existe
            return OpenAILLM(LLM_CONFIG)

        elif LLM_PROVIDER == "local":
            st.caption("LLM Provider: Local (Ollama)")  # Info pour l'utilisateur
            # Note: Le 'openai_llm.py' de votre ami semble gérer cela
            # car il est compatible avec l'API d'Ollama (via 'base_url')
            return OpenAILLM(LLM_CONFIG)

        else:
            raise ValueError(f"Invalid LLM_PROVIDER in config: {LLM_PROVIDER}")

    except ValueError as e:
        # ... (gestion des erreurs) ...
        st.stop()
    except ImportError as e:
        # ... (gestion des erreurs) ...
        st.stop()

@st.cache_data
def load_deep_dive_data(path: str) -> pd.DataFrame:
    """Loads the pre-computed JSONL data into a DataFrame."""
    try:
        # Read a line-by-line jsonl file
        with open(path, 'r') as f:
            data = [json.loads(line) for line in f]

        df = pd.DataFrame(data)

        # Check that the expected columns are present
        if "baseline_result" not in df.columns or "metamind_result" not in df.columns:
            st.error(f"Error: The file '{path}' is corrupt or incomplete.")
            st.stop()

        return df
    except FileNotFoundError:
        st.error(f"Error: 'Deep Dive' file ({path}) not found.")
        st.info("Please run the `python precompute_deepdive.py` script first.")
        st.stop()
    except json.JSONDecodeError:
        st.error(f"Error: Could not read file '{path}'. Is it a valid JSONL format?")
        st.stop()


@st.cache_data
def get_processed_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms the raw DataFrame into a "clean" table for analysis:
    one row per aspect, per review.
    """
    processed_rows = []

    # Helper function to get the main hypothesis type from a MetaMind result
    def get_metamind_top_hyp_type(metamind_res):
        try:
            hypotheses = metamind_res.get("domain_hypotheses", [])
            if hypotheses:
                top_hyp = sorted(hypotheses, key=lambda h: h.get('score', 0.0), reverse=True)[0]
                return top_hyp.get('type', 'Unknown')
        except Exception:
            pass
        return 'N/A'  # Fallback

    # Helper function to get Baseline keywords for a given aspect
    def get_baseline_keywords(baseline_res, aspect_name):
        keywords = []
        try:
            for asp in baseline_res.get("aspects", []):
                # Check if asp is a dict before calling .get()
                if isinstance(asp, dict):
                    # Check both 'name' and 'aspect' keys
                    asp_key = asp.get("name", asp.get("aspect"))
                    if asp_key and asp_key.lower() == aspect_name.lower():
                        evidence_words = str(asp.get("evidence", "")).split()
                        keywords.extend(evidence_words)
        except Exception:
            pass
        return keywords

    for _, row in df_raw.iterrows():
        metamind_res = row.get("metamind_result", {})
        baseline_res = row.get("baseline_result", {})

        review_top_hyp_type = get_metamind_top_hyp_type(metamind_res)
        metamind_aspects = metamind_res.get("aspects", [])

        if not metamind_aspects:
            continue

        for aspect in metamind_aspects:
            aspect_name = "Unknown"
            aspect_sentiment = "neutral"

            if isinstance(aspect, dict):
                # Normal case: it's a dictionary
                aspect_name = aspect.get("name", aspect.get("aspect", "Unknown")).strip().capitalize()
                aspect_sentiment = aspect.get("sentiment", "neutral")

            elif isinstance(aspect, str):
                # Bug case: it's just a string
                aspect_name = aspect.strip().capitalize()
                aspect_sentiment = "neutral"

            else:
                # It's something else (None, int, ...), skip it
                continue

            baseline_keywords = get_baseline_keywords(baseline_res, aspect_name)

            processed_rows.append({
                "review_text": row["review_text"],
                "aspect_name": aspect_name,
                "aspect_sentiment": aspect_sentiment,
                "review_top_hyp_type": review_top_hyp_type,  # The author's mental state
                "baseline_keywords": " ".join(baseline_keywords)  # Text for the word cloud
            })

    return pd.DataFrame(processed_rows)


@st.cache_data
def get_review_level_comparison_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms the raw DataFrame into a simple table for anomaly detection:
    one row per review, with just the top-level polarities.
    """
    comparison_rows = []
    for index, row in df_raw.iterrows():
        review_text = row.get("review_text")
        baseline_res = row.get("baseline_result", {})
        metamind_res = row.get("metamind_result", {})

        # Handle potential errors (like 'error' key or non-dict types)
        if not isinstance(baseline_res, dict) or not isinstance(metamind_res, dict):
            continue  # Skip rows that failed pre-computation

        # === CORE FIX: Convert to lowercase for case-insensitive comparison ===
        baseline_polarity = baseline_res.get("polarity", "N/A").lower()
        metamind_polarity = metamind_res.get("polarity", "N/A").lower()
        # =====================================================================

        comparison_rows.append({
            "Index": index,
            "Review": review_text,  # Changed from "Avis" to "Review"
            "Baseline Sentiment": baseline_polarity,
            "MetaMind Sentiment": metamind_polarity
        })
    return pd.DataFrame(comparison_rows)


# === NOUVELLE FONCTION KPI ===
def display_kpi_dashboard(df_comparison: pd.DataFrame, df_processed: pd.DataFrame):
    """
    Displays a top-level summary dashboard with key metrics.
    """
    st.header("Executive Summary")
    st.markdown("""
    This dashboard provides a high-level summary of the analysis, quantifying
    MetaMind's direct impact on data quality and surfacing the most critical
    customer insights at a glance.
    """)

    # Calculate KPIs
    total_reviews = len(df_comparison)

    # Recalculate anomalies based on the same logic as the detector section
    df_anomalies = df_comparison[
        df_comparison["Baseline Sentiment"] != df_comparison["MetaMind Sentiment"]
        ].copy()
    df_anomalies = df_anomalies[
        (df_anomalies["Baseline Sentiment"] != "n/a") &
        (df_anomalies["MetaMind Sentiment"] != "n/a")
        ]
    total_anomalies = len(df_anomalies)

    # --- THE KILLER METRIC: Correction Rate ---
    if total_reviews > 0:
        correction_rate = (total_anomalies / total_reviews) * 100
    else:
        correction_rate = 0

    # Get insights from processed data
    try:
        top_driver = df_processed['review_top_hyp_type'].value_counts().index[0]
    except IndexError:
        top_driver = "N/A"

    try:
        neg_aspects = df_processed[df_processed['aspect_sentiment'] == 'negative']
        top_pain_point = neg_aspects['aspect_name'].value_counts().nlargest(1).index[0]
    except IndexError:
        top_pain_point = "N/A"

    # Display KPIs in columns
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Reviews Analyzed", f"{total_reviews}")
    col2.metric("Baseline Errors Corrected", f"{total_anomalies}")
    col3.metric("Data Quality Lift (ROI)", f"{correction_rate:.1f}%")
    col4.metric("Top Customer Driver", top_driver)


# === FIN DE LA NOUVELLE FONCTION ===


def display_deep_dive_section(df_processed: pd.DataFrame):
    """
    Displays the complete "Deep Dive" section.
    """
    st.header("Deep Dive: Aspect-Based Analysis")
    st.markdown("""
    This section provides a deep dive into specific product aspects. The chart below shows the
    most common negative topics identified by MetaMind. You can select a topic
    to compare the simple keyword-based analysis (Baseline) with MetaMind's
    actionable psychological insight.
    """)

    # 1. Get the Top 5 NEGATIVE aspects
    neg_aspects = df_processed[df_processed['aspect_sentiment'] == 'negative']
    if neg_aspects.empty:
        st.info("No negative aspects found in the pre-computed data.")
        return

    top_5_neg_aspects = neg_aspects['aspect_name'].value_counts().nlargest(5)

    st.subheader("Top 5 Customer Pain Points (Negative Aspects)")
    st.bar_chart(top_5_neg_aspects)

    # 2. The selector
    selected_aspect = st.selectbox(
        "Select a pain point for a 'Deep Dive'",
        top_5_neg_aspects.index
    )

    if not selected_aspect:
        return

    # 3. Display the two columns
    st.subheader(f"Comparison: Baseline vs. MetaMind for '{selected_aspect}'")

    # Filter data for this aspect
    aspect_data = df_processed[df_processed['aspect_name'] == selected_aspect]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Baseline Analysis: Keyword Cloud**")
        st.markdown(f"_{len(aspect_data)} reviews mention this aspect._")

        all_keywords = " ".join(aspect_data['baseline_keywords'])

        if all_keywords.strip():
            try:
                wordcloud = WordCloud(width=400, height=300, background_color='white').generate(all_keywords)
                fig, ax = plt.subplots()
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Error generating word cloud: {e}")
                st.text(all_keywords[:500] + "...")
        else:
            st.info("No evidence keywords found by Baseline for this aspect.")

    with col2:
        st.markdown("**MetaMind Analysis: Mental States**")
        st.markdown(f"_{len(aspect_data)} reviews mention this aspect._")

        # This is the "magic": we count the mental states of the *people*
        # who talked about this aspect.
        mental_state_data = aspect_data['review_top_hyp_type'].value_counts()

        if not mental_state_data.empty:
            st.bar_chart(mental_state_data)
            st.markdown(f"""
            **MetaMind Insight:** When users talk about **"{selected_aspect}"**,
            their dominant mental state is most often **{mental_state_data.index[0]}**.
            """)
        else:
            st.info("No MetaMind hypothesis data found for this aspect.")


def display_anomaly_section(df_comparison: pd.DataFrame):
    """
    Displays the "Anomalies & Sarcasm Detector" section.
    """
    st.header("Anomaly & Sarcasm Detector")
    st.markdown("""
    This table shows all reviews where the Baseline and MetaMind analyses **disagreed**.
    This is the visual proof of ROI, showing where MetaMind corrects simple LLM errors
    (like misunderstood sarcasm) and prevents decisions based on flawed data.
    """)

    # Filter for disagreements
    df_anomalies = df_comparison[
        df_comparison["Baseline Sentiment"] != df_comparison["MetaMind Sentiment"]
        ].copy()

    # Filter out N/A values, as they are not "disagreements"
    df_anomalies = df_anomalies[
        (df_anomalies["Baseline Sentiment"] != "n/a") &
        (df_anomalies["MetaMind Sentiment"] != "n/a")
        ]

    if df_anomalies.empty:
        st.info("Good news? No anomalies or disagreements found between Baseline and MetaMind in this dataset.")
        return

    st.subheader(f"Analysis of {len(df_anomalies)} disagreements found:")

    # Configure AgGrid
    gb = GridOptionsBuilder.from_dataframe(df_anomalies)
    # Configure columns
    gb.configure_column("Index", flex=0.5, maxWidth=100)
    gb.configure_column("Review", flex=3, wrapText=True, autoHeight=True)
    gb.configure_column("Baseline Sentiment", flex=1, maxWidth=150)
    gb.configure_column("MetaMind Sentiment", flex=1, maxWidth=150)

    grid_options = gb.build()

    AgGrid(
        df_anomalies,
        gridOptions=grid_options,
        height=400,  # Set a fixed height
        width='100%',
        theme="streamlit",
        fit_columns_on_grid_load=True,
        allow_unsafe_jscode=True,
    )


# --- UI Components (for live analysis) ---

def display_review_selector(df: pd.DataFrame) -> dict:
    """Displays the AgGrid for selecting reviews."""
    st.subheader("Select a review to analyze live")
    gb = GridOptionsBuilder.from_dataframe(df)
    gb.configure_selection("single", use_checkbox=False)
    gb.configure_grid_options(domLayout='normal')
    grid_options = gb.build()

    grid_response = AgGrid(
        df,
        gridOptions=grid_options,
        height=250,
        width='100%',
        theme="streamlit",
        fit_columns_on_grid_load=True,
        allow_unsafe_jscode=True,
        reload_data=True
    )
    return grid_response


def display_analysis_results():
    """Displays the analysis results stored in st.session_state."""
    if "results" in st.session_state and st.session_state.results:
        baseline_result = st.session_state.results["baseline"]
        metamind_result = st.session_state.results["metamind"]
        recommendation_text = st.session_state.results["recommendation"]

        st.subheader("Live Analysis Results")

        left, right = st.columns(2)
        with left:
            st.subheader("Baseline Output")
            with st.container(border=True):
                st.json(baseline_result)
        with right:
            st.subheader("MetaMind Output")
            with st.container(border=True):
                st.json(metamind_result)

        # Highlight the recommendation
        st.subheader("Recommendation from MetaMind")
        st.info(recommendation_text)

        st.success("Analysis complete!")


# --- Main Application ---

def main():
    st.set_page_config(page_title="MetaMind Sentiment Demo", layout="wide")
    st.title("MetaMind Sentiment Demo")

    # Initialize session_state
    if "results" not in st.session_state:
        st.session_state.results = None
    if "last_selected_review" not in st.session_state:
        st.session_state.last_selected_review = None

    # 1. Load the LLM
    llm = load_llm()

    # 2. Load the "Deep Dive" data
    df_raw = load_deep_dive_data("data/clean/deep_dive_results.jsonl")

    # 3. Get the "clean" processed data
    df_processed = get_processed_data(df_raw)

    # 4. Get the comparison data
    df_comparison = get_review_level_comparison_data(df_raw)

    # === 5. NEW SECTION: KPI DASHBOARD ===
    display_kpi_dashboard(df_comparison, df_processed)

    # === 6. SECTION 1: "LIVE INDIVIDUAL ANALYSIS" ===
    # (C'est la section qui était "fermée" - le code était manquant)
    st.divider()
    st.header("Individual Analysis (Live Test)")
    st.markdown("""
    Select any review from the table below to run a real-time analysis.
    This demonstrates the end-to-end processing for a single query,
    comparing the raw Baseline output against the full MetaMind pipeline.
    """)

    # We need a simple DataFrame for AgGrid
    df_simple_reviews = pd.DataFrame(df_raw['review_text'])

    grid_response = display_review_selector(df_simple_reviews)

    selected_rows = grid_response.get("selected_rows")
    selected_review = None

    if selected_rows is not None and len(selected_rows) > 0:
        if isinstance(selected_rows, pd.DataFrame):
            selected_review = selected_rows.iloc[0]["review_text"]
        else:
            selected_review = selected_rows[0]["review_text"]

    if not selected_review:
        st.info("Please click on a review in the table above to select it.")
        st.session_state.results = None
        st.session_state.last_selected_review = None
        # NOTE: Nous ne mettons PAS 'return' ici, pour que le reste de la page se charge
    else:
        # Display the analysis section
        st.subheader("Run Live Analysis")
        st.markdown("**Selected Review:**")
        st.info(f"_{selected_review}_")

        # If the selected review changes, reset old results
        if selected_review != st.session_state.last_selected_review:
            st.session_state.results = None
            st.session_state.last_selected_review = selected_review

        if st.button("Analyze this review", type="primary"):
            context = []

            with st.spinner("Analysis (Baseline + MetaMind) in progress..."):
                try:
                    baseline_result = baseline_sentiment_json(llm, selected_review, context, max_retries=1)
                    metamind_result = metamind_sentiment_json(llm, selected_review, context)
                    recommendation_text = recommendation_text_from_result(metamind_result)

                    # Store results in session_state
                    st.session_state.results = {
                        "baseline": baseline_result,
                        "metamind": metamind_result,
                        "recommendation": recommendation_text
                    }
                except Exception as e:
                    st.error(f"An error occurred during analysis: {e}")
                    st.session_state.results = None

        # Display results (if they exist in session_state)
        if st.session_state.results:
            display_analysis_results()

    # === 7. SECTION 2: "WHAT DRIVES YOUR USERS" (Overview) ===
    # (C'est la 2ème section qui était "fermée")
    st.divider()
    st.header("What Drives Your Users? (Overview)")
    st.markdown("""
    This chart shows the distribution of dominant mental states
    (Theory of Mind) identified by MetaMind across *all* pre-analyzed reviews.
    This provides a high-level summary of the primary psychological drivers
    behind your customer feedback (e.g., are they driven by 'Emotion' or logical 'Belief'?).
    """)
    chart_data = df_processed['review_top_hyp_type'].value_counts()
    st.bar_chart(chart_data)

    # === 8. SECTION 3: "DEEP DIVE" ===
    st.divider()
    display_deep_dive_section(df_processed)

    # === 9. SECTION 4: "ANOMALY DETECTOR" ===
    st.divider()
    display_anomaly_section(df_comparison)


if __name__ == "__main__":
    main()