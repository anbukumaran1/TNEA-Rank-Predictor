from pathlib import Path

import streamlit as st

from tnea_utils import (
    DEFAULT_MODELS,
    OllamaError,
    ask_ollama,
    build_context,
    build_prompt,
    filter_cutoff_matches,
    load_cutoff_data,
    summarize_matches,
)


st.set_page_config(
    page_title="TNEA Rank Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .hero {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 55%, #06b6d4 100%);
            color: white;
            padding: 1.5rem 1.8rem;
            border-radius: 1rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.18);
        }
        .hero h1 {
            margin: 0;
            font-size: 2rem;
        }
        .hero p {
            margin: 0.35rem 0 0 0;
            opacity: 0.92;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    st.markdown(
        '<div class="hero"><h1>TNEA Rank Predictor</h1><p>Find matching colleges, compare branches, and ask a local Ollama counselor for guidance.</p></div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Filters")
        default_csv = Path(__file__).resolve().parent / "Cutoff_1_processed.csv"
        csv_path = st.text_input("Dataset path", value=str(default_csv))
        category = st.selectbox("Category", ["OC", "BC", "BCM", "MBC", "SC", "SCA"])
        cutoff_value = st.number_input(
            "Cutoff value",
            min_value=0.0,
            max_value=200.0,
            step=0.5,
            value=150.0,
        )
        model_choice = st.selectbox("Ollama model", DEFAULT_MODELS, index=0)
        max_results = st.slider("Rows to show", min_value=5, max_value=100, value=20, step=5)

    try:
        df = load_cutoff_data(csv_path)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    filtered = filter_cutoff_matches(df, category, cutoff_value)
    summary = summarize_matches(filtered)

    st.markdown("### Overview")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Matching rows", summary["matches"])
    metric_cols[1].metric("Unique colleges", summary["colleges"])
    metric_cols[2].metric("Unique branches", summary["branches"])

    st.markdown("### Matching Colleges & Branches")
    if filtered.empty:
        st.info("No matches found for the selected cutoff. Try a higher cutoff or another category.")
    else:
        display_df = filtered.loc[:, ["college_code", "college_name", "branch_name", category]].head(max_results)
        st.dataframe(display_df, use_container_width=True)

    st.markdown("### Ask the counselor")
    user_question = st.text_area(
        "Question",
        placeholder="For example: Which branches are safest for my cutoff?",
        height=110,
    )

    if st.button("Get advice", use_container_width=True, type="primary"):
        if not user_question.strip():
            st.warning("Please enter a question first.")
            return

        context = build_context(filtered, category, limit=5)
        prompt = build_prompt(category, cutoff_value, context, user_question.strip())
        with st.spinner("Thinking with Ollama..."):
            try:
                advice = ask_ollama(model_choice, prompt)
            except OllamaError as exc:
                st.error(str(exc))
            else:
                st.markdown("### Counselor Advice")
                st.markdown(advice)


if __name__ == "__main__":
    main()
