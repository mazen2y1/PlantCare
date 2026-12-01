import streamlit as st
from engine import get_secret , predict_plant ,parse_output , get_gemini_advice

st.set_page_config(page_title="PlantsCare", layout="centered")
st.title("PlantsCare")

hf_token = get_secret("HF_TOKEN")
gemini_key = get_secret("GEMINI_API_KEY")

uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file:
    st.image(uploaded_file, use_container_width=True)

    if st.button("Diagnose"):
        if not gemini_key:
            st.error("Missing GEMINI_API_KEY.")
            st.stop()

        with st.spinner("Analyzing..."):
            try:
                raw_output = predict_plant(uploaded_file, hf_token)
                parsed = parse_output(raw_output)
            except Exception as e:
                st.error(f"Model error: {e}")
                st.stop()

        st.subheader(f"{parsed['plant']} — {parsed['condition']} ({parsed['confidence']}%)")

        with st.spinner("Getting advice..."):
            try:
                advice = get_gemini_advice(parsed, gemini_key)
                st.markdown(advice)
            except Exception as e:
                st.error(f"Gemini error: {e}")