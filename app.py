import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from gradio_client import Client, handle_file
from google import genai

load_dotenv()

HF_SPACE_ID = "mazen89/PlanetCare"


def get_secret(key: str) -> str:
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key, "")


@st.cache_resource
def get_hf_client(hf_token: str):
    return Client(HF_SPACE_ID, token=hf_token or None)


def predict_plant(uploaded_file, hf_token: str) -> dict:
    suffix = os.path.splitext(uploaded_file.name)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        client = get_hf_client(hf_token)
        return client.predict(handle_file(tmp_path), api_name="/predict")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def parse_output(raw_output: dict) -> dict:
    label = raw_output.get("label", "Unknown")
    confidences = raw_output.get("confidences", [])
    confidence = confidences[0]["confidence"] if confidences else 0.0

    clean_label = label.replace("___", " - ").replace("_", " ")
    parts = clean_label.split(" - ", 1)
    plant = parts[0].strip()
    condition = parts[1].strip() if len(parts) > 1 else clean_label

    return {
        "plant": plant,
        "condition": condition,
        "confidence": round(confidence * 100, 1),
        "is_healthy": "healthy" in condition.lower(),
    }


def get_gemini_advice(parsed: dict, gemini_key: str) -> str:
    client = genai.Client(api_key=gemini_key)

    if parsed["is_healthy"]:
        prompt = (
            f"Plant: {parsed['plant']} (Healthy). "
            "Give 3 short bullet points for care and prevention. No intro."
        )
    else:
        prompt = (
            f"Plant: {parsed['plant']}, Disease: {parsed['condition']}. "
            "Give a 1-line description and 3 short bullet points for treatment. No intro."
        )

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
    )
    return response.text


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