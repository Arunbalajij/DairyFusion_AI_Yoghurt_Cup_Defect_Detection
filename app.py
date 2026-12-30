from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from rag_engine import DairyFusionRAG as DairyRAG

st.set_page_config(page_title="DairyFusion AI", layout="wide")
st.title("DairyFusion AI: Yoghurt Cup Defect Detection & RAG Summary")

with st.sidebar:
    st.header("Configuration")
    conf_thresh = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
    api_key = st.text_input("Groq / OpenAI API Key", type="password")
    base_url = st.text_input("API Base URL", value="https://api.groq.com/openai/v1")
    model_name = st.text_input("LLM Model", value="openai/gpt-oss-120b")


@st.cache_resource
def load_yolo():
    return YOLO("best.pt")


@st.cache_resource
def load_rag(key: str, url: str, model_id: str):
    return DairyRAG(api_key=key, base_url=url, llm_model=model_id)


model = load_yolo()

tab1, tab2 = st.tabs(["Live Defect Inspection", "Model Metrics"])

with tab1:
    uploaded = st.file_uploader("Upload a Yoghurt Cup Image", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        results = model.predict(img, conf=conf_thresh, verbose=False)[0]
        annotated_rgb = results.plot()[:, :, ::-1]

        detections = [
            {
                "class": model.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": [round(x, 1) for x in box.xyxy[0].tolist()],
            }
            for box in results.boxes
        ]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("YOLOv11 Detection Output")
            st.image(annotated_rgb, use_container_width=True)
        with col2:
            st.subheader("Detected Classes & Confidence")
            if detections:
                df = pd.DataFrame(detections)
                st.dataframe(df, use_container_width=True)
                fig = px.bar(
                    df,
                    x="class",
                    y="confidence",
                    color="class",
                    range_y=[0, 1],
                    title="Confidence Scores",
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No detections above the current confidence threshold.")

        st.divider()
        st.subheader("RAG-Based AI Quality Summary")
        if api_key:
            rag = load_rag(api_key, base_url, model_name)
            with st.spinner("Searching FAISS knowledge base and generating summary..."):
                rag_result = rag.generate_defect_summary(
                    detections, image_name=uploaded.name
                )
                report_text = rag_result["summary"]
            st.markdown(report_text)
            with st.expander("View Retrieved FAISS Context"):
                for item in rag_result["retrieved"]:
                    st.write(f"**Similarity `{item['score']}`:** {item['text']}")
            st.download_button(
                "Download Inspection Report (.txt)",
                data=report_text,
                file_name=f"{Path(uploaded.name).stem}_inspection_report.txt",
                mime="text/plain",
            )
        else:
            st.warning(
                "Paste your Groq or OpenAI API key in the sidebar to generate the RAG summary."
            )

with tab2:
    st.subheader("YOLOv11 Validation Plots")
    for img_file, caption in [
        ("confusion_matrix.png", "Confusion Matrix"),
        ("results.png", "Training & Validation Metrics"),
    ]:
        if Path(img_file).exists():
            st.image(img_file, caption=caption, use_container_width=True)
        else:
            st.info(
                f"Optional: place `{img_file}` in the project folder to display it here."
            )