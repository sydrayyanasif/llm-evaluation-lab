import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hallucination audit", layout="wide")
st.caption("EXPERIMENT  /  02     •     LLM-EVALUATION-LAB")
st.title("Hallucination audit")
df = pd.read_csv("scores.csv")
from experiment import measure

st.caption(
    "The length-only control never sees the supporting document. Compare it with the full classifier to check for shortcuts."
)
key = st.radio("Detector", ["logistic", "overlap", "length_only"])
threshold = st.slider("Flag threshold", 0.0, 1.0, 0.5)
st.dataframe(pd.DataFrame([measure(df.label, df[key], threshold)]))
st.write("Misclassified items · 1 means hallucinated")
st.dataframe(df[(df[key] >= threshold) != df.label])
