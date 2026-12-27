import streamlit as st

from nlp import train


@st.cache_resource
def load_models(dataset_key: str):
    return train(save_models=True, dataset_key=dataset_key)
