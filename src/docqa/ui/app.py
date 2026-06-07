import torch
import streamlit as st

# Pre-inicializar CUDA en el thread de Streamlit antes de cualquier modelo.
# En Windows, el contexto CUDA debe crearse antes de cargar modelos pesados.
if torch.cuda.is_available():
    torch.zeros(1, device="cuda")

st.set_page_config(
    page_title="DocQA",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/search.py",    title="Búsqueda",   icon="🔍", default=True),
    st.Page("pages/ingest.py",    title="Ingesta",    icon="📥"),
    st.Page("pages/documents.py", title="Documentos", icon="📚"),
    st.Page("pages/benchmark.py", title="Benchmark",  icon="📊"),
]

pg = st.navigation(pages)
pg.run()
