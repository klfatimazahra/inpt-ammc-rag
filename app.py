"""Point d'entrée : style, navigation. Chaque page est un fichier de views/."""
import streamlit as st
import ui
from config import ROOT

LOGO = str(ROOT / "assets" / "inpt_logo.png")
st.set_page_config(page_title="INPT | Sociétés cotées", page_icon=LOGO, layout="centered")
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.logo(LOGO, size="large")

settings = ui.load_settings()
page = st.navigation([
    st.Page("views/chat.py", title="Assistant", icon=":material/chat:", default=True),
    st.Page("views/entreprises.py", title="Entreprises", icon=":material/apartment:"),
    st.Page("views/administration.py", title="Administration", icon=":material/settings:")])

with st.sidebar:
    names = list(ui.ENVIRONMENTS)
    choice = st.selectbox("Corpus", names, index=names.index(settings.environment), format_func=ui.ENVIRONMENTS.get)
    if choice != settings.environment:
        st.session_state.environment = choice
        for key in ("turns", "history"):
            st.session_state.pop(key, None)
        st.rerun()

try:
    ui.database(settings)
except Exception as error:
    st.error(f"Base de données indisponible : {ui.explain(error)}. Vérifier DATABASE_URL et l'initialisation.")
    st.stop()
page.run()
