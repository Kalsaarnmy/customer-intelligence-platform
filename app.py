"""CustomerIQ: entry point aplikasi Streamlit.

Jalankan dari root proyek:  streamlit run app.py

File ini hanya mengatur konfigurasi global dan navigasi. Isi tiap halaman ada di folder pages/.
"""
import streamlit as st

st.set_page_config(page_title="CustomerIQ", page_icon=":material/groups:", layout="wide",
                   initial_sidebar_state="auto")

from components import config  # noqa: E402
from components.layout import sidebar_info  # noqa: E402  (set_page_config harus dipanggil lebih dulu)

# Folder penyimpanan (database dan model custom) harus ada dan bisa ditulis. Bila tidak, tampilkan sebabnya, bukan traceback.
# Cukup diperiksa sekali per sesi.
if not st.session_state.get("_penyimpanan_siap"):
    try:
        config.ensure_storage()
        st.session_state["_penyimpanan_siap"] = True
    except config.StorageError as e:
        st.error(f"Penyimpanan belum siap. {e}", icon=":material/error:")
        st.stop()

halaman = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Segmentation.py", title="Segmentation", icon=":material/hub:"),
    st.Page("pages/3_Customer_Analysis.py", title="Customer Analysis", icon=":material/person_search:"),
    st.Page("pages/4_Prediction.py", title="Prediction", icon=":material/online_prediction:"),
    st.Page("pages/5_Data_Upload.py", title="Data Upload", icon=":material/upload_file:"),
]
# Menu ditaruh di sidebar (bukan position="top"): lima menu beserta ikon tidak muat rapi di header pada layar
# sempit, dan sidebar sudah dipakai untuk pemilih dataset. Navigasi bawaan sidebar juga menutup sendiri di mobile.
navigasi = st.navigation(halaman, position="sidebar")

sidebar_info()
navigasi.run()
