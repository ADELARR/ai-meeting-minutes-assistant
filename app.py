"""Interface Streamlit minimale pour générer un compte rendu depuis un fichier .txt."""

from pathlib import Path

import streamlit as st

from src.pipeline import (
    exporter_markdown,
    generer_compte_rendu,
    nettoyer_transcription,
)

st.set_page_config(page_title="Assistant comptes rendus", layout="centered")

st.title("Assistant intelligent de comptes rendus")
st.caption("100 % local avec Ollama (qwen2.5:3b), LangChain et Pydantic.")

# Zone de dépôt de la transcription
fichier_upload = st.file_uploader(
    "Choisissez une transcription de réunion (.txt)",
    type=["txt"],
)

# Options simples
col1, col2 = st.columns(2)
with col1:
    version_prompt = st.selectbox("Version du prompt", ["v2", "v1"], index=0)
with col2:
    utiliser_chunking = st.checkbox("Activer le chunking (Map-Reduce)", value=False)

if fichier_upload is not None:
    texte_brut = fichier_upload.read().decode("utf-8", errors="replace")
    texte_propre = nettoyer_transcription(texte_brut)

    with st.expander("Voir la transcription nettoyée"):
        st.text(texte_propre)

    if st.button("Générer le compte rendu", type="primary"):
        with st.spinner("Génération en cours avec qwen2.5:3b..."):
            compte_rendu = generer_compte_rendu(
                texte_propre,
                modele="qwen2.5:3b",
                temperature=0.0,
                version_prompt=version_prompt,
                utiliser_chunking=utiliser_chunking,
            )
            chemin_md = exporter_markdown(compte_rendu, "outputs/compte_rendu.md")
            contenu_md = Path(chemin_md).read_text(encoding="utf-8")

        st.success("Compte rendu généré !")
        st.markdown(contenu_md)

        st.download_button(
            label="Télécharger compte_rendu.md",
            data=contenu_md,
            file_name="compte_rendu.md",
            mime="text/markdown",
        )
