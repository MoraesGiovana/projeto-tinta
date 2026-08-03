import streamlit as st
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

st.title("Que tinta escolher?")
st.write(" "
)

# Upload da imagem
arquivo = st.file_uploader(
    "Escolha uma imagem",
    type=["png", "jpg", "jpeg"]
)

if arquivo is not None:
    imagem = Image.open(arquivo).convert("RGB")
    img = np.array(imagem)
    st.image(img, use_container_width=True)
    max_componentes = min(img.shape[0], img.shape[1])
    numcomponentes = 0.95
    imagem_pca = np.zeros_like(img, dtype=float)
    variancias = []
    for canal in range(3):
        pca = PCA(n_components=numcomponentes)
        canal_transformado = pca.fit_transform(img[:, :, canal])
        canal_reconstruido = pca.inverse_transform(canal_transformado)
        imagem_pca[:, :, canal] = canal_reconstruido

        variancias.append(
            np.sum(pca.explained_variance_ratio_) * 100
        )

    imagem_pca = np.clip(imagem_pca, 0, 255).astype(np.uint8)
numclusters = st.slider(
        "Quantas tintas você quer utilizar?", 1, 20, 6)
from sklearn.cluster import KMeans
pixels = imagem_pca.reshape(-1, 3)
kmeans = KMeans(numclusters, random_state=42)
kmeans.fit(pixels)
cores = kmeans.cluster_centers_.astype(int)
colunas = st.columns(numclusters)

for i, cor in enumerate(cores):

    r, g, b = cor

    hex_cor = "#{:02x}{:02x}{:02x}".format(r, g, b)

    with colunas[i]:
        st.markdown(
            f"""
            <div style="
                background-color:{hex_cor};
                width:100px;
                height:100px;
                border-radius:10px;
                border:1px solid black;">
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write(hex_cor)
        st.write(f"RGB: {r}, {g}, {b}")

# Criar as tintas