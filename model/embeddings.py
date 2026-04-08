from sentence_transformers import SentenceTransformer

def generar_embeddings(textos, modelo_nombre='all-MiniLM-L6-v2'):
    modelo = SentenceTransformer(modelo_nombre)
    embeddings = modelo.encode(textos, show_progress_bar=True)
    return modelo, embeddings