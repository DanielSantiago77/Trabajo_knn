from sentence_transformers import SentenceTransformer

def generar_embeddings(textos, modelo_nombre='all-MiniLM-L6-v2'):
    modelo = SentenceTransformer(modelo_nombre)
    raw_embeddings = modelo.encode(textos, show_progress_bar=True)
    
    embeddings_normalizados = []
    for emb in raw_embeddings:

        norma = sum(componente**2 for componente in emb)**0.5
        
        if norma > 1e-9:
            v_norm = [componente / norma for componente in emb]
        else:
            v_norm = list(emb)
            
        embeddings_normalizados.append(v_norm)
        
    return modelo, embeddings_normalizados

def similitud_coseno(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    cos_sim = max(min(dot, 1.0), -1.0)
    return 1.0 - cos_sim

def distancia_l1(v1, v2):
    return sum(abs(a - b) for a, b in zip(v1, v2))

def distancia_l2(v1, v2):
    return sum((a - b)**2 for a, b in zip(v1, v2))**0.5

def distancia_minkowski(v1, v2, p=3):
    return sum(abs(a - b)**p for a, b in zip(v1, v2))**(1/p)

METRICAS = {
    'coseno': similitud_coseno,
    'l1': distancia_l1,
    'l2': distancia_l2,
    'minkowski': distancia_minkowski
}