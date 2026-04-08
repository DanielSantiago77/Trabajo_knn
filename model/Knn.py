from model.metrics import METRICAS

def knn_clasificar(embedding_consulta, embeddings_train, clases_train,
                   textos_train, k=3, metrica='coseno'):

    func = METRICAS[metrica]

    distancias = []
    for idx, emb in enumerate(embeddings_train):
        dist = func(embedding_consulta, emb)
        distancias.append((idx, dist))

    distancias.sort(key=lambda x: x[1])
    vecinos = distancias[:k]

    votos = {}
    epsilon = 1e-6

    for idx, dist in vecinos:
        clase = clases_train[idx]
        peso = 1 / (dist + epsilon)
        votos[clase] = votos.get(clase, 0) + peso

    pred = max(votos, key=votos.get)

    vecinos_info = [{
        'texto': textos_train[i],
        'clase': clases_train[i],
        'dist': d
    } for i, d in vecinos]

    return pred, vecinos_info, votos