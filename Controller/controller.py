import random
from model.Knn import knn_clasificar

def clasificar(modelo, texto, embeddings, clases, textos, k=3):
    emb_q = modelo.encode([texto])[0]
    norma = sum(c**2 for c in emb_q)**0.5
    if norma > 1e-9:
        emb_q = [c / norma for c in emb_q]
    
    return knn_clasificar(emb_q, embeddings, clases, textos, k)

def evaluar(textos, clases, embeddings, k=3):
    n = len(textos)
    indices = list(range(n))
    random.shuffle(indices)

    corte = int(n * 0.25)
    test_idx = indices[:corte]
    train_idx = indices[corte:]

    emb_train = [embeddings[i] for i in train_idx]
    cls_train = [clases[i] for i in train_idx]
    txt_train = [textos[i] for i in train_idx]

    correctos = 0
    for i in test_idx:
        pred, _, _ = knn_clasificar(
            embeddings[i], emb_train, cls_train, txt_train, k
        )
        if pred == clases[i]:
            correctos += 1

    return correctos / len(test_idx) if test_idx else 0