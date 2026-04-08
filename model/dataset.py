import csv

def cargar_dataset(ruta_csv):
    textos, clases = [], []
    with open(ruta_csv, newline='', encoding='utf-8') as f:
        lector = csv.DictReader(f)
        for fila in lector:
            textos.append(fila['texto'].strip())
            clases.append(fila['clase'].strip())
    return textos, clases