from model.dataset import cargar_dataset
from model.embeddings import generar_embeddings
from view.result import grafica_distribucion, grafica_accuracy, mostrar_dashboard

def main():
    textos, clases = cargar_dataset("data/dataset_estudiantes.csv")
    modelo, embeddings = generar_embeddings(textos)

    grafica_distribucion(clases)
    grafica_accuracy(textos, clases, embeddings)
    mostrar_dashboard(modelo, embeddings, clases, textos)

if __name__ == "__main__":
    main()