import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from Controller.controller import evaluar, clasificar
import tkinter as tk
from PIL import Image, ImageTk
import os
import sys

BG_MAIN = "#0f172a"
BG_CARD = "#1e293b"
FG_TEXT = "#f8fafc"
ACCENT = "#38bdf8"
SUCCESS = "#10b981"

def grafica_distribucion(clases):
    conteo = {c: clases.count(c) for c in set(clases)}
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG_CARD)
    ax.pie(list(conteo.values()), labels=list(conteo.keys()), autopct='%1.1f%%', startangle=140, colors=['#38bdf8', '#818cf8', '#c084fc', '#fb7185'])
    ax.set_title("Distribución Global de Estudiantes", color=FG_TEXT, fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig("distribucion_clases.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close()

def grafica_accuracy(textos, clases, embeddings):
    ks = list(range(1, 10))
    accs = [evaluar(textos, clases, embeddings, k) * 100 for k in ks]
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG_CARD)
    ax.plot(ks, accs, marker='o', linewidth=3, color=ACCENT)
    ax.fill_between(ks, accs, alpha=0.1, color=ACCENT)
    ax.set_title("Curva de Aprendizaje (K-Value)", color=FG_TEXT, fontsize=12, pad=15)
    ax.grid(True, alpha=0.1)
    plt.tight_layout()
    plt.savefig("accuracy_vs_k.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close()

class Dashboard:
    def __init__(self, root, modelo, embeddings, clases, textos):
        self.root = root
        self.modelo, self.embeddings = modelo, embeddings
        self.clases, self.textos = clases, textos
        
        self.root.title("KNN Expert System - Workspace")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        self.maximizar_y_centrar()
        self.root.configure(bg=BG_MAIN)
        
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(0, weight=1)
        
        self.build_ui()

    def on_closing(self):
        plt.close('all')
        self.root.quit()
        self.root.destroy()
        sys.exit()

    def maximizar_y_centrar(self):
        try:
            self.root.state('zoomed') 
        except:
            w, h = 1366, 768
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            self.root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def ejecutar_prediccion(self):
        t = self.entry_texto.get()
        if t.strip():
            pred, _, votos = clasificar(self.modelo, t, self.embeddings, self.clases, self.textos)
            self.lbl_res.config(text=pred.upper(), fg=SUCCESS)
            self.actualizar_votos_plot(votos)

    def actualizar_votos_plot(self, votos):
        self.ax_dyn.clear()
        votos_ordenados = dict(sorted(votos.items(), key=lambda item: item[1], reverse=True))
        self.ax_dyn.bar(list(votos_ordenados.keys()), list(votos_ordenados.values()), color=ACCENT)
        self.ax_dyn.set_title("Influencia Semántica (Pesos)", color="#94a3b8", fontsize=10)
        self.ax_dyn.tick_params(axis='x', rotation=30, labelsize=8)
        plt.tight_layout()
        self.canvas_dyn.draw()

    def build_ui(self):
        ctrl_panel = tk.Frame(self.root, bg=BG_CARD, padx=40, pady=40)
        ctrl_panel.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

        tk.Label(ctrl_panel, text="KNN CLASSIFIER", font=("Segoe UI", 18, "bold"), bg=BG_CARD, fg=ACCENT).pack(pady=(0, 30))
        
        tk.Label(ctrl_panel, text="ENTRADA DE TEXTO", font=("Segoe UI", 9), bg=BG_CARD, fg="#94a3b8").pack(anchor="w")
        self.entry_texto = tk.Entry(ctrl_panel, font=("Segoe UI", 12), bg=BG_MAIN, fg="white", bd=0, highlightthickness=1, highlightbackground="#334155")
        self.entry_texto.pack(fill="x", pady=(5, 20), ipady=12)
        
        tk.Button(ctrl_panel, text="ANALIZAR COMPORTAMIENTO", font=("Segoe UI", 11, "bold"), bg=ACCENT, fg=BG_MAIN, 
                   relief="flat", cursor="hand2", command=self.ejecutar_prediccion).pack(fill="x", ipady=10)

        self.res_frame = tk.Frame(ctrl_panel, bg="#0f172a", pady=25)
        self.res_frame.pack(fill="x", pady=40)
        tk.Label(self.res_frame, text="RESULTADO DE CLASIFICACIÓN", font=("Segoe UI", 8), bg="#0f172a", fg="#64748b").pack()
        self.lbl_res = tk.Label(self.res_frame, text="ESPERANDO ENTRADA...", font=("Segoe UI", 14, "bold"), bg="#0f172a", fg="#475569")
        self.lbl_res.pack()

        self.fig_dyn, self.ax_dyn = plt.subplots(figsize=(4, 4), facecolor=BG_CARD)
        self.canvas_dyn = FigureCanvasTkAgg(self.fig_dyn, master=ctrl_panel)
        self.canvas_dyn.get_tk_widget().pack(fill="both", expand=True)

        view_panel = tk.Frame(self.root, bg=BG_MAIN)
        view_panel.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=20)
        view_panel.columnconfigure(0, weight=1)
        view_panel.rowconfigure(0, weight=1)
        view_panel.rowconfigure(1, weight=1)

        self.caja1 = tk.Frame(view_panel, bg=BG_CARD)
        self.caja1.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        self.poner_imagen(self.caja1, "distribucion_clases.png")

        self.caja2 = tk.Frame(view_panel, bg=BG_CARD)
        self.caja2.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.poner_imagen(self.caja2, "accuracy_vs_k.png")

    def poner_imagen(self, parent, ruta):
        if os.path.exists(ruta):
            img = Image.open(ruta)
            img = img.resize((700, 380), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)
            lbl = tk.Label(parent, image=img_tk, bg=BG_CARD)
            lbl.image = img_tk
            lbl.pack(expand=True, pady=10)

def mostrar_dashboard(modelo, embeddings, clases, textos):
    root = tk.Tk()
    app = Dashboard(root, modelo, embeddings, clases, textos)
    root.mainloop()