import tkinter as tk
import subprocess
import sys
import os

def run_compressage_etcyptage():
    script = os.path.join(os.path.dirname(__file__), "compressage_etcyptage.py")
    subprocess.Popen([sys.executable, script])

def run_iot_simulation():
    script = os.path.join(os.path.dirname(__file__), "iot_simulation.py")
    subprocess.Popen([sys.executable, script])

root = tk.Tk()
root.title("Projet de Sécurité - Menu Principal")
root.geometry("350x150")

btn1 = tk.Button(root, text="Résultats de traitement", font=("Arial", 14), width=20, command=run_compressage_etcyptage)
btn1.pack(pady=20)

btn2 = tk.Button(root, text="IoT Simulation", font=("Arial", 14), width=20, command=run_iot_simulation)
btn2.pack(pady=10)

root.mainloop()