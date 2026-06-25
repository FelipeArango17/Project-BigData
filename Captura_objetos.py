import cv2
import re
from pathlib import Path

import imutils
import tkinter as tk
from tkinter import messagebox, simpledialog

from config import ROI_HEIGHT, ROI_WIDTH
from roi_utils import aislar_objeto, obtener_recuadro_centrado


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CAPTURAS_POR_ANGULO = 12
ANCHO_VISTA = 640
TIPOS_DE_ANGULO = ["frontal", "lateral", "superior", "diagonal"]
USAR_AISLAMIENTO_ROI = False


def validar_nombre_clase(nombre):
    nombre_limpio = nombre.strip()
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+", nombre_limpio))


def crear_carpeta(nombre):
    ruta_carpeta = DATA_DIR / nombre
    ruta_carpeta.mkdir(parents=True, exist_ok=True)
    print(f"Carpeta lista: {ruta_carpeta}")
    return ruta_carpeta


def mostrar_error_camara():
    messagebox.showerror(
        "Cámara no disponible",
        "No se pudo abrir la cámara. En macOS revisa Ajustes del Sistema > Privacidad y seguridad > Cámara y autoriza VS Code o Python.",
    )


def obtener_angulo_sugerido(capturas_realizadas):
    indice = (capturas_realizadas // CAPTURAS_POR_ANGULO) % len(TIPOS_DE_ANGULO)
    angulo = TIPOS_DE_ANGULO[indice]
    return (
        f"Sugerencia: captura {CAPTURAS_POR_ANGULO} imágenes por ángulo. "
        f"Ahora usa vista {angulo}. Fondo uniforme, sin manos ni ruido."
    )


def dibujar_texto(frame, lineas, origen=(10, 30), salto=26, color=(255, 255, 255)):
    x, y = origen
    for indice, texto in enumerate(lineas):
        cv2.putText(frame, texto, (x, y + indice * salto), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def capturar_datos(nombre, num_imagenes=300):
    ruta_carpeta = crear_carpeta(nombre)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        mostrar_error_camara()
        print("Error: no se pudo abrir la cámara. Revisa permisos en macOS.")
        return

    capturas_guardadas = []
    count = 0

    print("Presiona 'c' para capturar, 'u' para borrar la última imagen y 's' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error al acceder a la cámara.")
            break

        frame = imutils.resize(frame, width=ANCHO_VISTA)
        aux_frame = frame.copy()
        x_start, y_start, x_end, y_end = obtener_recuadro_centrado(frame.shape[1], frame.shape[0], ROI_WIDTH, ROI_HEIGHT)

        cv2.rectangle(frame, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)

        progreso = f"Progreso: {count}/{num_imagenes}"
        guia = obtener_angulo_sugerido(count)
        instrucciones = [
            f"Capturando {nombre}",
            progreso,
            "c: capturar | u: borrar ultima | s: salir",
            guia,
        ]
        dibujar_texto(frame, instrucciones, origen=(10, 30), salto=24, color=(255, 255, 0))

        cv2.imshow('Captura de objetos', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            if count >= num_imagenes:
                print("Se alcanzó la cantidad máxima de imágenes.")
                break

            roi = aux_frame[y_start:y_end, x_start:x_end]
            if roi.size == 0:
                print("La región de interés quedó vacía; ajusta la cámara o el recuadro.")
                continue

            if USAR_AISLAMIENTO_ROI:
                roi = aislar_objeto(roi)

            roi_resized = cv2.resize(roi, (224, 224))
            archivo_imagen = ruta_carpeta / f"{nombre}_{count + 1}.jpg"
            exito = cv2.imwrite(str(archivo_imagen), roi_resized)
            if exito:
                capturas_guardadas.append(archivo_imagen)
                count += 1
                print(f"Imagen {count} capturada: {archivo_imagen.name}")
            else:
                print(f"No se pudo guardar la imagen: {archivo_imagen}")

        elif key == ord('u'):
            if capturas_guardadas:
                ultima_imagen = capturas_guardadas.pop()
                try:
                    ultima_imagen.unlink(missing_ok=True)
                    count = max(0, count - 1)
                    print(f"Se eliminó la última imagen: {ultima_imagen.name}")
                except OSError as error:
                    print(f"No se pudo eliminar {ultima_imagen}: {error}")
            else:
                print("No hay imágenes capturadas para eliminar.")

        elif key == ord('s'):
            print("Captura finalizada por usuario.")
            break

    cap.release()
    cv2.destroyAllWindows()


def iniciar_gui():
    def iniciar_captura():
        nombre = simpledialog.askstring("Nombre", "Ingrese el nombre de la clase (sin espacios):")
        if not nombre:
            messagebox.showerror("Error", "Debe ingresar un nombre.")
            return

        nombre = nombre.strip()
        if not validar_nombre_clase(nombre):
            messagebox.showerror(
                "Nombre inválido",
                "Usa solo letras, números, guion bajo o guion medio. No se permiten espacios ni caracteres raros.",
            )
            return

        try:
            num_imagenes = simpledialog.askinteger(
                "Cantidad",
                "Cantidad de imágenes a capturar (default: 300):",
                minvalue=1,
            )
            if num_imagenes is None:
                num_imagenes = 300
        except ValueError:
            messagebox.showerror("Error", "Debe ingresar un número válido.")
            return

        messagebox.showinfo(
            "Iniciando captura",
            f"Iniciando captura de {num_imagenes} imágenes para {nombre}.\n\nAtajo: presiona 'u' en la ventana de captura para borrar la última imagen.",
        )
        capturar_datos(nombre, num_imagenes)

    root = tk.Tk()
    root.title("Captura de Objetos")
    root.geometry("460x330+500+30")
    root.resizable(False, False)

    label = tk.Label(root, text="Captura de Objetos", font=("Arial", 14, "bold"))
    label.pack(pady=18)

    guia = tk.Label(
        root,
        text="Captura con fondo uniforme, sin manos y rota el objeto cada 10-15 fotos por ángulo.",
        font=("Arial", 10),
        wraplength=380,
        justify="center",
    )
    guia.pack(pady=6)

    boton_iniciar = tk.Button(root, text="Iniciar Captura", font=("Arial", 12), command=iniciar_captura)
    boton_iniciar.pack(pady=12)

    boton_salir = tk.Button(root, text="Salir", font=("Arial", 12), command=root.destroy)
    boton_salir.pack(pady=8)

    ayuda = tk.Label(root, text="Atajo útil: 'u' elimina la última imagen dentro de la ventana de captura.", font=("Arial", 9))
    ayuda.pack(pady=8)

    root.mainloop()


if __name__ == "__main__":
    iniciar_gui()
