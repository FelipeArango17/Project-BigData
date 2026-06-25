import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import serial
from serial import SerialException
from serial.tools import list_ports
from tensorflow.keras.models import load_model

from config import ROI_HEIGHT, ROI_WIDTH
from roi_utils import aislar_objeto, obtener_recuadro_centrado

# ========================== CONFIGURACIÓN ==========================
BASE_DIR = Path(__file__).resolve().parent
MODELOS_DIR = BASE_DIR / "modelos"
MODELO_PATH = MODELOS_DIR / "modelo_cnn.h5"
CLASES_PATH = MODELOS_DIR / "clases.json"
ARCHIVO_EXCEL = BASE_DIR / "registro_envases.xlsx"

PUERTO_SERIAL_CONFIGURADO = os.getenv("PUERTO_SERIAL", "").strip() or None
BAUD_RATE = 9600

UMBRAL_CONFIANZA = 0.95
TIEMPO_COOLDOWN = 2.0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


# ========================== FUNCIONES ==========================

def listar_puertos_seriales():
    puertos = [puerto.device for puerto in list_ports.comports()]
    if puertos:
        print("Puertos seriales disponibles:")
        for puerto in puertos:
            print(f" - {puerto}")
    else:
        print("No se detectaron puertos seriales.")
    return puertos


def seleccionar_puerto_serial(preferido=None):
    if preferido:
        return preferido

    puertos = listar_puertos_seriales()
    for puerto in puertos:
        puerto_minusculas = puerto.lower()
        if "usbmodem" in puerto_minusculas or "usbserial" in puerto_minusculas:
            return puerto

    return puertos[0] if puertos else None


def cargar_clases(ruta_clases):
    if not ruta_clases.exists():
        raise FileNotFoundError(f"No se encontró el archivo de clases: {ruta_clases}")

    with ruta_clases.open("r", encoding="utf-8") as archivo:
        clases_indice = json.load(archivo)

    if not isinstance(clases_indice, dict):
        raise ValueError("El archivo de clases no tiene el formato esperado.")

    clases_ordenadas = [None] * len(clases_indice)
    for nombre_clase, indice in clases_indice.items():
        clases_ordenadas[int(indice)] = nombre_clase

    if any(clase is None for clase in clases_ordenadas):
        raise ValueError("No se pudieron reconstruir todas las clases en el orden correcto.")

    return clases_ordenadas


def guardar_registro_excel(nombre_objeto):
    fecha = datetime.now().strftime("%Y-%m-%d")
    hora = datetime.now().strftime("%H:%M:%S")
    nuevo = pd.DataFrame([[fecha, hora, nombre_objeto]], columns=["Fecha", "Hora", "Objeto"])

    if ARCHIVO_EXCEL.exists():
        df = pd.read_excel(ARCHIVO_EXCEL)
        df = pd.concat([df, nuevo], ignore_index=True)
    else:
        df = nuevo

    df.to_excel(ARCHIVO_EXCEL, index=False)
    print(f"📄 Registro guardado → {nombre_objeto}")


def enviar_senal_arduino(arduino, letra):
    """Punto de integración para Arduino: A=envase correcto, B=no detectado."""
    try:
        arduino.write(letra.encode())
        print(f"📤 Señal enviada → {letra}")
    except SerialException as error:
        print(f"❌ Error enviando datos por serial: {error}")


def detectar_objeto(modelo, roi, clases):
    img = cv2.resize(roi, (224, 224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    preds = modelo.predict(img, verbose=0)
    class_index = int(np.argmax(preds))
    confidence = float(preds[0][class_index])
    clase_detectada = clases[class_index]
    return clase_detectada, confidence


# ========================== INICIALIZACIÓN ==========================
try:
    model = load_model(str(MODELO_PATH))
    print("✅ Modelo cargado correctamente")
    CLASES = cargar_clases(CLASES_PATH)
    print(f"✅ Clases cargadas desde {CLASES_PATH}")
except (OSError, ValueError, FileNotFoundError) as error:
    print(f"❌ Error cargando el modelo o las clases: {error}")
    raise SystemExit(1)

puerto_serial = seleccionar_puerto_serial(PUERTO_SERIAL_CONFIGURADO)
try:
    if puerto_serial is None:
        raise SerialException("No se encontró un puerto serial disponible.")
    arduino = serial.Serial(puerto_serial, BAUD_RATE, timeout=1)
    time.sleep(2)
    print(f"✅ Conexión serial establecida en {puerto_serial}")
except (SerialException, OSError) as error:
    print(f"⚠ No se pudo conectar a Arduino: {error}")
    arduino = None

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("❌ No se pudo abrir la cámara. En macOS revisa los permisos en Ajustes del Sistema > Privacidad y seguridad > Cámara.")
    raise SystemExit(1)

print("📌 Sistema iniciado (ESC para salir)")

ultimo_envio = 0

# ========================== BUCLE PRINCIPAL ==========================

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    x1, y1, x2, y2 = obtener_recuadro_centrado(frame.shape[1], frame.shape[0], ROI_WIDTH, ROI_HEIGHT)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    roi = frame[y1:y2, x1:x2]
    roi = aislar_objeto(roi)

    clase_detectada = "Ninguno"
    confidence = 0.0

    try:
        clase_detectada, confidence = detectar_objeto(model, roi, CLASES)
    except (cv2.error, ValueError, IndexError, KeyError) as error:
        print(f"⚠ Error procesando el ROI o la predicción: {error}")
        continue
    except Exception as error:
        print(f"⚠ Error inesperado en la predicción: {error}")
        continue

    tiempo_actual = time.time()

    # ========================== LÓGICA DE DETECCIÓN ==========================

    if confidence >= UMBRAL_CONFIANZA and clase_detectada != "Ninguno":
        text = f"{clase_detectada} ({confidence*100:.1f}%)"
        color = (0, 255, 0)

        if (tiempo_actual - ultimo_envio) > TIEMPO_COOLDOWN:
            ultimo_envio = tiempo_actual
            guardar_registro_excel(clase_detectada)

            if arduino:
                enviar_senal_arduino(arduino, "A")

    else:
        text = f"Ninguno ({confidence*100:.1f}%)"
        color = (0, 0, 255)

        if (tiempo_actual - ultimo_envio) > TIEMPO_COOLDOWN:
            ultimo_envio = tiempo_actual
            if arduino:
                enviar_senal_arduino(arduino, "B")

    # ========================== MOSTRAR INFO EN PANTALLA ==========================

    cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    estado_serial = "Serial: OK" if arduino else "Serial: NO"
    cv2.putText(frame, estado_serial, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Reconocimiento de Objetos CNN", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
if arduino:
    arduino.close()

print("✅ Sistema finalizado correctamente")
