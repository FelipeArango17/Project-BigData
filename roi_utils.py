from __future__ import annotations

import cv2

from config import ROI_HEIGHT, ROI_WIDTH


def obtener_recuadro_centrado(ancho_frame, alto_frame, ancho_roi=ROI_WIDTH, alto_roi=ROI_HEIGHT):
    ancho_recuadro = min(ancho_roi, ancho_frame)
    alto_recuadro = min(alto_roi, alto_frame)

    x1 = max(0, (ancho_frame - ancho_recuadro) // 2)
    y1 = max(0, (alto_frame - alto_recuadro) // 2)
    x2 = x1 + ancho_recuadro
    y2 = y1 + alto_recuadro
    return x1, y1, x2, y2


def _extraer_contornos(mascara):
    resultado = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return resultado[0] if len(resultado) == 2 else resultado[1]


def aislar_objeto(roi, area_minima=500):
    # Busca reducir la dependencia del fondo en la prediccion sin reemplazar la necesidad
    # de variar fondos reales al capturar datos de entrenamiento.
    if roi is None or roi.size == 0:
        return roi

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    mejor_contorno = None
    mejor_area = 0.0

    for threshold_type in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, mascara = cv2.threshold(blur, 0, 255, threshold_type | cv2.THRESH_OTSU)
        contornos = _extraer_contornos(mascara)

        if not contornos:
            continue

        contorno = max(contornos, key=cv2.contourArea)
        area = cv2.contourArea(contorno)

        if area > area_minima and area > mejor_area:
            mejor_contorno = contorno
            mejor_area = area

    if mejor_contorno is None:
        return roi

    x, y, w, h = cv2.boundingRect(mejor_contorno)
    if w <= 0 or h <= 0:
        return roi

    return roi[y : y + h, x : x + w]