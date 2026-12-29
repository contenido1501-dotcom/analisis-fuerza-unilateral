#!/usr/bin/env python3
"""Análisis de video para fuerza unilateral.

Extrae repeticiones y velocidad media concéntrica/propulsiva aproximada a partir
de un video lateral. El resultado alimenta el motor de calculo de
analisis_fuerza_unilateral.py.

Nota metodológica: la velocidad obtenida por video 2D es una estimación. Para
valores de referencia usar encoder lineal. La comparación entre piernas es más
fiable cuando ambos videos se graban con la misma cámara, distancia y encuadre.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter


@dataclass(frozen=True)
class VideoInfo:
    ruta: str
    fps: float
    frame_count: int
    width: int
    height: int
    duracion_s: float


@dataclass(frozen=True)
class RepeticionVideo:
    numero: int
    inicio_s: float
    fin_s: float
    duracion_concentrica_s: float
    desplazamiento_cm: float
    vmp_mps: float


@dataclass
class ResultadoVideo:
    info: VideoInfo
    frame_inicio: int
    frame_fin: int
    cm_por_px: float
    direccion_subida: str
    tiempos_s: list[float]
    desplazamiento_cm: list[float]
    velocidad_mps: list[float]
    repeticiones: list[RepeticionVideo]
    advertencias: list[str]

    @property
    def n_reps(self) -> int:
        return len(self.repeticiones)

    @property
    def vmp_promedio(self) -> float:
        if not self.repeticiones:
            return 0.0
        return float(sum(r.vmp_mps for r in self.repeticiones) / len(self.repeticiones))

    @property
    def vmp_mejor(self) -> float:
        if not self.repeticiones:
            return 0.0
        return float(max(r.vmp_mps for r in self.repeticiones))

    @property
    def rom_promedio_cm(self) -> float:
        if not self.repeticiones:
            return 0.0
        return float(sum(r.desplazamiento_cm for r in self.repeticiones) / len(self.repeticiones))


def leer_info_video(ruta: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {ruta}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 0:
        fps = 30.0
    duracion = frame_count / fps if frame_count > 0 else 0.0
    return VideoInfo(str(ruta), fps, frame_count, width, height, duracion)


def extraer_frame(ruta: str | Path, frame_idx: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {ruta}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idx = max(0, min(frame_idx, max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            # Fallback: lectura secuencial
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame = None
            for i in range(idx + 1):
                ok, fr = cap.read()
                if not ok:
                    break
                frame = fr
            if frame is None:
                raise ValueError("No se pudo leer el frame solicitado")
        return frame
    finally:
        cap.release()


def calcular_cm_por_px(punto_a: tuple[float, float], punto_b: tuple[float, float], distancia_cm: float) -> float:
    if distancia_cm <= 0:
        raise ValueError("La distancia real debe ser mayor a 0 cm")
    dx = float(punto_b[0]) - float(punto_a[0])
    dy = float(punto_b[1]) - float(punto_a[1])
    pixeles = float(np.hypot(dx, dy))
    if pixeles < 2:
        raise ValueError("Los puntos de escala están demasiado cerca")
    return distancia_cm / pixeles


def _recortar_roi(frame: np.ndarray, punto: tuple[float, float], radio: int = 60) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = frame.shape[:2]
    x, y = int(round(punto[0])), int(round(punto[1]))
    x1, x2 = max(0, x - radio), min(w, x + radio)
    y1, y2 = max(0, y - radio), min(h, y + radio)
    return frame[y1:y2, x1:x2], (x1, y1)


def _inicializar_puntos(frame_gray: np.ndarray, punto: tuple[float, float]) -> np.ndarray:
    roi, (x1, y1) = _recortar_roi(frame_gray, punto, radio=70)
    features = cv2.goodFeaturesToTrack(
        roi,
        maxCorners=20,
        qualityLevel=0.2,
        minDistance=5,
        blockSize=7,
    )
    if features is not None and len(features) > 0:
        features = features.reshape(-1, 2)
        features[:, 0] += x1
        features[:, 1] += y1
        # Prioriza puntos cercanos al punto elegido por el usuario
        px, py = float(punto[0]), float(punto[1])
        dist = np.hypot(features[:, 0] - px, features[:, 1] - py)
        orden = np.argsort(dist)[:12]
        return features[orden].reshape(-1, 1, 2).astype(np.float32)
    # Fallback: el punto exacto elegido
    return np.array([[[float(punto[0]), float(punto[1])]]], dtype=np.float32)


def rastrear_desplazamiento_vertical(
    ruta: str | Path,
    punto: tuple[float, float],
    frame_inicio: int = 0,
    frame_fin: int | None = None,
    radio_busqueda: int = 70,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Devuelve (tiempos_s, x_px, y_px, calidad_0a1) usando flujo óptico Lucas-Kanade."""
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {ruta}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        inicio = max(0, frame_inicio)
        fin = total - 1 if frame_fin is None else min(frame_fin, total - 1)
        if fin <= inicio:
            raise ValueError("El rango de frames seleccionado no es válido")

        cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("No se pudo leer el frame inicial para el seguimiento")

        prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        puntos = _inicializar_puntos(prev_gray, punto)
        lk_params = dict(
            winSize=(31, 31),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        tiempos = [inicio / fps]
        xs = [float(np.median(puntos[:, 0, 0]))]
        ys = [float(np.median(puntos[:, 0, 1]))]
        calidades = [1.0]
        ultimo_bueno = puntos.copy()
        frame_actual = inicio

        while frame_actual < fin:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_actual += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            nuevos, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, ultimo_bueno, None, **lk_params)
            if nuevos is None or status is None:
                buenos_nuevos = None
            else:
                mask = status.reshape(-1) == 1
                buenos_nuevos = nuevos[mask]

            if buenos_nuevos is None or len(buenos_nuevos) < 3:
                # Reintenta alrededor de la última posición conocida
                centro = (float(np.median(ultimo_bueno[:, 0, 0])), float(np.median(ultimo_bueno[:, 0, 1])))
                candidatos = _inicializar_puntos(gray, centro)
                nuevos2, status2, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, candidatos, None, **lk_params)
                if nuevos2 is not None and status2 is not None:
                    mask2 = status2.reshape(-1) == 1
                    buenos_nuevos = nuevos2[mask2]
                else:
                    buenos_nuevos = None

            if buenos_nuevos is None or len(buenos_nuevos) == 0:
                # Mantiene última posición pero marca baja calidad
                tiempos.append(frame_actual / fps)
                xs.append(xs[-1])
                ys.append(ys[-1])
                calidades.append(0.0)
                prev_gray = gray
                continue

            buenos_nuevos = buenos_nuevos.reshape(-1, 2)
            med_x = float(np.median(buenos_nuevos[:, 0]))
            med_y = float(np.median(buenos_nuevos[:, 1]))
            calidad = float(len(buenos_nuevos) / max(len(ultimo_bueno), 1))

            tiempos.append(frame_actual / fps)
            xs.append(med_x)
            ys.append(med_y)
            calidades.append(max(0.0, min(1.0, calidad)))

            # Refresca puntos alrededor de la posición actual para reducir deriva
            if frame_actual % 15 == 0 or len(buenos_nuevos) < 6:
                ultimo_bueno = _inicializar_puntos(gray, (med_x, med_y))
            else:
                ultimo_bueno = buenos_nuevos.reshape(-1, 1, 2).astype(np.float32)
            prev_gray = gray

        return tiempos, xs, ys, calidades
    finally:
        cap.release()


def _suavizar(signal: np.ndarray, fps: float) -> np.ndarray:
    n = len(signal)
    if n < 5:
        return signal
    # ventana ~0.25 s, impar y menor que n
    ventana = max(5, int(round(fps * 0.25)))
    if ventana % 2 == 0:
        ventana += 1
    if ventana >= n:
        ventana = n - 1 if (n - 1) % 2 == 1 else n - 2
    if ventana < 5:
        return signal
    return savgol_filter(signal, ventana, 2)


def detectar_repeticiones(
    tiempos_s: list[float],
    desplazamiento_cm: list[float],
    fps: float,
    min_rom_cm: float = 5.0,
    min_tiempo_s: float = 0.35,
) -> list[RepeticionVideo]:
    """Detecta repeticiones a partir de picos/valles del desplazamiento vertical.

    Cuenta la fase concéntrica (valle -> pico) como una repetición y calcula la
    velocidad media propulsiva como ROM / tiempo concéntrico.
    """
    t = np.asarray(tiempos_s, dtype=float)
    y = np.asarray(desplazamiento_cm, dtype=float)
    if len(t) < 10:
        return []
    y_s = _suavizar(y, fps)

    amplitud = float(np.nanmax(y_s) - np.nanmin(y_s))
    if amplitud < max(2.0, min_rom_cm * 0.4):
        return []

    distancia = max(5, int(round(fps * min_tiempo_s)))
    prominencia = max(1.5, amplitud * 0.25)
    picos, _ = find_peaks(y_s, distance=distancia, prominence=prominencia)
    valles, _ = find_peaks(-y_s, distance=distancia, prominence=prominencia)

    # Incluir extremos como candidatos (el inicio/fin suelen ser posiciones de reposo)
    candidatos_valles = list(int(v) for v in valles)
    candidatos_picos = list(int(p) for p in picos)
    for extremo in (0, len(y_s) - 1):
        if len(candidatos_valles) == 0 or min(abs(extremo - v) for v in candidatos_valles) > distancia // 2:
            # extremo es valle si está más cerca del mínimo local que del máximo
            ventana = slice(max(0, extremo - distancia), min(len(y_s), extremo + distancia + 1))
            tramo = y_s[ventana]
            if float(y_s[extremo]) <= float(np.min(tramo) + amplitud * 0.1):
                candidatos_valles.append(extremo)
        if len(candidatos_picos) == 0 or min(abs(extremo - p) for p in candidatos_picos) > distancia // 2:
            ventana = slice(max(0, extremo - distancia), min(len(y_s), extremo + distancia + 1))
            tramo = y_s[ventana]
            if float(y_s[extremo]) >= float(np.max(tramo) - amplitud * 0.1):
                candidatos_picos.append(extremo)
    valles = np.array(sorted(set(candidatos_valles)))
    picos = np.array(sorted(set(candidatos_picos)))

    if len(picos) == 0 or len(valles) == 0:
        return []

    reps: list[RepeticionVideo] = []
    ultimo_pico = -1
    for pico in picos:
        candidatos = [int(v) for v in valles if int(v) < int(pico) and int(v) > ultimo_pico]
        if not candidatos:
            continue
        valle = candidatos[-1]  # el valle más cercano antes del pico
        rom = float(y_s[pico] - y_s[valle])
        if rom < min_rom_cm:
            continue
        dt = float(t[pico] - t[valle])
        if dt < 0.15:  # descartamos detecciones espurias muy rápidas
            continue
        vmp = (rom / 100.0) / dt  # cm -> m, velocidad media concéntrica
        reps.append(
            RepeticionVideo(
                numero=len(reps) + 1,
                inicio_s=float(t[valle]),
                fin_s=float(t[pico]),
                duracion_concentrica_s=dt,
                desplazamiento_cm=rom,
                vmp_mps=vmp,
            )
        )
        ultimo_pico = int(pico)
    return reps


def analizar_video(
    ruta: str | Path,
    punto_seguimiento: tuple[float, float],
    punto_escala_a: tuple[float, float],
    punto_escala_b: tuple[float, float],
    distancia_escala_cm: float,
    frame_inicio: int = 0,
    frame_fin: int | None = None,
    direccion_subida: str = "arriba",
    min_rom_cm: float = 5.0,
    min_tiempo_s: float = 0.35,
) -> ResultadoVideo:
    """Procesa un video y devuelve desplazamiento, repeticiones y VMP aproximada."""
    info = leer_info_video(ruta)
    cm_por_px = calcular_cm_por_px(punto_escala_a, punto_escala_b, distancia_escala_cm)
    tiempos, _xs, ys, calidades = rastrear_desplazamiento_vertical(
        ruta, punto_seguimiento, frame_inicio=frame_inicio, frame_fin=frame_fin
    )

    y = np.asarray(ys, dtype=float)
    # En imagen, "arriba" real significa que y en pixeles disminuye.
    if direccion_subida == "arriba":
        desplazamiento_px = float(y[0]) - y
    else:
        desplazamiento_px = y - float(y[0])
    desplazamiento_cm = desplazamiento_px * cm_por_px

    # Normaliza para que el mínimo local del tramo analizado arranque cerca de 0
    desplazamiento_cm = desplazamiento_cm - float(np.min(desplazamiento_cm))
    desp_suave = _suavizar(desplazamiento_cm, info.fps)

    dt = np.gradient(np.asarray(tiempos, dtype=float))
    dt[dt == 0] = np.nan
    velocidad_cm_s = np.gradient(desp_suave) / dt
    velocidad_mps = np.nan_to_num(velocidad_cm_s / 100.0, nan=0.0).tolist()

    reps = detectar_repeticiones(
        tiempos, desp_suave.tolist(), info.fps, min_rom_cm=min_rom_cm, min_tiempo_s=min_tiempo_s
    )

    advertencias: list[str] = []
    if np.mean(calidades) < 0.55:
        advertencias.append(
            "Seguimiento inestable (baja calidad media). Marca un punto con más contraste o recorta mejor el tramo."
        )
    if len(reps) == 0:
        advertencias.append(
            "No se detectaron repeticiones. Ajusta el tramo, la dirección de subida o el ROM mínimo."
        )
    if info.duracion_s > 0 and (frame_fin is None and frame_inicio == 0) and info.duracion_s > 120:
        advertencias.append("Video largo: conviene analizar un tramo concreto para mayor precisión.")

    fin_real = info.frame_count - 1 if frame_fin is None else min(frame_fin, info.frame_count - 1)
    return ResultadoVideo(
        info=info,
        frame_inicio=frame_inicio,
        frame_fin=fin_real,
        cm_por_px=cm_por_px,
        direccion_subida=direccion_subida,
        tiempos_s=[float(x) for x in tiempos],
        desplazamiento_cm=[float(x) for x in desp_suave],
        velocidad_mps=[float(x) for x in velocidad_mps],
        repeticiones=reps,
        advertencias=advertencias,
    )


def resumen_repeticiones(resultado: ResultadoVideo) -> list[dict]:
    return [
        {
            "rep": r.numero,
            "inicio_s": round(r.inicio_s, 3),
            "fin_s": round(r.fin_s, 3),
            "duracion_concentrica_s": round(r.duracion_concentrica_s, 3),
            "desplazamiento_cm": round(r.desplazamiento_cm, 2),
            "vmp_mps": round(r.vmp_mps, 4),
        }
        for r in resultado.repeticiones
    ]
