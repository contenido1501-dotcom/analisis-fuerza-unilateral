#!/usr/bin/env python3
"""App local de análisis de fuerza unilateral (video + informe + gráficos).

Ejecutar:
    streamlit run app.py

Flujo:
1) Subir video(s) y marcar escala + punto de seguimiento.
2) La app detecta repeticiones y estima VMP (velocidad media propulsiva) en la fase concéntrica.
3) Confirmar cargas/reps y agregar a las tablas (1RM, F-V, tonelaje).
4) Generar informe y gráficos, y descargar el paquete ZIP.
"""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from analisis_fuerza_unilateral import (
    DatosEntrada,
    analizar,
    estimar_1rm,
    generar_graficas,
    normalizar_pierna,
    renderizar_markdown,
)
from video_analisis import analizar_video, extraer_frame, leer_info_video, resumen_repeticiones

st.set_page_config(page_title="Análisis Fuerza Unilateral", page_icon="🏋️", layout="wide")


# ---------------------------------------------------------------------------
# Estado
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "atleta": "Gamarra Daniel",
        "fecha": date.today().isoformat(),
        "formula": "epley",
        "umbral_alerta": 10.0,
        "umbral_riesgo": 15.0,
        "masa_corporal": 0.0,
        "fraccion_masa": 0.0,
        "pruebas_1rm": [
            {
                "prueba": "Sentadilla unilateral",
                "carga_izq_kg": 0.0,
                "reps_izq": 1,
                "carga_der_kg": 0.0,
                "reps_der": 1,
                "formula": "epley",
            }
        ],
        "perfil_fv": [],
        "tonelaje": [],
        "ultimo_resultado_video": None,
        "ultimo_video_nombre": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _df(data: list[dict], columns: list[str]) -> pd.DataFrame:
    if not data:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(data)
    for c in columns:
        if c not in df.columns:
            df[c] = "" if c in {"sesion", "ejercicio", "prueba", "formula"} else 0.0
    return df[columns]


def _guardar_upload(upload) -> str:
    sufijo = Path(upload.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=sufijo)
    tmp.write(upload.getbuffer())
    tmp.close()
    return tmp.name


def _dibujar_puntos(frame_bgr: np.ndarray, punto, escala_a, escala_b) -> np.ndarray:
    img = frame_bgr.copy()
    def dot(pt, color, label):
        x, y = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(img, (x, y), 8, color, -1)
        cv2.circle(img, (x, y), 10, (255, 255, 255), 2)
        cv2.putText(img, label, (x + 12, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    dot(punto, (0, 200, 255), "Seguimiento")
    dot(escala_a, (255, 120, 0), "A")
    dot(escala_b, (255, 120, 0), "B")
    cv2.line(img, (int(escala_a[0]), int(escala_a[1])), (int(escala_b[0]), int(escala_b[1])), (255, 120, 0), 2)
    return img


def _fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt_close(fig)
    return buf.getvalue()


def plt_close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


def _grafico_desplazamiento(resultado) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(resultado.tiempos_s, resultado.desplazamiento_cm, color="#1f77b4", linewidth=1.8, label="Desplazamiento (cm)")
    for rep in resultado.repeticiones:
        ax.axvspan(rep.inicio_s, rep.fin_s, color="#2ca02c", alpha=0.12)
        ax.scatter([rep.fin_s], [rep.desplazamiento_cm + min(resultado.desplazamiento_cm)], color="#d62728", s=18)
        ax.text(rep.fin_s, max(resultado.desplazamiento_cm) * 0.95, str(rep.numero), ha="center", fontsize=8, color="#d62728")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Desplazamiento vertical (cm)")
    ax.set_title("Seguimiento del movimiento y repeticiones detectadas")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_to_png_bytes(fig)


def _construir_datos() -> DatosEntrada:
    datos = DatosEntrada(
        atleta=st.session_state.atleta.strip() or "Atleta",
        fecha=str(st.session_state.fecha),
        formula_1rm=st.session_state.formula,
        umbral_alerta_pct=float(st.session_state.umbral_alerta),
        umbral_riesgo_pct=float(st.session_state.umbral_riesgo),
        masa_corporal_kg=float(st.session_state.masa_corporal),
        fraccion_peso_corporal=float(st.session_state.fraccion_masa),
    )

    # 1RM
    pruebas = []
    for row in st.session_state.pruebas_1rm:
        prueba = str(row.get("prueba", "")).strip() or "1RM"
        ci = float(row.get("carga_izq_kg") or 0)
        cd = float(row.get("carga_der_kg") or 0)
        ri = int(row.get("reps_izq") or 1)
        rd = int(row.get("reps_der") or 1)
        formula = str(row.get("formula") or datos.formula_1rm)
        if ci > 0 and cd > 0:
            pruebas.append({
                "prueba": prueba,
                "izquierda": {"carga_kg": ci, "repeticiones": ri, "formula": formula},
                "derecha": {"carga_kg": cd, "repeticiones": rd, "formula": formula},
            })
    datos.pruebas_1rm = pruebas

    # FV
    fv = []
    for row in st.session_state.perfil_fv:
        carga = float(row.get("carga_kg") or 0)
        vi = float(row.get("vmp_izq") or 0)
        vd = float(row.get("vmp_der") or 0)
        if carga > 0 and vi > 0 and vd > 0:
            fv.append({"carga_kg": carga, "vmp_izq": vi, "vmp_der": vd})
    datos.perfil_fv = sorted(fv, key=lambda x: x["carga_kg"])

    # Tonelaje
    ton = []
    for row in st.session_state.tonelaje:
        series = float(row.get("series") or 0)
        reps = float(row.get("repeticiones") or 0)
        pi = float(row.get("peso_izq_kg") or 0)
        pd = float(row.get("peso_der_kg") or 0)
        if series > 0 and reps > 0 and (pi > 0 or pd > 0):
            ton.append({
                "sesion": str(row.get("sesion", "")),
                "ejercicio": str(row.get("ejercicio", "")),
                "series": series,
                "repeticiones": reps,
                "peso_izq_kg": pi,
                "peso_der_kg": pd,
            })
    datos.tonelaje = ton
    return datos


def _armar_zip(informe_md: str, datos: DatosEntrada, graficos: dict[str, bytes], extra: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        nombre = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in datos.atleta).strip("_") or "atleta"
        carpeta = f"Informe_{nombre}"
        z.writestr(f"{carpeta}/informe.md", informe_md)
        z.writestr(f"{carpeta}/datos.json", json.dumps({
            "atleta": datos.atleta,
            "fecha": datos.fecha,
            "formula_1rm": datos.formula_1rm,
            "umbral_alerta_pct": datos.umbral_alerta_pct,
            "umbral_riesgo_pct": datos.umbral_riesgo_pct,
            "masa_corporal_kg": datos.masa_corporal_kg,
            "fraccion_peso_corporal": datos.fraccion_peso_corporal,
            "pruebas_1rm": datos.pruebas_1rm,
            "perfil_fv": datos.perfil_fv,
            "tonelaje": datos.tonelaje,
        }, ensure_ascii=False, indent=2))
        for nombre_archivo, contenido in graficos.items():
            z.writestr(f"{carpeta}/{nombre_archivo}", contenido)
        for nombre_archivo, contenido in (extra or {}).items():
            z.writestr(f"{carpeta}/{nombre_archivo}", contenido)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

_init_state()
st.title("🏋️ Análisis de Fuerza Unilateral")
st.caption("Subí un video, calibrá la escala, detectá repeticiones/VMP y generá el informe con gráficos (1RM, LSI, F-V, tonelaje).")

with st.sidebar:
    st.header("Configuración")
    st.session_state.atleta = st.text_input("Atleta", st.session_state.atleta)
    st.session_state.fecha = st.text_input("Fecha", st.session_state.fecha)
    st.session_state.formula = st.selectbox("Fórmula 1RM", ["epley", "brzycki", "lombardi", "oconner", "wathen"],
                                            index=["epley", "brzycki", "lombardi", "oconner", "wathen"].index(st.session_state.formula))
    st.session_state.umbral_alerta = st.number_input("Umbral alerta (%)", min_value=1.0, max_value=40.0, value=float(st.session_state.umbral_alerta), step=0.5)
    st.session_state.umbral_riesgo = st.number_input("Umbral riesgo alto (%)", min_value=1.0, max_value=60.0, value=float(st.session_state.umbral_riesgo), step=0.5)
    st.session_state.masa_corporal = st.number_input("Masa corporal (kg, opcional)", min_value=0.0, value=float(st.session_state.masa_corporal), step=0.5)
    st.session_state.fraccion_masa = st.number_input("Fracción masa corporal (0-1)", min_value=0.0, max_value=1.0, value=float(st.session_state.fraccion_masa), step=0.05)
    st.divider()
    st.markdown("**Nota profesional**")
    st.info("La VMP medida por video es una estimación (depende de cámara lateral fija, encuadre perpendicular y buena calibración). La comparación entre piernas es válida si ambas se filman en las mismas condiciones.")

tab_video, tab_datos, tab_informe = st.tabs(["📹 Analizar video", "📋 Datos", "📊 Informe y gráficos"])


# ---------------------------------------------------------------------------
# TAB VIDEO
# ---------------------------------------------------------------------------
with tab_video:
    st.subheader("1) Subir video y calibrar")
    upload = st.file_uploader("Video (MP4/MOV/AVI)", type=["mp4", "mov", "avi", "mkv", "m4v"])

    if upload is not None:
        if st.session_state.ultimo_video_nombre != upload.name:
            st.session_state.ultimo_video_nombre = upload.name
            st.session_state["video_tmp_path"] = _guardar_upload(upload)
            st.session_state.pop("ultimo_resultado_video", None)

        ruta_video = st.session_state["video_tmp_path"]
        info = leer_info_video(ruta_video)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("FPS", f"{info.fps:.2f}")
        c2.metric("Frames", info.frame_count)
        c3.metric("Duración", f"{info.duracion_s:.2f} s")
        c4.metric("Resolución", f"{info.width}×{info.height}")

        col_cfg, col_preview = st.columns([1, 1])
        with col_cfg:
            frame_idx = st.slider("Frame de referencia", 0, max(0, info.frame_count - 1), min(10, max(0, info.frame_count - 1)))
            frame_inicio = st.number_input("Frame inicio análisis", min_value=0, max_value=max(0, info.frame_count - 1), value=0)
            frame_fin = st.number_input("Frame fin análisis (0 = hasta el final)", min_value=0, max_value=max(0, info.frame_count - 1), value=0)
            direccion = st.selectbox("Dirección de la fase concéntrica (subida)", ["arriba", "abajo"], index=0,
                                     help="Usá 'arriba' cuando el punto seguido sube en pantalla durante la fase concéntrica (lo habitual).")
            st.markdown("**Punto a seguir** (barra/mancuerna/hombro)")
            px = st.slider("Punto seguimiento X", 0, max(1, info.width - 1), int(info.width * 0.5))
            py = st.slider("Punto seguimiento Y", 0, max(1, info.height - 1), int(info.height * 0.55))
            st.markdown("**Escala real** (dos puntos sobre un objeto de medida conocida)")
            ax = st.slider("Escala A X", 0, max(1, info.width - 1), int(info.width * 0.2))
            ay = st.slider("Escala A Y", 0, max(1, info.height - 1), int(info.height * 0.7))
            bx = st.slider("Escala B X", 0, max(1, info.width - 1), int(info.width * 0.2))
            by = st.slider("Escala B Y", 0, max(1, info.height - 1), int(info.height * 0.3))
            distancia_cm = st.number_input("Distancia real A-B (cm)", min_value=1.0, value=45.0, step=0.5,
                                           help="Ej.: diámetro disco olímpico = 45 cm, largo barra olímpica = 220 cm, o una regla.")
            min_rom_cm = st.number_input("ROM mínimo para contar repetición (cm)", min_value=1.0, value=10.0, step=0.5)
            min_tiempo_s = st.number_input("Tiempo mínimo concéntrico (s)", min_value=0.1, value=0.30, step=0.05)

        frame = extraer_frame(ruta_video, frame_idx)
        preview = _dibujar_puntos(frame, (px, py), (ax, ay), (bx, by))
        with col_preview:
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Frame de referencia con punto de seguimiento y escala", use_container_width=True)
            st.caption("Ajustá los sliders hasta que el punto amarillo quede sobre la barra/mancuerna y la línea azul cubra una distancia real conocida.")

        st.subheader("2) Procesar video")
        if st.button("Analizar video", type="primary"):
            fin = None if int(frame_fin) == 0 else int(frame_fin)
            try:
                with st.spinner("Analizando video (seguimiento óptico + detección de repeticiones)..."):
                    resultado = analizar_video(
                        ruta_video,
                        punto_seguimiento=(px, py),
                        punto_escala_a=(ax, ay),
                        punto_escala_b=(bx, by),
                        distancia_escala_cm=float(distancia_cm),
                        frame_inicio=int(frame_inicio),
                        frame_fin=fin,
                        direccion_subida=direccion,
                        min_rom_cm=float(min_rom_cm),
                        min_tiempo_s=float(min_tiempo_s),
                    )
                st.session_state.ultimo_resultado_video = resultado
            except Exception as e:
                st.error(f"No se pudo analizar el video: {e}")

        resultado = st.session_state.get("ultimo_resultado_video")
        if resultado is not None:
            for adv in resultado.advertencias:
                st.warning(adv)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Repeticiones detectadas", resultado.n_reps)
            m2.metric("VMP promedio", f"{resultado.vmp_promedio:.3f} m/s")
            m3.metric("VMP mejor rep", f"{resultado.vmp_mejor:.3f} m/s")
            m4.metric("ROM promedio", f"{resultado.rom_promedio_cm:.1f} cm")

            st.image(_grafico_desplazamiento(resultado), caption="Desplazamiento y repeticiones detectadas", use_container_width=True)

            reps_df = pd.DataFrame(resumen_repeticiones(resultado))
            if not reps_df.empty:
                st.dataframe(reps_df, use_container_width=True, hide_index=True)
            else:
                st.info("No se detectaron repeticiones. Revisá punto de seguimiento, escala, dirección y ROM mínimo.")

            st.subheader("3) Agregar resultado a los datos del informe")
            st.caption("Confirmá los datos de esta serie. El video aporta reps/VMP; la carga (kg) la definís vos.")
            a, b, c, d, e = st.columns(5)
            ejercicio = a.text_input("Ejercicio", value="Sentadilla unilateral", key="v_ejercicio")
            pierna_ui = b.selectbox("Pierna", ["izquierda", "derecha"], key="v_pierna")
            carga_kg = c.number_input("Carga (kg)", min_value=0.0, value=40.0, step=0.5, key="v_carga")
            series_n = d.number_input("Series", min_value=1, value=1, step=1, key="v_series")
            reps_n = e.number_input("Repeticiones", min_value=1, value=max(1, resultado.n_reps), step=1, key="v_reps")

            vmp_usar = st.number_input(
                "VMP a usar para perfil F-V (m/s)",
                min_value=0.0,
                value=float(round(resultado.vmp_promedio, 4)) if resultado.vmp_promedio > 0 else 0.0,
                step=0.001,
                format="%.4f",
                key="v_vmp",
                help="Por defecto usa el promedio de las repeticiones detectadas. Podés corregirlo si hace falta.",
            )
            sesion = st.text_input("Sesión / etiqueta", value=f"Video {upload.name}", key="v_sesion")

            col_add1, col_add2, col_add3 = st.columns(3)
            if col_add1.button("Agregar a perfil F-V"):
                if carga_kg <= 0 or vmp_usar <= 0:
                    st.error("Para F-V se necesita carga > 0 y VMP > 0.")
                else:
                    filas = list(st.session_state.perfil_fv)
                    existente = next((r for r in filas if abs(float(r.get("carga_kg", 0)) - float(carga_kg)) < 1e-6), None)
                    if existente is None:
                        existente = {"carga_kg": float(carga_kg), "vmp_izq": 0.0, "vmp_der": 0.0}
                        filas.append(existente)
                    existente["vmp_izq" if pierna_ui == "izquierda" else "vmp_der"] = float(vmp_usar)
                    st.session_state.perfil_fv = sorted(filas, key=lambda x: float(x["carga_kg"]))
                    st.success(f"Punto F-V agregado/actualizado: {carga_kg} kg, {pierna_ui}, VMP {vmp_usar:.3f} m/s.")

            if col_add2.button("Agregar a tonelaje"):
                if carga_kg <= 0:
                    st.error("Para tonelaje se necesita carga > 0.")
                else:
                    filas = list(st.session_state.tonelaje)
                    existente = next((r for r in filas if r.get("sesion") == sesion and r.get("ejercicio") == ejercicio
                                      and float(r.get("series", 0)) == float(series_n) and float(r.get("repeticiones", 0)) == float(reps_n)), None)
                    if existente is None:
                        existente = {"sesion": sesion, "ejercicio": ejercicio, "series": float(series_n), "repeticiones": float(reps_n),
                                     "peso_izq_kg": 0.0, "peso_der_kg": 0.0}
                        filas.append(existente)
                    clave = "peso_izq_kg" if pierna_ui == "izquierda" else "peso_der_kg"
                    existente[clave] = float(carga_kg)
                    st.session_state.tonelaje = filas
                    st.success(f"Tonelaje agregado/actualizado para {pierna_ui}.")

            if col_add3.button("Agregar a 1RM / RM estimada"):
                if carga_kg <= 0:
                    st.error("Para 1RM se necesita carga > 0.")
                else:
                    filas = list(st.session_state.pruebas_1rm)
                    existente = next((r for r in filas if r.get("prueba") == ejercicio), None)
                    if existente is None:
                        existente = {"prueba": ejercicio, "carga_izq_kg": 0.0, "reps_izq": 1, "carga_der_kg": 0.0, "reps_der": 1, "formula": st.session_state.formula}
                        filas.append(existente)
                    if pierna_ui == "izquierda":
                        existente["carga_izq_kg"] = float(carga_kg)
                        existente["reps_izq"] = int(reps_n)
                    else:
                        existente["carga_der_kg"] = float(carga_kg)
                        existente["reps_der"] = int(reps_n)
                    existente["formula"] = st.session_state.formula
                    st.session_state.pruebas_1rm = filas
                    rm = estimar_1rm(carga_kg, int(reps_n), st.session_state.formula)
                    st.success(f"1RM/RM estimada ({st.session_state.formula}) para {pierna_ui}: {rm:.2f} kg (carga {carga_kg} × {reps_n}).")
    else:
        st.info("Subí un video lateral (idealmente cámara fija y perpendicular al movimiento) para empezar.")


# ---------------------------------------------------------------------------
# TAB DATOS
# ---------------------------------------------------------------------------
with tab_datos:
    st.subheader("Datos del análisis")
    st.caption("Podés completar o corregir manualmente. Las filas con ceros se ignoran al generar el informe.")

    st.markdown("### 1RM / RM estimada")
    rm_df = _df(st.session_state.pruebas_1rm, ["prueba", "carga_izq_kg", "reps_izq", "carga_der_kg", "reps_der", "formula"])
    rm_edit = st.data_editor(rm_df, num_rows="dynamic", use_container_width=True, key="ed_rm",
                             column_config={
                                 "prueba": st.column_config.TextColumn("Prueba"),
                                 "carga_izq_kg": st.column_config.NumberColumn("Carga izq (kg)", min_value=0.0, step=0.5),
                                 "reps_izq": st.column_config.NumberColumn("Reps izq", min_value=1, step=1),
                                 "carga_der_kg": st.column_config.NumberColumn("Carga der (kg)", min_value=0.0, step=0.5),
                                 "reps_der": st.column_config.NumberColumn("Reps der", min_value=1, step=1),
                                 "formula": st.column_config.SelectboxColumn("Fórmula", options=["epley", "brzycki", "lombardi", "oconner", "wathen"]),
                             })
    st.session_state.pruebas_1rm = rm_edit.fillna({"prueba": "", "formula": st.session_state.formula, "carga_izq_kg": 0, "carga_der_kg": 0, "reps_izq": 1, "reps_der": 1}).to_dict("records")

    st.markdown("### Perfil Fuerza-Velocidad (carga y VMP por pierna)")
    fv_df = _df(st.session_state.perfil_fv, ["carga_kg", "vmp_izq", "vmp_der"])
    fv_edit = st.data_editor(fv_df, num_rows="dynamic", use_container_width=True, key="ed_fv",
                             column_config={
                                 "carga_kg": st.column_config.NumberColumn("Carga (kg)", min_value=0.0, step=0.5),
                                 "vmp_izq": st.column_config.NumberColumn("VMP izq (m/s)", min_value=0.0, step=0.01, format="%.3f"),
                                 "vmp_der": st.column_config.NumberColumn("VMP der (m/s)", min_value=0.0, step=0.01, format="%.3f"),
                             })
    st.session_state.perfil_fv = fv_edit.fillna(0).to_dict("records")

    st.markdown("### Tonelaje / volumen")
    ton_df = _df(st.session_state.tonelaje, ["sesion", "ejercicio", "series", "repeticiones", "peso_izq_kg", "peso_der_kg"])
    ton_edit = st.data_editor(ton_df, num_rows="dynamic", use_container_width=True, key="ed_ton",
                              column_config={
                                  "sesion": st.column_config.TextColumn("Sesión"),
                                  "ejercicio": st.column_config.TextColumn("Ejercicio"),
                                  "series": st.column_config.NumberColumn("Series", min_value=0.0, step=1.0),
                                  "repeticiones": st.column_config.NumberColumn("Reps", min_value=0.0, step=1.0),
                                  "peso_izq_kg": st.column_config.NumberColumn("Peso izq (kg)", min_value=0.0, step=0.5),
                                  "peso_der_kg": st.column_config.NumberColumn("Peso der (kg)", min_value=0.0, step=0.5),
                              })
    st.session_state.tonelaje = ton_edit.fillna({"sesion": "", "ejercicio": "", "series": 0, "repeticiones": 0, "peso_izq_kg": 0, "peso_der_kg": 0}).to_dict("records")

    st.divider()
    colA, colB = st.columns(2)
    with colA:
        if st.button("Cargar demo Gamarra Daniel"):
            demo_path = Path(__file__).resolve().parent / "Gamarra_Daniel" / "datos_gamarra_daniel.json"
            if demo_path.exists():
                data = json.loads(demo_path.read_text(encoding="utf-8"))
                st.session_state.atleta = data.get("atleta", "Gamarra Daniel")
                st.session_state.fecha = data.get("fecha", st.session_state.fecha)
                st.session_state.formula = data.get("formula_1rm", "epley")
                st.session_state.umbral_alerta = float(data.get("umbral_alerta_pct", 10.0))
                st.session_state.umbral_riesgo = float(data.get("umbral_riesgo_pct", 15.0))
                st.session_state.masa_corporal = float(data.get("masa_corporal_kg", 0.0))
                st.session_state.fraccion_masa = float(data.get("fraccion_peso_corporal", 0.0))
                filas_rm = []
                for p in data.get("pruebas_1rm", []):
                    filas_rm.append({
                        "prueba": p.get("prueba", ""),
                        "carga_izq_kg": p["izquierda"]["carga_kg"],
                        "reps_izq": p["izquierda"].get("repeticiones", 1),
                        "carga_der_kg": p["derecha"]["carga_kg"],
                        "reps_der": p["derecha"].get("repeticiones", 1),
                        "formula": p["izquierda"].get("formula") or data.get("formula_1rm", "epley"),
                    })
                st.session_state.pruebas_1rm = filas_rm
                st.session_state.perfil_fv = data.get("perfil_fv", [])
                st.session_state.tonelaje = data.get("tonelaje", [])
                st.success("Demo cargado. Andá a 'Informe y gráficos'.")
                st.rerun()
            else:
                st.error("No se encontró el JSON de demo.")
    with colB:
        if st.button("Limpiar datos"):
            st.session_state.pruebas_1rm = []
            st.session_state.perfil_fv = []
            st.session_state.tonelaje = []
            st.rerun()


# ---------------------------------------------------------------------------
# TAB INFORME
# ---------------------------------------------------------------------------
with tab_informe:
    st.subheader("Generar informe y gráficos")
    datos = _construir_datos()
    faltantes = []
    if not datos.pruebas_1rm:
        faltantes.append("1RM/RM")
    if not datos.perfil_fv:
        faltantes.append("perfil F-V")
    if not datos.tonelaje:
        faltantes.append("tonelaje")
    if faltantes:
        st.warning("Faltan datos para: " + ", ".join(faltantes) + ". Podés generar igual con lo que haya.")

    if st.button("Generar informe", type="primary"):
        try:
            informe = analizar(datos)
        except Exception as e:
            st.error(f"Error al calcular el informe: {e}")
            st.stop()

        md = renderizar_markdown(informe)
        st.session_state["ultimo_md"] = md
        st.session_state["ultimo_informe"] = informe
        st.session_state["ultimos_datos"] = datos

    md = st.session_state.get("ultimo_md")
    informe = st.session_state.get("ultimo_informe")
    datos_guardados = st.session_state.get("ultimos_datos")

    if md and informe and datos_guardados:
        # Gráficos
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from analisis_fuerza_unilateral import graficar_perfil_fv, graficar_lsi, graficar_resumen

        graficos: dict[str, bytes] = {}
        errores_graficos = []

        # Resumen siempre
        try:
            buf = io.BytesIO()
            # graficar_resumen guarda a ruta; usamos temp
            import tempfile, os
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "grafico_resumen.png"
                graficar_resumen(informe, p)
                graficos["grafico_resumen.png"] = p.read_bytes()
        except Exception as e:
            errores_graficos.append(f"Resumen: {e}")

        if informe.resultado_fv.puntos:
            try:
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / "grafico_perfil_fv.png"
                    graficar_perfil_fv(informe, p)
                    graficos["grafico_perfil_fv.png"] = p.read_bytes()
            except Exception as e:
                errores_graficos.append(f"Perfil F-V: {e}")

        if informe.todos_lsi:
            try:
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / "grafico_lsi.png"
                    graficar_lsi(informe, p)
                    graficos["grafico_lsi.png"] = p.read_bytes()
            except Exception as e:
                errores_graficos.append(f"LSI: {e}")

        for err in errores_graficos:
            st.warning(f"No se pudo generar gráfico ({err})")

        # Mostrar
        st.markdown("### Gráficos")
        cols = st.columns(len(graficos) if graficos else 1)
        for i, (nombre, contenido) in enumerate(graficos.items()):
            with cols[i % len(cols)]:
                st.image(contenido, caption=nombre, use_container_width=True)

        st.markdown("### Alertas")
        if informe.alertas:
            for a_msg in informe.alertas:
                st.error(a_msg)
        else:
            st.success("Sin alertas: ninguna métrica supera el umbral configurado.")

        st.markdown("### Informe")
        st.markdown(md)

        extra = {}
        resultado_video = st.session_state.get("ultimo_resultado_video")
        if resultado_video is not None:
            extra["video_repeticiones.json"] = json.dumps({
                "video": resultado_video.info.ruta,
                "fps": resultado_video.info.fps,
                "cm_por_px": resultado_video.cm_por_px,
                "direccion_subida": resultado_video.direccion_subida,
                "vmp_promedio_mps": resultado_video.vmp_promedio,
                "repeticiones": resumen_repeticiones(resultado_video),
                "advertencias": resultado_video.advertencias,
            }, ensure_ascii=False, indent=2).encode("utf-8")

        zip_bytes = _armar_zip(md, datos_guardados, graficos, extra)
        nombre_base = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in datos_guardados.atleta).strip("_") or "atleta"

        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Descargar paquete ZIP", data=zip_bytes,
                           file_name=f"informe_{nombre_base}.zip", mime="application/zip", use_container_width=True)
        d2.download_button("⬇️ Descargar informe (.md)", data=md.encode("utf-8"),
                           file_name=f"informe_{nombre_base}.md", mime="text/markdown", use_container_width=True)
        d3.download_button("⬇️ Descargar datos (.json)", data=json.dumps({
            "atleta": datos_guardados.atleta, "fecha": datos_guardados.fecha,
            "formula_1rm": datos_guardados.formula_1rm,
            "umbral_alerta_pct": datos_guardados.umbral_alerta_pct,
            "umbral_riesgo_pct": datos_guardados.umbral_riesgo_pct,
            "masa_corporal_kg": datos_guardados.masa_corporal_kg,
            "fraccion_peso_corporal": datos_guardados.fraccion_peso_corporal,
            "pruebas_1rm": datos_guardados.pruebas_1rm,
            "perfil_fv": datos_guardados.perfil_fv,
            "tonelaje": datos_guardados.tonelaje,
        }, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"datos_{nombre_base}.json", mime="application/json", use_container_width=True)
    else:
        st.info("Completá los datos (o analizá un video) y pulsá 'Generar informe'.")
