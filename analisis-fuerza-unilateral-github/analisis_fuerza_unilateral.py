#!/usr/bin/env python3
"""Análisis de fuerza unilateral: 1RM/RM estimada, LSI, perfil F-V y tonelaje.

Uso rápido:
    python analisis_fuerza_unilateral.py --demo
    python analisis_fuerza_unilateral.py --json datos_ejemplo.json --salida informe.md
    python analisis_fuerza_unilateral.py --csv-dir datos_ejemplo --grafica perfil_fv.png

Dependencias: solo biblioteca estándar para los cálculos e informes.
Matplotlib es opcional y únicamente se usa al pedir --grafica.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

Pierna = Literal["izquierda", "derecha"]
Formula1RM = Literal["epley", "brzycki", "lombardi", "oconner", "wathen"]

GRAVEDAD = 9.81
UMBRAL_ALERTA_PCT = 10.0
UMBRAL_RIESGO_PCT = 15.0


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def fmt(valor: float, decimales: int = 2) -> str:
    """Formatea con coma decimal para los informes en español."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def normalizar_pierna(texto: str) -> Pierna:
    """Acepta izq/I/izquierda/left y der/D/derecha/right."""
    t = texto.strip().lower()
    if t in {"izquierda", "izq", "i", "left", "l", "pi"}:
        return "izquierda"
    if t in {"derecha", "der", "d", "right", "r", "pd"}:
        return "derecha"
    raise ValueError(f"Pierna no reconocida: {texto!r} (usa 'izquierda' o 'derecha')")


def _numero(valor, nombre: str, minimo: float = 0.0, estricto: bool = True) -> float:
    try:
        x = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nombre} debe ser numérico, se recibió {valor!r}") from exc
    if not math.isfinite(x):
        raise ValueError(f"{nombre} debe ser finito")
    if estricto and x <= minimo:
        raise ValueError(f"{nombre} debe ser > {minimo}, se recibió {x}")
    if not estricto and x < minimo:
        raise ValueError(f"{nombre} debe ser >= {minimo}, se recibió {x}")
    return x


# ---------------------------------------------------------------------------
# 1RM directa o estimada
# ---------------------------------------------------------------------------

def estimar_1rm(
    carga_kg: float,
    repeticiones: int = 1,
    formula: Formula1RM = "epley",
) -> float:
    """Estima el 1RM a partir de una carga submáxima y sus repeticiones.

    Para repeticiones == 1 el resultado es la propia carga levantada (1RM directa).
    Fórmulas admitidas: epley, brzycki, lombardi, oconner, wathen.
    """
    carga = _numero(carga_kg, "carga_kg")
    reps = int(_numero(repeticiones, "repeticiones", minimo=1, estricto=False))
    if reps == 0:
        raise ValueError("repeticiones debe ser >= 1")
    if reps == 1:
        return carga

    f = formula.lower().strip()
    if f == "epley":
        valor = carga * (1 + reps / 30)
    elif f == "brzycki":
        if reps >= 37:
            raise ValueError("Brzycki no es válida para 37 o más repeticiones")
        valor = carga * 36 / (37 - reps)
    elif f == "lombardi":
        valor = carga * (reps ** 0.10)
    elif f == "oconner":
        valor = carga * (1 + reps / 40)
    elif f == "wathen":
        valor = 100 * carga / (48.8 + 53.8 * math.exp(-0.075 * reps))
    else:
        raise ValueError(f"Fórmula de 1RM desconocida: {formula!r}")

    if reps > 10:
        print(
            f"Aviso: estimar 1RM desde {reps} repeticiones reduce la precisión "
            "(se recomienda <= 10 RM).",
            file=sys.stderr,
        )
    return valor


# ---------------------------------------------------------------------------
# LSI y clasificación de asimetría
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LSIResult:
    """Limb Symmetry Index y diferencia bilateral derivada."""

    lsi: float               # pierna débil / pierna fuerte * 100
    asimetria_pct: float     # 100 - LSI = (fuerte - débil) / fuerte * 100
    pierna_debil: Pierna
    pierna_fuerte: Pierna
    valor_izq: float
    valor_der: float
    diferencia_abs: float    # valor fuerte - valor débil
    nivel: str               # clasificación de riesgo

    def __str__(self) -> str:
        return (
            f"LSI {fmt(self.lsi)}% | asimetría {fmt(self.asimetria_pct)}% "
            f"({self.pierna_debil} débil) | {self.nivel}"
        )


def clasificar_asimetria(
    asimetria_pct: float,
    umbral_alerta: float = UMBRAL_ALERTA_PCT,
    umbral_riesgo: float = UMBRAL_RIESGO_PCT,
) -> str:
    if asimetria_pct > umbral_riesgo:
        return f"Riesgo alto (>{fmt(umbral_riesgo, 0)}%)"
    if asimetria_pct > umbral_alerta:
        return f"Riesgo moderado ({fmt(umbral_alerta, 0)}-{fmt(umbral_riesgo, 0)}%)"
    return f"Sin riesgo relevante (≤{fmt(umbral_alerta, 0)}%)"


def calcular_lsi(
    valor_izq: float,
    valor_der: float,
    umbral_alerta: float = UMBRAL_ALERTA_PCT,
    umbral_riesgo: float = UMBRAL_RIESGO_PCT,
) -> LSIResult:
    """LSI = (pierna más débil / pierna más fuerte) * 100."""
    izq = _numero(valor_izq, "valor_izquierda", estricto=False)
    der = _numero(valor_der, "valor_derecha", estricto=False)
    if izq == 0 and der == 0:
        raise ValueError("Ambas piernas tienen valor 0; no se puede calcular el LSI")

    if izq <= der:
        debil, fuerte = "izquierda", "derecha"
        lsi = izq / der * 100
        diferencia = der - izq
    else:
        debil, fuerte = "derecha", "izquierda"
        lsi = der / izq * 100
        diferencia = izq - der

    asimetria = 100 - lsi
    return LSIResult(
        lsi=lsi,
        asimetria_pct=asimetria,
        pierna_debil=debil,
        pierna_fuerte=fuerte,
        valor_izq=izq,
        valor_der=der,
        diferencia_abs=diferencia,
        nivel=clasificar_asimetria(asimetria, umbral_alerta, umbral_riesgo),
    )


# ---------------------------------------------------------------------------
# Perfil Fuerza-Velocidad
# ---------------------------------------------------------------------------

def potencia_w(
    carga_kg: float,
    vmp_mps: float,
    gravedad: float = GRAVEDAD,
    masa_corporal_kg: float = 0.0,
    fraccion_peso_corporal: float = 0.0,
) -> float:
    """Potencia media propulsiva: P = F * VMP, con F = masa efectiva * g.

    `fraccion_peso_corporal` permite incluir parte del peso corporal (p. ej. 0.25
    en saltos con barra); en mancuernas o prensa se deja en 0.
    """
    masa_efectiva = _numero(carga_kg, "carga_kg", estricto=False) + (
        _numero(masa_corporal_kg, "masa_corporal_kg", estricto=False)
        * _numero(fraccion_peso_corporal, "fraccion_peso_corporal", estricto=False)
    )
    vmp = _numero(vmp_mps, "vmp_mps")
    g = _numero(gravedad, "gravedad")
    return masa_efectiva * g * vmp


@dataclass(frozen=True)
class PuntoFV:
    carga_kg: float
    fuerza_N: float
    vmp_izq: float
    vmp_der: float
    potencia_izq_W: float
    potencia_der_W: float
    lsi_vmp: LSIResult
    lsi_potencia: LSIResult


@dataclass(frozen=True)
class PerfilFVPierna:
    pierna: Pierna
    fuerza_maxima_N: float   # F0: intercepto de F = F0 + pendiente * v
    velocidad_maxima_mps: float  # v0: velocidad teórica con carga nula
    pendiente_sfv: float     # pendiente del perfil F-v (negativa)
    potencia_maxima_W: float # Pmax = F0 * v0 / 4
    carga_optima_kg: float   # carga que maximiza la potencia (~F0 / (2*g))
    velocidad_optima_mps: float  # v0 / 2
    r2: float                # bondad del ajuste lineal
    n_puntos: int

    @property
    def fuerza_maxima_kg(self) -> float:
        return self.fuerza_maxima_N / GRAVEDAD


@dataclass(frozen=True)
class ResultadoFV:
    puntos: list[PuntoFV]
    perfil_izq: PerfilFVPierna | None
    perfil_der: PerfilFVPierna | None
    lsi_potencia_maxima: LSIResult | None
    lsi_f0: LSIResult | None
    lsi_v0: LSIResult | None


def _regresion_lineal(x: Iterable[float], y: Iterable[float]) -> tuple[float, float, float]:
    """Mínimos cuadrados: devuelve (intercepto, pendiente, R²)."""
    xs, ys = list(x), list(y)
    n = len(xs)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 puntos para ajustar el perfil F-V")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((xi - mx) ** 2 for xi in xs)
    if sxx == 0:
        raise ValueError("Las velocidades son idénticas; no se puede ajustar la recta")
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(xs, ys))
    pendiente = sxy / sxx
    intercepto = my - pendiente * mx
    ss_tot = sum((yi - my) ** 2 for yi in ys)
    ss_res = sum((yi - (intercepto + pendiente * xi)) ** 2 for xi, yi in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return intercepto, pendiente, r2


def ajustar_perfil_fv(
    puntos: Iterable[tuple[float, float]],
    pierna: Pierna,
    gravedad: float = GRAVEDAD,
    masa_corporal_kg: float = 0.0,
    fraccion_peso_corporal: float = 0.0,
) -> PerfilFVPierna | None:
    """Ajusta F = F0 + pendiente·v y deriva v0, Pmax y carga óptima.

    `puntos` es una secuencia de (carga_kg, vmp_mps) para una pierna.
    Devuelve None si hay menos de 2 puntos válidos.
    """
    datos = [
        (
            (carga + masa_corporal_kg * fraccion_peso_corporal) * gravedad,
            vmp,
        )
        for carga, vmp in puntos
    ]
    if len(datos) < 2:
        return None
    fuerzas = [f for f, _ in datos]
    velocidades = [v for _, v in datos]
    f0, pendiente, r2 = _regresion_lineal(velocidades, fuerzas)
    if pendiente >= 0:
        raise ValueError(
            f"El ajuste F-V de la pierna {pierna} dio pendiente positiva; "
            "revisa los valores de VMP (deben disminuir al aumentar la carga)"
        )
    v0 = -f0 / pendiente
    pmax = f0 * v0 / 4
    return PerfilFVPierna(
        pierna=pierna,
        fuerza_maxima_N=f0,
        velocidad_maxima_mps=v0,
        pendiente_sfv=pendiente,
        potencia_maxima_W=pmax,
        carga_optima_kg=f0 / (2 * gravedad) - masa_corporal_kg * fraccion_peso_corporal,
        velocidad_optima_mps=v0 / 2,
        r2=r2,
        n_puntos=len(datos),
    )


def analizar_fv(
    registros: Iterable[dict],
    gravedad: float = GRAVEDAD,
    masa_corporal_kg: float = 0.0,
    fraccion_peso_corporal: float = 0.0,
    umbral_alerta: float = UMBRAL_ALERTA_PCT,
    umbral_riesgo: float = UMBRAL_RIESGO_PCT,
) -> ResultadoFV:
    """Analiza el perfil fuerza-velocidad unilateral a partir de pares carga/VMP."""
    puntos: list[PuntoFV] = []
    for r in registros:
        carga = _numero(r["carga_kg"], "carga_kg", estricto=False)
        v_izq = _numero(r["vmp_izq"], "vmp_izq")
        v_der = _numero(r["vmp_der"], "vmp_der")
        p_izq = potencia_w(carga, v_izq, gravedad, masa_corporal_kg, fraccion_peso_corporal)
        p_der = potencia_w(carga, v_der, gravedad, masa_corporal_kg, fraccion_peso_corporal)
        fuerza = (carga + masa_corporal_kg * fraccion_peso_corporal) * gravedad
        puntos.append(
            PuntoFV(
                carga_kg=carga,
                fuerza_N=fuerza,
                vmp_izq=v_izq,
                vmp_der=v_der,
                potencia_izq_W=p_izq,
                potencia_der_W=p_der,
                lsi_vmp=calcular_lsi(v_izq, v_der, umbral_alerta, umbral_riesgo),
                lsi_potencia=calcular_lsi(p_izq, p_der, umbral_alerta, umbral_riesgo),
            )
        )
    puntos.sort(key=lambda p: p.carga_kg)

    perfil_izq = ajustar_perfil_fv(
        [(p.carga_kg, p.vmp_izq) for p in puntos],
        "izquierda", gravedad, masa_corporal_kg, fraccion_peso_corporal,
    )
    perfil_der = ajustar_perfil_fv(
        [(p.carga_kg, p.vmp_der) for p in puntos],
        "derecha", gravedad, masa_corporal_kg, fraccion_peso_corporal,
    )
    lsi_pmax = lsi_f0 = lsi_v0 = None
    if perfil_izq and perfil_der:
        lsi_pmax = calcular_lsi(
            perfil_izq.potencia_maxima_W, perfil_der.potencia_maxima_W,
            umbral_alerta, umbral_riesgo,
        )
        lsi_f0 = calcular_lsi(
            perfil_izq.fuerza_maxima_N, perfil_der.fuerza_maxima_N,
            umbral_alerta, umbral_riesgo,
        )
        lsi_v0 = calcular_lsi(
            perfil_izq.velocidad_maxima_mps, perfil_der.velocidad_maxima_mps,
            umbral_alerta, umbral_riesgo,
        )
    return ResultadoFV(puntos, perfil_izq, perfil_der, lsi_pmax, lsi_f0, lsi_v0)


# ---------------------------------------------------------------------------
# Tonelaje / volumen de carga
# ---------------------------------------------------------------------------

def tonelaje(series: float, repeticiones: float, peso_kg: float) -> float:
    """Series × Repeticiones × Peso (kg)."""
    return (
        _numero(series, "series", estricto=False)
        * _numero(repeticiones, "repeticiones", estricto=False)
        * _numero(peso_kg, "peso_kg", estricto=False)
    )


@dataclass(frozen=True)
class FilaTonelaje:
    sesion: str
    ejercicio: str
    izq_kg: float
    der_kg: float
    series: float
    repeticiones: float
    peso_izq_kg: float
    peso_der_kg: float
    lsi: LSIResult


@dataclass(frozen=True)
class ResultadoTonelaje:
    filas: list[FilaTonelaje]
    total_izq_kg: float
    total_der_kg: float
    lsi_total: LSIResult | None


def analizar_tonelaje(
    registros: Iterable[dict],
    umbral_alerta: float = UMBRAL_ALERTA_PCT,
    umbral_riesgo: float = UMBRAL_RIESGO_PCT,
) -> ResultadoTonelaje:
    filas: list[FilaTonelaje] = []
    for r in registros:
        series = _numero(r["series"], "series", estricto=False)
        reps = _numero(r["repeticiones"], "repeticiones", estricto=False)
        peso_izq = _numero(r["peso_izq_kg"], "peso_izq_kg", estricto=False)
        peso_der = _numero(r["peso_der_kg"], "peso_der_kg", estricto=False)
        izq = tonelaje(series, reps, peso_izq)
        der = tonelaje(series, reps, peso_der)
        filas.append(
            FilaTonelaje(
                sesion=str(r.get("sesion", "")),
                ejercicio=str(r.get("ejercicio", "")),
                izq_kg=izq,
                der_kg=der,
                series=series,
                repeticiones=reps,
                peso_izq_kg=peso_izq,
                peso_der_kg=peso_der,
                lsi=calcular_lsi(izq, der, umbral_alerta, umbral_riesgo),
            )
        )
    total_izq = sum(f.izq_kg for f in filas)
    total_der = sum(f.der_kg for f in filas)
    lsi_total = (
        calcular_lsi(total_izq, total_der, umbral_alerta, umbral_riesgo)
        if filas else None
    )
    return ResultadoTonelaje(filas, total_izq, total_der, lsi_total)


# ---------------------------------------------------------------------------
# Entrada de datos y orquestación
# ---------------------------------------------------------------------------

@dataclass
class DatosEntrada:
    atleta: str = "Atleta"
    fecha: str = ""
    gravedad: float = GRAVEDAD
    masa_corporal_kg: float = 0.0
    fraccion_peso_corporal: float = 0.0
    formula_1rm: Formula1RM = "epley"
    umbral_alerta_pct: float = UMBRAL_ALERTA_PCT
    umbral_riesgo_pct: float = UMBRAL_RIESGO_PCT
    pruebas_1rm: list[dict] = field(default_factory=list)
    perfil_fv: list[dict] = field(default_factory=list)
    tonelaje: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Resultado1RM:
    prueba: str
    carga_izq_kg: float
    rep_izq: int
    carga_der_kg: float
    rep_der: int
    formula: str
    rm_izq_kg: float
    rm_der_kg: float
    lsi: LSIResult


@dataclass
class Informe:
    datos: DatosEntrada
    resultados_1rm: list[Resultado1RM]
    resultado_fv: ResultadoFV
    resultado_tonelaje: ResultadoTonelaje
    alertas: list[str]

    @property
    def todos_lsi(self) -> list[tuple[str, LSIResult]]:
        items: list[tuple[str, LSIResult]] = []
        for r in self.resultados_1rm:
            items.append((f"1RM · {r.prueba}", r.lsi))
        for p in self.resultado_fv.puntos:
            items.append((f"F-V · VMP a {fmt(p.carga_kg, 0)} kg", p.lsi_vmp))
            items.append((f"F-V · Potencia a {fmt(p.carga_kg, 0)} kg", p.lsi_potencia))
        if self.resultado_fv.lsi_potencia_maxima:
            items.append(("F-V · Potencia máxima (Pmax)", self.resultado_fv.lsi_potencia_maxima))
        if self.resultado_fv.lsi_f0:
            items.append(("F-V · Fuerza máxima (F0)", self.resultado_fv.lsi_f0))
        if self.resultado_fv.lsi_v0:
            items.append(("F-V · Velocidad máxima (v0)", self.resultado_fv.lsi_v0))
        for f in self.resultado_tonelaje.filas:
            nombre = f"Tonelaje · {f.ejercicio or f.sesion or 'serie'}"
            items.append((nombre, f.lsi))
        if self.resultado_tonelaje.lsi_total:
            items.append(("Tonelaje · Total", self.resultado_tonelaje.lsi_total))
        return items


def analizar(datos: DatosEntrada) -> Informe:
    """Ejecuta todos los cálculos y devuelve el informe estructurado."""
    if datos.umbral_riesgo_pct <= datos.umbral_alerta_pct:
        raise ValueError("umbral_riesgo_pct debe ser mayor que umbral_alerta_pct")

    resultados_1rm: list[Resultado1RM] = []
    for prueba in datos.pruebas_1rm:
        izq = prueba["izquierda"]
        der = prueba["derecha"]
        formula = str(izq.get("formula") or der.get("formula") or datos.formula_1rm)
        rm_izq = estimar_1rm(izq["carga_kg"], izq.get("repeticiones", 1), formula)
        rm_der = estimar_1rm(der["carga_kg"], der.get("repeticiones", 1), formula)
        resultados_1rm.append(
            Resultado1RM(
                prueba=str(prueba.get("prueba", "Sin nombre")),
                carga_izq_kg=float(izq["carga_kg"]),
                rep_izq=int(izq.get("repeticiones", 1)),
                carga_der_kg=float(der["carga_kg"]),
                rep_der=int(der.get("repeticiones", 1)),
                formula=formula,
                rm_izq_kg=rm_izq,
                rm_der_kg=rm_der,
                lsi=calcular_lsi(rm_izq, rm_der, datos.umbral_alerta_pct, datos.umbral_riesgo_pct),
            )
        )

    resultado_fv = analizar_fv(
        datos.perfil_fv,
        datos.gravedad,
        datos.masa_corporal_kg,
        datos.fraccion_peso_corporal,
        datos.umbral_alerta_pct,
        datos.umbral_riesgo_pct,
    )
    resultado_tonelaje = analizar_tonelaje(
        datos.tonelaje, datos.umbral_alerta_pct, datos.umbral_riesgo_pct
    )

    alertas = [
        f"{nombre}: {lsi}"
        for nombre, lsi in (
            [("1RM · " + r.prueba, r.lsi) for r in resultados_1rm]
            + [
                ("F-V · Pmax", resultado_fv.lsi_potencia_maxima),
                ("Tonelaje · Total", resultado_tonelaje.lsi_total),
            ]
        )
        if lsi is not None and lsi.asimetria_pct > datos.umbral_alerta_pct
    ]
    return Informe(datos, resultados_1rm, resultado_fv, resultado_tonelaje, alertas)


# ---------------------------------------------------------------------------
# Carga de datos (JSON o carpeta con CSVs)
# ---------------------------------------------------------------------------

def cargar_json(ruta: Path) -> DatosEntrada:
    with ruta.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    d = DatosEntrada(
        atleta=str(raw.get("atleta", "Atleta")),
        fecha=str(raw.get("fecha", "")),
        gravedad=float(raw.get("gravedad", GRAVEDAD)),
        masa_corporal_kg=float(raw.get("masa_corporal_kg", 0.0)),
        fraccion_peso_corporal=float(raw.get("fraccion_peso_corporal", 0.0)),
        formula_1rm=str(raw.get("formula_1rm", "epley")),
        umbral_alerta_pct=float(raw.get("umbral_alerta_pct", UMBRAL_ALERTA_PCT)),
        umbral_riesgo_pct=float(raw.get("umbral_riesgo_pct", UMBRAL_RIESGO_PCT)),
        pruebas_1rm=list(raw.get("pruebas_1rm", [])),
        perfil_fv=list(raw.get("perfil_fv", [])),
        tonelaje=list(raw.get("tonelaje", [])),
    )
    for prueba in d.pruebas_1rm:
        prueba["izquierda"] = _normalizar_registro_1rm(prueba["izquierda"])
        prueba["derecha"] = _normalizar_registro_1rm(prueba["derecha"])
    return d


def _normalizar_registro_1rm(reg: dict) -> dict:
    """Completa valores por defecto de un registro de carga/repeticiones."""
    if "carga" in reg and "carga_kg" not in reg:
        reg = {**reg, "carga_kg": reg["carga"]}
    return {
        "carga_kg": reg["carga_kg"],
        "repeticiones": reg.get("repeticiones", 1),
        "formula": reg.get("formula"),
    }


def _leer_csv(ruta: Path) -> list[dict]:
    with ruta.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def cargar_csv_dir(carpeta: Path, formula_1rm: str = "epley") -> DatosEntrada:
    """Lee 1rm.csv, fv.csv y tonelaje.csv de una carpeta (los faltantes se omiten)."""
    d = DatosEntrada(formula_1rm=formula_1rm)

    p = carpeta / "metadata.csv"
    if p.exists():
        meta = {fila["clave"].strip(): fila["valor"].strip() for fila in _leer_csv(p) if fila.get("clave")}
        if "atleta" in meta:
            d.atleta = meta["atleta"]
        if "fecha" in meta:
            d.fecha = meta["fecha"]
        for clave, atributo in (
            ("gravedad", "gravedad"),
            ("masa_corporal_kg", "masa_corporal_kg"),
            ("fraccion_peso_corporal", "fraccion_peso_corporal"),
            ("umbral_alerta_pct", "umbral_alerta_pct"),
            ("umbral_riesgo_pct", "umbral_riesgo_pct"),
        ):
            if clave in meta:
                setattr(d, atributo, float(meta[clave]))
        if "formula_1rm" in meta:
            d.formula_1rm = meta["formula_1rm"]

    p = carpeta / "1rm.csv"
    if p.exists():
        por_prueba: dict[str, dict] = {}
        for fila in _leer_csv(p):
            nombre = fila.get("prueba", "").strip() or "1RM"
            pierna = normalizar_pierna(fila["pierna"])
            entry = por_prueba.setdefault(nombre, {"prueba": nombre})
            entry[pierna] = {
                "carga_kg": float(fila["carga_kg"]),
                "repeticiones": int(fila.get("repeticiones") or 1),
                "formula": fila.get("formula") or None,
            }
        d.pruebas_1rm = list(por_prueba.values())

    p = carpeta / "fv.csv"
    if p.exists():
        d.perfil_fv = [
            {
                "carga_kg": float(fila["carga_kg"]),
                "vmp_izq": float(fila["vmp_izq"]),
                "vmp_der": float(fila["vmp_der"]),
            }
            for fila in _leer_csv(p)
        ]

    p = carpeta / "tonelaje.csv"
    if p.exists():
        d.tonelaje = []
        for fila in _leer_csv(p):
            pierna = normalizar_pierna(fila["pierna"])
            clave = "peso_izq_kg" if pierna == "izquierda" else "peso_der_kg"
            entry = {
                "sesion": fila.get("sesion", ""),
                "ejercicio": fila.get("ejercicio", ""),
                "series": float(fila["series"]),
                "repeticiones": float(fila["repeticiones"]),
                clave: float(fila["peso_kg"]),
            }
            # Agrupa filas que describen la misma serie de ambas piernas
            existente = next(
                (
                    e for e in d.tonelaje
                    if e["sesion"] == entry["sesion"]
                    and e["ejercicio"] == entry["ejercicio"]
                    and e["series"] == entry["series"]
                    and e["repeticiones"] == entry["repeticiones"]
                ),
                None,
            )
            if existente is not None:
                existente.update(entry)
            else:
                d.tonelaje.append(entry)
        for entry in d.tonelaje:
            entry.setdefault("peso_izq_kg", 0.0)
            entry.setdefault("peso_der_kg", 0.0)

    return d


def datos_demo() -> DatosEntrada:
    """Datos de ejemplo realistas para probar el flujo completo."""
    return DatosEntrada(
        atleta="Jugador de ejemplo",
        fecha="2026-12-27",
        masa_corporal_kg=75.0,
        fraccion_peso_corporal=0.0,
        formula_1rm="epley",
        pruebas_1rm=[
            {
                "prueba": "Sentadilla unilateral (1RM directa)",
                "izquierda": {"carga_kg": 88, "repeticiones": 1},
                "derecha": {"carga_kg": 100, "repeticiones": 1},
            },
            {
                "prueba": "Prensa unilateral (5RM estimada)",
                "izquierda": {"carga_kg": 80, "repeticiones": 5},
                "derecha": {"carga_kg": 88, "repeticiones": 5},
            },
        ],
        perfil_fv=[
            {"carga_kg": 20, "vmp_izq": 1.13, "vmp_der": 1.20},
            {"carga_kg": 30, "vmp_izq": 0.98, "vmp_der": 1.08},
            {"carga_kg": 40, "vmp_izq": 0.86, "vmp_der": 0.95},
            {"carga_kg": 50, "vmp_izq": 0.72, "vmp_der": 0.83},
            {"carga_kg": 60, "vmp_izq": 0.58, "vmp_der": 0.71},
        ],
        tonelaje=[
            {
                "sesion": "Sesión A", "ejercicio": "Zancada búlgara",
                "series": 4, "repeticiones": 8,
                "peso_izq_kg": 24, "peso_der_kg": 26,
            },
            {
                "sesion": "Sesión A", "ejercicio": "Peso muerto unilateral",
                "series": 3, "repeticiones": 6,
                "peso_izq_kg": 40, "peso_der_kg": 44,
            },
        ],
    )


# ---------------------------------------------------------------------------
# Renderizado del informe
# ---------------------------------------------------------------------------

def renderizar_markdown(inf: Informe) -> str:
    d = inf.datos
    lineas: list[str] = [
        f"# Informe de fuerza unilateral — {d.atleta}",
        "",
        f"Fecha: {d.fecha or 'no indicada'}  |  Umbrales: alerta >{fmt(d.umbral_alerta_pct, 0)}%, "
        f"riesgo alto >{fmt(d.umbral_riesgo_pct, 0)}%  |  g = {fmt(d.gravedad)} m/s²",
        "",
    ]

    # 1. 1RM / RM estimada
    lineas += ["## 1. Test de fuerza unilateral (1RM / RM estimada)", ""]
    if inf.resultados_1rm:
        lineas += [
            "| Prueba | Izquierda (carga × reps) | Derecha (carga × reps) | Fórmula | "
            "1RM izq (kg) | 1RM der (kg) | LSI | Asimetría | Clasificación |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for r in inf.resultados_1rm:
            lineas.append(
                f"| {r.prueba} | {fmt(r.carga_izq_kg)} × {r.rep_izq} | "
                f"{fmt(r.carga_der_kg)} × {r.rep_der} | {r.formula} | "
                f"{fmt(r.rm_izq_kg)} | {fmt(r.rm_der_kg)} | {fmt(r.lsi.lsi)}% | "
                f"{fmt(r.lsi.asimetria_pct)}% | {r.lsi.nivel} |"
            )
    else:
        lineas.append("_Sin datos de 1RM._")
    lineas.append("")

    # 2. LSI
    lineas += ["## 2. Índice de Asimetría Bilateral (LSI)", ""]
    lineas += [
        "LSI = (pierna más débil / pierna más fuerte) × 100. "
        "Asimetría (%) = 100 − LSI.",
        "",
        "| Métrica | Valor izq | Valor der | LSI | Asimetría | Pierna débil | Clasificación |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for nombre, lsi in inf.todos_lsi:
        lineas.append(
            f"| {nombre} | {fmt(lsi.valor_izq)} | {fmt(lsi.valor_der)} | "
            f"{fmt(lsi.lsi)}% | {fmt(lsi.asimetria_pct)}% | {lsi.pierna_debil} | {lsi.nivel} |"
        )
    lineas.append("")

    # 3. Perfil F-V
    lineas += ["## 3. Perfil Fuerza-Velocidad (F-V) unilateral", ""]
    if inf.resultado_fv.puntos:
        masa_extra = d.masa_corporal_kg * d.fraccion_peso_corporal
        lineas += [
            f"Fuerza = (carga + {fmt(masa_extra)} kg de masa corporal efectiva) × {fmt(d.gravedad)} m/s²; "
            "Potencia = Fuerza × VMP.",
            "",
            "| Carga (kg) | Fuerza (N) | VMP izq (m/s) | VMP der (m/s) | "
            "Pot. izq (W) | Pot. der (W) | LSI VMP | LSI Pot. |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p in inf.resultado_fv.puntos:
            lineas.append(
                f"| {fmt(p.carga_kg)} | {fmt(p.fuerza_N, 1)} | {fmt(p.vmp_izq, 3)} | "
                f"{fmt(p.vmp_der, 3)} | {fmt(p.potencia_izq_W, 1)} | "
                f"{fmt(p.potencia_der_W, 1)} | {fmt(p.lsi_vmp.lsi)}% | "
                f"{fmt(p.lsi_potencia.lsi)}% |"
            )
        lineas.append("")
        lineas += [
            "Ajuste lineal F = F₀ + pendiente · v (F₀ y v₀ teóricos; Pmax = F₀·v₀/4):",
            "",
            "| Pierna | F₀ (N) | F₀ (kg eq.) | v₀ (m/s) | Pendiente | Pmax (W) | "
            "Carga óptima (kg) | v óptima (m/s) | R² |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for perfil in (inf.resultado_fv.perfil_izq, inf.resultado_fv.perfil_der):
            if perfil:
                lineas.append(
                    f"| {perfil.pierna} | {fmt(perfil.fuerza_maxima_N, 1)} | "
                    f"{fmt(perfil.fuerza_maxima_kg, 1)} | {fmt(perfil.velocidad_maxima_mps, 3)} | "
                    f"{fmt(perfil.pendiente_sfv, 1)} | {fmt(perfil.potencia_maxima_W, 1)} | "
                    f"{fmt(perfil.carga_optima_kg, 1)} | {fmt(perfil.velocidad_optima_mps, 3)} | "
                    f"{fmt(perfil.r2, 3)} |"
                )
        if inf.resultado_fv.lsi_potencia_maxima:
            lineas.append("")
            lineas.append(f"- LSI de Pmax: {inf.resultado_fv.lsi_potencia_maxima}")
            if inf.resultado_fv.lsi_f0:
                lineas.append(f"- LSI de F₀: {inf.resultado_fv.lsi_f0}")
            if inf.resultado_fv.lsi_v0:
                lineas.append(f"- LSI de v₀: {inf.resultado_fv.lsi_v0}")
    else:
        lineas.append("_Sin datos de perfil F-V._")
    lineas.append("")

    # 4. Tonelaje
    lineas += ["## 4. Tonelaje / volumen de carga", ""]
    if inf.resultado_tonelaje.filas:
        lineas += [
            "Tonelaje = Series × Repeticiones × Peso (kg) por pierna.",
            "",
            "| Sesión | Ejercicio | Series × Reps | Peso izq / der (kg) | "
            "Tonelaje izq (kg) | Tonelaje der (kg) | LSI |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for f in inf.resultado_tonelaje.filas:
            lineas.append(
                f"| {f.sesion} | {f.ejercicio} | {fmt(f.series, 0)} × {fmt(f.repeticiones, 0)} | "
                f"{fmt(f.peso_izq_kg)} / {fmt(f.peso_der_kg)} | "
                f"{fmt(f.izq_kg)} | {fmt(f.der_kg)} | {fmt(f.lsi.lsi)}% |"
            )
        if inf.resultado_tonelaje.lsi_total:
            lineas.append(
                f"| **Total** | | | | **{fmt(inf.resultado_tonelaje.total_izq_kg)}** | "
                f"**{fmt(inf.resultado_tonelaje.total_der_kg)}** | "
                f"**{fmt(inf.resultado_tonelaje.lsi_total.lsi)}%** |"
            )
        else:
            lineas.append("| **Total** | | | | 0 | 0 | — |")
    else:
        lineas.append("_Sin datos de tonelaje._")
    lineas.append("")

    # Resumen
    lineas += ["## Resumen y alertas", ""]
    if inf.alertas:
        for a in inf.alertas:
            lineas.append(f"- ⚠️ {a}")
    else:
        lineas.append("- ✅ Ninguna métrica supera el umbral de alerta configurado.")
    lineas += [
        "",
        "Interpretación: una diferencia >10% sugiere vigilancia y >15% se asocia a "
        "mayor riesgo de lesión; confirmar siempre con evaluación clínica y contexto deportivo.",
        "",
    ]
    return "\n".join(lineas)


def graficar_perfil_fv(inf: Informe, ruta: Path) -> None:
    """Guarda un gráfico con el ajuste F-V y la curva de potencia por pierna."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = inf.resultado_fv.puntos
    if not pts:
        raise ValueError("No hay datos F-V para graficar")

    cargas = [p.carga_kg for p in pts]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    sufijos = {"izquierda": "izq", "derecha": "der"}
    for pierna, color, marker in (("izquierda", "#1f77b4", "o"), ("derecha", "#d62728", "s")):
        sufijo = sufijos[pierna]
        perfil = inf.resultado_fv.perfil_izq if pierna == "izquierda" else inf.resultado_fv.perfil_der
        v = [getattr(p, f"vmp_{sufijo}") for p in pts]
        f = [p.fuerza_N for p in pts]
        pot = [getattr(p, f"potencia_{sufijo}_W") for p in pts]
        etiqueta = pierna.capitalize()
        ax1.scatter(v, f, color=color, marker=marker, label=f"{etiqueta} (medido)")
        ax2.plot(cargas, pot, color=color, marker=marker, label=etiqueta)
        if perfil:
            v_linea = [0, perfil.velocidad_maxima_mps]
            ax1.plot(
                v_linea,
                [perfil.fuerza_maxima_N + perfil.pendiente_sfv * x for x in v_linea],
                color=color, linestyle="--", linewidth=1.5,
                label=f"{etiqueta} F₀={fmt(perfil.fuerza_maxima_N, 0)} N",
            )

    ax1.set_xlabel("Velocidad media propulsiva (m/s)")
    ax1.set_ylabel("Fuerza (N)")
    ax1.set_title("Perfil Fuerza-Velocidad")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Carga (kg)")
    ax2.set_ylabel("Potencia (W)")
    ax2.set_title("Potencia vs. carga")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle(f"Perfil F-V unilateral — {inf.datos.atleta}")
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def _color_nivel(asimetria_pct: float, alerta: float, riesgo: float) -> str:
    if asimetria_pct > riesgo:
        return "#d62728"
    if asimetria_pct > alerta:
        return "#ff7f0e"
    return "#2ca02c"


def graficar_lsi(inf: Informe, ruta: Path) -> None:
    """Barras horizontales de LSI por métrica con líneas de umbral."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = inf.todos_lsi
    if not items:
        raise ValueError("No hay métricas para graficar LSI")

    nombres = [nombre for nombre, _ in items]
    valores = [lsi.lsi for _, lsi in items]
    colores = [
        _color_nivel(lsi.asimetria_pct, inf.datos.umbral_alerta_pct, inf.datos.umbral_riesgo_pct)
        for _, lsi in items
    ]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.36 * len(items) + 1.4)))
    y = range(len(items))
    ax.barh(list(y), valores, color=colores, alpha=0.9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(nombres, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(max(60, min(valores) - 8), 102)
    ax.axvline(100 - inf.datos.umbral_alerta_pct, color="#ff7f0e", linestyle="--", linewidth=1.2,
               label=f"Alerta LSI {fmt(100 - inf.datos.umbral_alerta_pct, 0)}%")
    ax.axvline(100 - inf.datos.umbral_riesgo_pct, color="#d62728", linestyle="--", linewidth=1.2,
               label=f"Riesgo alto LSI {fmt(100 - inf.datos.umbral_riesgo_pct, 0)}%")
    for yi, v in zip(y, valores):
        ax.text(v + 0.4, yi, f"{fmt(v)}%", va="center", fontsize=8)
    ax.set_xlabel("LSI (%) — pierna débil / pierna fuerte × 100")
    ax.set_title(f"Índice de Asimetría Bilateral por métrica — {inf.datos.atleta}")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def graficar_resumen(inf: Informe, ruta: Path) -> None:
    """Panel 2×2: 1RM, potencia vs carga, LSI principal y tonelaje por pierna."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    azul, rojo = "#1f77b4", "#d62728"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    (ax1, ax2), (ax3, ax4) = axes

    # 1RM por prueba
    if inf.resultados_1rm:
        etiquetas = [r.prueba.split(" (")[0] for r in inf.resultados_1rm]
        x = range(len(etiquetas))
        ancho = 0.36
        ax1.bar([i - ancho / 2 for i in x], [r.rm_izq_kg for r in inf.resultados_1rm],
                ancho, color=azul, label="Izquierda")
        ax1.bar([i + ancho / 2 for i in x], [r.rm_der_kg for r in inf.resultados_1rm],
                ancho, color=rojo, label="Derecha")
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(etiquetas, fontsize=8)
        ax1.set_ylabel("1RM estimada (kg)")
        ax1.set_title("1RM / RM estimada por pierna")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.3)
    else:
        ax1.text(0.5, 0.5, "Sin datos de 1RM", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("1RM / RM estimada")

    # Potencia vs carga
    pts = inf.resultado_fv.puntos
    if pts:
        cargas = [p.carga_kg for p in pts]
        ax2.plot(cargas, [p.potencia_izq_W for p in pts], marker="o", color=azul, label="Izquierda")
        ax2.plot(cargas, [p.potencia_der_W for p in pts], marker="s", color=rojo, label="Derecha")
        ax2.set_xlabel("Carga (kg)")
        ax2.set_ylabel("Potencia (W)")
        ax2.set_title("Potencia media propulsiva vs. carga")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "Sin datos F-V", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("Potencia vs. carga")

    # LSI de métricas clave
    clave: list[tuple[str, LSIResult]] = []
    for r in inf.resultados_1rm:
        clave.append((f"1RM · {r.prueba.split(' (')[0]}", r.lsi))
    if inf.resultado_fv.lsi_potencia_maxima:
        clave.append(("Potencia máxima (Pmax)", inf.resultado_fv.lsi_potencia_maxima))
    if inf.resultado_fv.lsi_f0:
        clave.append(("Fuerza máxima (F0)", inf.resultado_fv.lsi_f0))
    if inf.resultado_tonelaje.lsi_total:
        clave.append(("Tonelaje total", inf.resultado_tonelaje.lsi_total))
    if clave:
        nombres = [n for n, _ in clave]
        y = range(len(clave))
        ax3.barh(list(y), [l.lsi for _, l in clave],
                 color=[_color_nivel(l.asimetria_pct, inf.datos.umbral_alerta_pct,
                                     inf.datos.umbral_riesgo_pct) for _, l in clave])
        ax3.set_yticks(list(y))
        ax3.set_yticklabels(nombres, fontsize=8)
        ax3.invert_yaxis()
        ax3.axvline(100 - inf.datos.umbral_alerta_pct, color="#ff7f0e", linestyle="--", linewidth=1)
        ax3.axvline(100 - inf.datos.umbral_riesgo_pct, color="#d62728", linestyle="--", linewidth=1)
        ax3.set_xlim(70, 102)
        ax3.set_xlabel("LSI (%)")
        ax3.set_title("LSI de métricas clave")
        ax3.grid(axis="x", alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "Sin métricas", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_title("LSI de métricas clave")

    # Tonelaje por ejercicio
    filas = inf.resultado_tonelaje.filas
    if filas:
        etiquetas = [f.ejercicio or f.sesion or f"Serie {i+1}" for i, f in enumerate(filas)]
        x = range(len(etiquetas))
        ancho = 0.36
        ax4.bar([i - ancho / 2 for i in x], [f.izq_kg for f in filas], ancho, color=azul, label="Izquierda")
        ax4.bar([i + ancho / 2 for i in x], [f.der_kg for f in filas], ancho, color=rojo, label="Derecha")
        ax4.set_xticks(list(x))
        ax4.set_xticklabels(etiquetas, fontsize=8)
        ax4.set_ylabel("Tonelaje (kg)")
        ax4.set_title("Volumen de carga por pierna")
        ax4.legend(fontsize=8)
        ax4.grid(axis="y", alpha=0.3)
    else:
        ax4.text(0.5, 0.5, "Sin datos de tonelaje", ha="center", va="center", transform=ax4.transAxes)
        ax4.set_title("Volumen de carga")

    fig.suptitle(f"Resumen de fuerza unilateral — {inf.datos.atleta}", fontsize=14)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def generar_graficas(inf: Informe, carpeta: Path) -> list[Path]:
    """Genera los tres gráficos disponibles dentro de `carpeta`."""
    ruta_fv = carpeta / "grafico_perfil_fv.png"
    ruta_lsi = carpeta / "grafico_lsi.png"
    ruta_resumen = carpeta / "grafico_resumen.png"
    generadas = []
    if inf.resultado_fv.puntos:
        graficar_perfil_fv(inf, ruta_fv)
        generadas.append(ruta_fv)
    if inf.todos_lsi:
        graficar_lsi(inf, ruta_lsi)
        generadas.append(ruta_lsi)
    graficar_resumen(inf, ruta_resumen)
    generadas.append(ruta_resumen)
    return generadas


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    # En Windows la consola puede usar cp1252 y fallar al imprimir símbolos del informe
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Calcula 1RM/RM estimada, LSI, perfil F-V y tonelaje por pierna."
    )
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--json", type=Path, help="Archivo JSON con todos los datos")
    grupo.add_argument("--csv-dir", type=Path, help="Carpeta con 1rm.csv, fv.csv, tonelaje.csv")
    grupo.add_argument("--demo", action="store_true", help="Ejecuta con datos de ejemplo")
    parser.add_argument("--salida", type=Path, default=Path("informe_fuerza_unilateral.md"))
    parser.add_argument("--grafica", type=Path, help="Ruta PNG del gráfico F-V (opcional)")
    parser.add_argument("--graficas-dir", type=Path, help="Carpeta donde guardar todos los gráficos (opcional)")
    parser.add_argument("--formula", default="epley", choices=["epley", "brzycki", "lombardi", "oconner", "wathen"])
    parser.add_argument("--gravedad", type=float, default=GRAVEDAD)
    parser.add_argument("--masa-corporal-kg", type=float, default=0.0)
    parser.add_argument("--fraccion-peso-corporal", type=float, default=0.0)
    parser.add_argument("--umbral-alerta", type=float, default=UMBRAL_ALERTA_PCT)
    parser.add_argument("--umbral-riesgo", type=float, default=UMBRAL_RIESGO_PCT)
    args = parser.parse_args(argv)

    if args.json:
        datos = cargar_json(args.json)
    elif args.csv_dir:
        datos = cargar_csv_dir(args.csv_dir, args.formula)
    else:
        datos = datos_demo()

    # Los parámetros de línea de comandos sobrescriben los del archivo solo si se explicitaron
    defaults = argparse.Namespace(
        gravedad=GRAVEDAD, masa_corporal_kg=0.0, fraccion_peso_corporal=0.0,
        umbral_alerta=UMBRAL_ALERTA_PCT, umbral_riesgo=UMBRAL_RIESGO_PCT,
    )
    if args.gravedad != defaults.gravedad:
        datos.gravedad = args.gravedad
    if args.masa_corporal_kg != defaults.masa_corporal_kg:
        datos.masa_corporal_kg = args.masa_corporal_kg
    if args.fraccion_peso_corporal != defaults.fraccion_peso_corporal:
        datos.fraccion_peso_corporal = args.fraccion_peso_corporal
    if args.umbral_alerta != defaults.umbral_alerta:
        datos.umbral_alerta_pct = args.umbral_alerta
    if args.umbral_riesgo != defaults.umbral_riesgo:
        datos.umbral_riesgo_pct = args.umbral_riesgo
    if args.formula != "epley":
        datos.formula_1rm = args.formula

    inf = analizar(datos)
    texto = renderizar_markdown(inf)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(texto, encoding="utf-8")
    print(f"Informe escrito en: {args.salida}")
    if args.grafica:
        graficar_perfil_fv(inf, args.grafica)
        print(f"Gráfico escrito en: {args.grafica}")
    if args.graficas_dir:
        for ruta in generar_graficas(inf, args.graficas_dir):
            print(f"Gráfico escrito en: {ruta}")
    print()
    print(texto)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
