# AnÃ¡lisis de fuerza unilateral â€” carpeta `Analisis_Fuerza_Unilateral`

Herramienta profesional para evaluar asimetrÃ­as entre pierna izquierda y derecha. Incluye:
- **App local (navegador)** para subir videos, detectar repeticiones/VMP y generar el informe con grÃ¡ficos.
- **Motor de cÃ¡lculo** (CLI y librerÃ­a Python) para 1RM/RM, LSI, perfil Fâ€“V y tonelaje.

| MÃ©trica | CÃ¡lculo |
|---|---|
| 1RM / RM estimada | Directa si `repeticiones = 1`; si no, estimaciÃ³n desde carga submÃ¡xima (Epley por defecto, tambiÃ©n Brzycki, Lombardi, O'Conner y Wathen). Se comparan ambas piernas y se marca una asimetrÃ­a >10â€“15%. |
| LSI (Limb Symmetry Index) | `pierna_mÃ¡s_dÃ©bil / pierna_mÃ¡s_fuerte Ã— 100`; asimetrÃ­a = `100 âˆ’ LSI`. |
| Perfil Fâ€“V unilateral | Para cada carga: `F = masa_efectiva Ã— g`, `P = F Ã— VMP`; ajuste lineal `F = Fâ‚€ + pendienteÂ·v` â†’ `vâ‚€`, `Pmax = Fâ‚€Â·vâ‚€/4`, carga y velocidad Ã³ptimas, RÂ². |
| Tonelaje / volumen | `Series Ã— Repeticiones Ã— Peso (kg)` por pierna, por ejercicio y total. |

## App (la opciÃ³n recomendada)

1. Doble clic en `INICIAR_APP.bat` (Windows) o ejecutar:
   ```powershell
   python -m streamlit run app.py
   ```
2. Se abre en el navegador (`http://localhost:8501`).
3. PestaÃ±a **Analizar video**: subÃ­ el video, marcÃ¡ el punto a seguir y la escala (dos puntos con distancia real conocida, ej. disco 45 cm), y pulsÃ¡ â€œAnalizar videoâ€.
4. ConfirmÃ¡ la carga (kg), pierna y ejercicio, y agregÃ¡ el resultado a **Perfil Fâ€“V**, **Tonelaje** y/o **1RM**.
5. PestaÃ±a **Datos**: revisÃ¡/ajustÃ¡ las tablas (o cargÃ¡ el demo Gamarra Daniel).
6. PestaÃ±a **Informe y grÃ¡ficos**: generÃ¡ y descargÃ¡ el ZIP (informe + datos + grÃ¡ficos PNG).

### Requisitos para un buen anÃ¡lisis de video
- CÃ¡mara **fija, lateral y perpendicular** al movimiento (evitar Ã¡ngulos y zoom).
- Un objeto de **escala conocida** visible (disco 45 cm, barra 220 cm, regla).
- Marcar el punto de seguimiento sobre la **barra/mancuerna** (o un punto del cuerpo) con buen contraste.
- Indicar la **carga real (kg)**: el video no puede inferirla.
- La VMP obtenida por video 2D es una **estimaciÃ³n** Ãºtil para seguimiento y asimetrÃ­as; no sustituye un encoder lineal. La comparaciÃ³n LSI es mÃ¡s fiable cuando ambas piernas se graban en las mismas condiciones.

## Uso por línea de comandos (opcional)

```powershell
# Demo con datos incluidos
python analisis_fuerza_unilateral.py --demo --salida informe.md --grafica perfil_fv.png

# Desde JSON
python analisis_fuerza_unilateral.py --json datos_ejemplo.json --salida informe.md

# Desde CSV (carpeta con 1rm.csv, fv.csv y/o tonelaje.csv)
python analisis_fuerza_unilateral.py --csv-dir datos_ejemplo --salida informe.md --graficas-dir graficos

# Ejemplo completo de Gamarra Daniel (datos simulados)
python analisis_fuerza_unilateral.py --json Gamarra_Daniel/datos_gamarra_daniel.json --salida Gamarra_Daniel/informe_gamarra_daniel.md --graficas-dir Gamarra_Daniel

# Opciones Ãºtiles
python analisis_fuerza_unilateral.py --demo --formula brzycki --umbral-alerta 10 --umbral-riesgo 15
python analisis_fuerza_unilateral.py --csv-dir datos_ejemplo --masa-corporal-kg 75 --fraccion-peso-corporal 0.25
```

Solo la biblioteca estÃ¡ndar es necesaria para cÃ¡lculos e informes; `matplotlib` se usa Ãºnicamente si se indica `--grafica` o `--graficas-dir` (este Ãºltimo genera `grafico_perfil_fv.png`, `grafico_lsi.png` y `grafico_resumen.png`).

## Formato de datos

### `metadata.csv` (opcional)
`clave,valor` con pares como `atleta`, `fecha`, `gravedad`, `masa_corporal_kg`, `fraccion_peso_corporal`, `formula_1rm`, `umbral_alerta_pct`, `umbral_riesgo_pct`. Ver `datos_ejemplo/metadata.csv`.

### `1rm.csv`
`prueba,pierna,carga_kg,repeticiones,formula`
- `pierna`: `izquierda`/`izq`/`I` o `derecha`/`der`/`D`.
- `repeticiones`: 1 para 1RM directa; >1 para RM estimada.
- `formula` (opcional): `epley`, `brzycki`, `lombardi`, `oconner`, `wathen`.

### `fv.csv`
`carga_kg,vmp_izq,vmp_der` â€” velocidad media propulsiva (m/s) de cada pierna para cada carga. Se recomiendan al menos 3â€“5 cargas y que la VMP disminuya al subir la carga.

### `tonelaje.csv`
`sesion,ejercicio,pierna,series,repeticiones,peso_kg` â€” una fila por pierna; las filas con misma sesiÃ³n, ejercicio, series y repeticiones se agrupan en una sola comparaciÃ³n.

### JSON
Mismo contenido en `pruebas_1rm`, `perfil_fv` y `tonelaje`; ver `datos_ejemplo.json`. Campos opcionales generales: `atleta`, `fecha`, `gravedad`, `masa_corporal_kg`, `fraccion_peso_corporal` (para incluir fracciÃ³n del peso corporal en ejercicios como saltos con barra), `formula_1rm`, `umbral_alerta_pct`, `umbral_riesgo_pct`.

## ClasificaciÃ³n de asimetrÃ­a (por defecto)

- AsimetrÃ­a â‰¤ 10% (LSI â‰¥ 90%): sin riesgo relevante.
- 10% < asimetrÃ­a â‰¤ 15% (85% â‰¤ LSI < 90%): riesgo moderado, vigilar y corregir.
- AsimetrÃ­a > 15% (LSI < 85%): riesgo alto, requiere evaluaciÃ³n individualizada.

## Uso como librerÃ­a

```python
from analisis_fuerza_unilateral import estimar_1rm, calcular_lsi, potencia_w, tonelaje, analizar, datos_demo, renderizar_markdown

estimar_1rm(80, 5, "epley")      # 93.33 kg
calcular_lsi(88, 100)            # LSI 88%, asimetrÃ­a 12%, pierna izquierda dÃ©bil
potencia_w(40, 0.86)             # 337.5 W
tonelaje(4, 8, 24)               # 768 kg

informe = analizar(datos_demo())
print(renderizar_markdown(informe))
```

## Pruebas

```powershell
python -m unittest test_analisis_fuerza_unilateral.py -v
```

