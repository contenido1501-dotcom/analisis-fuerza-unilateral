"""Pruebas unitarias del módulo analisis_fuerza_unilateral."""

import unittest
from pathlib import Path

from analisis_fuerza_unilateral import (
    analizar,
    ajustar_perfil_fv,
    calcular_lsi,
    cargar_csv_dir,
    cargar_json,
    datos_demo,
    estimar_1rm,
    fmt,
    generar_graficas,
    graficar_perfil_fv,
    main,
    normalizar_pierna,
    potencia_w,
    renderizar_markdown,
    tonelaje,
)

BASE = Path(__file__).resolve().parent


class Test1RM(unittest.TestCase):
    def test_directa(self):
        self.assertEqual(estimar_1rm(100, 1), 100)
        self.assertEqual(estimar_1rm(92.5), 92.5)

    def test_epley(self):
        self.assertAlmostEqual(estimar_1rm(80, 5, "epley"), 80 * (1 + 5 / 30))

    def test_brzycki(self):
        self.assertAlmostEqual(estimar_1rm(80, 5, "brzycki"), 80 * 36 / 32)

    def test_otras_formulas(self):
        self.assertAlmostEqual(estimar_1rm(80, 5, "lombardi"), 80 * 5 ** 0.1)
        self.assertAlmostEqual(estimar_1rm(80, 5, "oconner"), 80 * (1 + 5 / 40))
        self.assertAlmostEqual(estimar_1rm(80, 5, "wathen"), 100 * 80 / (48.8 + 53.8 * __import__("math").exp(-0.075 * 5)))

    def test_validaciones(self):
        with self.assertRaises(ValueError):
            estimar_1rm(0, 1)
        with self.assertRaises(ValueError):
            estimar_1rm(60, 0)
        with self.assertRaises(ValueError):
            estimar_1rm(60, 40, "brzycki")
        with self.assertRaises(ValueError):
            estimar_1rm(60, 5, "desconocida")


class TestLSI(unittest.TestCase):
    def test_lsi_y_asimetria(self):
        r = calcular_lsi(88, 100)
        self.assertAlmostEqual(r.lsi, 88.0)
        self.assertAlmostEqual(r.asimetria_pct, 12.0)
        self.assertEqual(r.pierna_debil, "izquierda")
        self.assertEqual(r.pierna_fuerte, "derecha")
        self.assertAlmostEqual(r.diferencia_abs, 12.0)
        self.assertIn("moderado", r.nivel)

    def test_pierna_derecha_debil(self):
        r = calcular_lsi(100, 80)
        self.assertEqual(r.pierna_debil, "derecha")
        self.assertAlmostEqual(r.lsi, 80.0)
        self.assertIn("alto", r.nivel)

    def test_umbrales(self):
        self.assertIn("Sin riesgo", calcular_lsi(90, 100).nivel)
        self.assertIn("Sin riesgo", calcular_lsi(85, 100, umbral_alerta=15, umbral_riesgo=20).nivel)
        self.assertIn("moderado", calcular_lsi(89, 100).nivel)
        self.assertIn("alto", calcular_lsi(84, 100).nivel)

    def test_ambas_cero(self):
        with self.assertRaises(ValueError):
            calcular_lsi(0, 0)

    def test_normalizar_pierna(self):
        self.assertEqual(normalizar_pierna(" Izq "), "izquierda")
        self.assertEqual(normalizar_pierna("D"), "derecha")
        self.assertEqual(normalizar_pierna("right"), "derecha")
        with self.assertRaises(ValueError):
            normalizar_pierna("central")


class TestFV(unittest.TestCase):
    def test_potencia(self):
        self.assertAlmostEqual(potencia_w(40, 0.86), 40 * 9.81 * 0.86)
        self.assertAlmostEqual(potencia_w(40, 0.86, masa_corporal_kg=75, fraccion_peso_corporal=0.25),
                               (40 + 18.75) * 9.81 * 0.86)

    def test_ajuste_lineal_exacto(self):
        # F = 1000 - 700*v  =>  F0 = 1000, v0 = 1000/700, Pmax = F0*v0/4
        velocidades = [1.2, 1.0, 0.8, 0.6]
        fuerzas = [1000 - 700 * v for v in velocidades]
        cargas = [f / 9.81 for f in fuerzas]
        p = ajustar_perfil_fv(list(zip(cargas, velocidades)), "izquierda")
        self.assertIsNotNone(p)
        self.assertAlmostEqual(p.fuerza_maxima_N, 1000)
        self.assertAlmostEqual(p.pendiente_sfv, -700)
        self.assertAlmostEqual(p.velocidad_maxima_mps, 1000 / 700)
        self.assertAlmostEqual(p.potencia_maxima_W, 1000 * (1000 / 700) / 4)
        self.assertAlmostEqual(p.r2, 1.0)

    def test_pocos_puntos(self):
        self.assertIsNone(ajustar_perfil_fv([(20, 1.1)], "izquierda"))

    def test_pendiente_positiva_rechazada(self):
        with self.assertRaises(ValueError):
            ajustar_perfil_fv([(20, 0.8), (40, 1.1)], "izquierda")


class TestTonelaje(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(tonelaje(4, 8, 24), 768)
        self.assertEqual(tonelaje(3, 6, 40), 720)


class TestIntegracion(unittest.TestCase):
    def test_json_y_csv_dan_el_mismo_informe(self):
        inf_json = analizar(cargar_json(BASE / "datos_ejemplo.json"))
        inf_csv = analizar(cargar_csv_dir(BASE / "datos_ejemplo"))
        self.assertEqual(renderizar_markdown(inf_json), renderizar_markdown(inf_csv))

    def test_demo_coincide_con_json(self):
        inf_demo = analizar(datos_demo())
        inf_json = analizar(cargar_json(BASE / "datos_ejemplo.json"))
        self.assertEqual(renderizar_markdown(inf_demo), renderizar_markdown(inf_json))

    def test_informe_contiene_secciones_y_alertas(self):
        texto = renderizar_markdown(analizar(datos_demo()))
        for esperado in (
            "Test de fuerza unilateral", "LSI", "Perfil Fuerza-Velocidad",
            "Tonelaje", "1RM · Sentadilla", "Pmax", "88,00%", "⚠️",
        ):
            self.assertIn(esperado, texto)
        self.assertEqual(fmt(12.345, 2), "12,35")

    def test_cli_y_grafica(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp) / "informe.md"
            grafica = Path(tmp) / "fv.png"
            codigo = main([
                "--csv-dir", str(BASE / "datos_ejemplo"),
                "--salida", str(salida),
                "--grafica", str(grafica),
            ])
            self.assertEqual(codigo, 0)
            self.assertTrue(salida.exists())
            self.assertTrue(grafica.exists())
            self.assertGreater(grafica.stat().st_size, 1000)

    def test_generar_graficas(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            rutas = generar_graficas(analizar(datos_demo()), Path(tmp))
            self.assertEqual(len(rutas), 3)
            for ruta in rutas:
                self.assertTrue(ruta.exists())
                self.assertGreater(ruta.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
