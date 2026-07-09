# -*- coding: utf-8 -*-
"""
================================================================================
 NextGen AML — SCRIPT 1: FINANCIAL SANDBOX (versión NextGen Bank)
================================================================================
Trabajo Fin de Máster (TFM): «NextGen AML: ecosistema adversarial de IA para la
detección y anticipación del blanqueo de capitales con GNNs y Reinforcement
Learning». Máster Universitario en Tecnologías Financieras — Universidad
Pontificia Comillas (ICAI).

Este módulo construye un SISTEMA FINANCIERO SINTÉTICO centrado en un banco
interno único, NextGen Bank, y lo representa como un GRAFO DIRIGIDO MULTI-ARISTA
(networkx.MultiDiGraph). Sobre este grafo operarán después el agente ATACANTE
(Script 2, Reinforcement Learning) y el agente DEFENSOR (Script 3,
GNNs/Transformers).

NOVEDADES respecto a versiones anteriores del Sandbox:
  - Los datos de CLIENTES y CONTACTOS, y de PAÍSES/BANCOS, se CARGAN desde dos
    ficheros Excel (no se inventan nombres).
  - Sistema centrado en NextGen Bank (1 nodo central), del que son clientes las
    150 personas principales.
  - Taxonomía de 4 clases de nodo: banco central, clientes, personas asociadas
    (titulares de cuentas externas) y entidades externas (bancos, exchanges,
    apps de inversión y wallets).
  - Escala de riesgo de 6 niveles (Muy bajo … Muy alto) en todo el sistema.
  - Modelo de FLUJOS por cliente: sencillos (lícitos) vs complejos (ilícitos,
    multi-hop = las 5 tipologías), con titulares y sentido en cada transacción y
    reglas estrictas de quién puede interactuar con quién.
  - Visualización 3D interactiva en HTML con aristas curvas, color por sentido,
    estilo lícito/ilícito (puntos blancos), hover por arista y estética futurista.

NOTA: Es una PRUEBA DE CONCEPTO (demo) académica, funcional y completa, pensada
para ejecutarse de arriba abajo en Google Colab SIN ERRORES, usando numpy,
pandas, networkx, matplotlib, plotly y openpyxl.
--------------------------------------------------------------------------------
"""

# ==============================================================================
# 0) INSTALACIÓN OPCIONAL DE DEPENDENCIAS (en Google Colab YA vienen instaladas)
# ==============================================================================
# Todas estas librerías están preinstaladas en Colab. La línea se deja comentada
# por si se ejecutase en un entorno donde faltara alguna. El código NO depende de
# instalar nada nuevo.
#
# !pip install pandas numpy networkx matplotlib plotly openpyxl --quiet


# ==============================================================================
# 1) IMPORTS
# ==============================================================================
import os
import random
import secrets                       # entropía no determinista para la semilla aleatoria
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D  # leyendas personalizadas
import plotly.graph_objects as go    # grafo 3D interactivo

# En Google Colab `%matplotlib inline` está activo por defecto; las figuras 2D se
# muestran en línea con plt.show(). La figura 3D de Plotly se muestra con
# fig.show() y se exporta a HTML autónomo.


# ==============================================================================
# 2) ESCALA DE RIESGO (6 NIVELES) Y CATÁLOGO DE ENTIDADES CON NOMBRE
# ==============================================================================
# Escala canónica de riesgo (mayor entero = más riesgo). Se usa para el KYC de
# los clientes, el riesgo de jurisdicción/país y el riesgo de cada entidad.
ESCALA_RIESGO = {
    "Muy bajo": 1, "Bajo": 2, "Medio bajo": 3,
    "Medio alto": 4, "Alto": 5, "Muy alto": 6,
}
NIVELES_RIESGO = list(ESCALA_RIESGO.keys())  # orden de menor a mayor riesgo

# Entidades externas CON NOMBRE (14). Valores de riesgo/regulación razonables y
# fácilmente ajustables por el usuario. node_id = "ENT_" + slug(nombre).
ENTIDADES_CON_NOMBRE = [
    # Exchanges (2)
    {"nombre": "Binance",              "tipo_entidad": "exchange_cripto", "jurisdiccion": "Global/Malta", "riesgo": "Alto",       "regulado": False},
    {"nombre": "Coinbase",             "tipo_entidad": "exchange_cripto", "jurisdiccion": "EE. UU.",      "riesgo": "Medio alto", "regulado": True},
    # Bancos con nombre (8)
    {"nombre": "BBVA",                 "tipo_entidad": "banco", "jurisdiccion": "España",       "riesgo": "Bajo",     "regulado": True},
    {"nombre": "Banco Santander",      "tipo_entidad": "banco", "jurisdiccion": "España",       "riesgo": "Bajo",     "regulado": True},
    {"nombre": "BNP Paribas",          "tipo_entidad": "banco", "jurisdiccion": "Francia",      "riesgo": "Bajo",     "regulado": True},
    {"nombre": "Deutsche Bank",        "tipo_entidad": "banco", "jurisdiccion": "Alemania",     "riesgo": "Muy bajo", "regulado": True},
    {"nombre": "JPMorgan Chase",       "tipo_entidad": "banco", "jurisdiccion": "EE. UU.",      "riesgo": "Bajo",     "regulado": True},
    {"nombre": "Bank of America",      "tipo_entidad": "banco", "jurisdiccion": "EE. UU.",      "riesgo": "Bajo",     "regulado": True},
    {"nombre": "HSBC",                 "tipo_entidad": "banco", "jurisdiccion": "Reino Unido",  "riesgo": "Bajo",     "regulado": True},
    {"nombre": "ICBC",                 "tipo_entidad": "banco", "jurisdiccion": "China",        "riesgo": "Medio bajo","regulado": True},
    # Apps de inversión (2)
    {"nombre": "Trade Republic",       "tipo_entidad": "app_inversion", "jurisdiccion": "Alemania", "riesgo": "Bajo", "regulado": True},
    {"nombre": "Interactive Brokers",  "tipo_entidad": "app_inversion", "jurisdiccion": "EE. UU.",  "riesgo": "Bajo", "regulado": True},
    # Wallets (2)
    {"nombre": "MetaMask",             "tipo_entidad": "wallet", "jurisdiccion": "Global", "riesgo": "Muy alto", "regulado": False},
    {"nombre": "Trust Wallet",         "tipo_entidad": "wallet", "jurisdiccion": "Global", "riesgo": "Alto",     "regulado": False},
]


# ==============================================================================
# 3) CONFIGURACIÓN CENTRAL
# ==============================================================================
# Todos los parámetros relevantes están centralizados aquí. Cambiar el
# comportamiento del Sandbox NO requiere tocar el resto del código.
CONFIG = {
    # ---- Rutas de los dos ficheros Excel (en Colab, súbelos a /content/) -----
    "RUTA_EXCEL_CLIENTES": "/content/Clientes_NextGen_Bank_y_asociados.xlsx",
    "RUTA_EXCEL_PAISES":   "/content/Paises_Bancos_Riesgo.xlsx",
    "NOMBRE_EXCEL_CLIENTES": "Clientes_NextGen_Bank_y_asociados.xlsx",
    "NOMBRE_EXCEL_PAISES":   "Paises_Bancos_Riesgo.xlsx",

    # ---- Reproducibilidad ---------------------------------------------------
    # SEMILLA None  -> escenario ALEATORIO nuevo en cada ejecución (la semilla
    #                  efectiva se imprime para poder reproducirlo).
    # SEMILLA <int> -> escenario reproducible e idéntico.
    "SEMILLA": None,

    # ---- Ventana temporal ---------------------------------------------------
    "FECHA_INICIO": datetime(2025, 1, 1),
    "VENTANA_DIAS": 90,               # 3 meses

    # ---- Tamaños (provienen del Excel; se validan al cargar) ----------------
    "N_CLIENTES": 150,
    "CONTACTOS_POR_CLIENTE": 10,

    # ---- Modelo de flujos ---------------------------------------------------
    "INTERACCIONES_CLIENTE_MIN": 20,  # objetivo de interacciones por cliente
    "INTERACCIONES_CLIENTE_MAX": 100,
    "INTERACCIONES_FLUJO_MIN": 1,     # interacciones por flujo
    "INTERACCIONES_FLUJO_MAX": 5,
    "PROB_FLUJO_COMPLEJO": 0.18,      # base de prob. de flujo complejo (se modula por riesgo)
    "MIN_CONTACTOS_DISTINTOS": 3,     # mínimo de contactos distintos por cliente
    "MAX_APARICIONES_PERSONA_FLUJO": 3,  # máx. apariciones de una persona en un flujo
    # Nivel de riesgo (entero) MÍNIMO del cliente para poder hacer flujos
    # complejos/ilícitos (Medio bajo = 3 en adelante).
    "RIESGO_MIN_ILICITO": 3,

    # ---- Entidades: pesos y coberturas --------------------------------------
    "PESO_BANCOS_NOMBRE": 0.60,       # los 8 bancos con nombre acaparan ≥~60 %
    "COBERTURA_NUDGE": 0.35,          # prob. de favorecer una entidad aún no usada
    "COBERTURA_OBJ_BANCOS": 0.70,     # objetivos aproximados de cobertura
    "COBERTURA_OBJ_APPS": 0.70,
    "COBERTURA_OBJ_WALLETS": 0.70,
    "COBERTURA_OBJ_EXCHANGES": 0.50,

    # ---- Ilícito ------------------------------------------------------------
    "PROPORCION_ILICITO": 0.08,       # objetivo orientativo (rango aceptable 5-12 %)
    "PITUFEO_UMBRAL": 10000.0,        # umbral de referencia del pitufeo

    # ---- Visualización ------------------------------------------------------
    "FIGSIZE": (16, 11),              # tamaño figura 2D
    "COLOR_ENVIADA": "#00e5ff",       # cian eléctrico (sentido "enviada")
    "COLOR_RECIBIDA": "#ff4fd8",      # magenta neón (sentido "recibida")
    "COLOR_PUNTOS_ILICITO": "#ffffff",# puntos blancos sobre aristas ilícitas
    "ARCO_RESOLUCION": 10,            # nº de puntos por arco de arista (3D)
    "MAX_ARISTAS_3D": 2500,           # tope de aristas dibujadas en 3D (None = todas)
    "MAX_ARISTAS_2D": 700,            # tope de aristas dibujadas en 2D (legibilidad)
}

# Sectores de actividad plausibles para los clientes.
SECTORES = ["hosteleria", "tecnologia", "construccion", "comercio", "consultoria",
            "inmobiliario", "logistica", "agroalimentario", "textil", "sanitario"]
TIPOS_OPERACION = ["ingreso_efectivo", "retirada_efectivo", "transferencia",
                   "pago_tarjeta", "cambio_divisas", "compra_cripto", "inversion"]
CANALES = ["cajero", "app_movil", "web", "oficina"]


# ==============================================================================
# 4) UTILIDAD: SLUG PARA node_id LEGIBLES (sin librerías externas)
# ==============================================================================
def _slug(texto):
    """Convierte un texto en un identificador legible en MAYÚSCULAS con guiones
    bajos, sin acentos ni caracteres especiales (para construir node_id)."""
    reemplazos = {"Á": "A", "À": "A", "Ä": "A", "É": "E", "È": "E", "Ë": "E",
                  "Í": "I", "Ï": "I", "Ó": "O", "Ò": "O", "Ö": "O", "Ú": "U",
                  "Ü": "U", "Ñ": "N", "Ç": "C"}
    s = str(texto).upper()
    for k, v in reemplazos.items():
        s = s.replace(k, v)
    s = "".join(c if c.isalnum() else "_" for c in s)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


# ==============================================================================
# 5) CARGA DE DATOS DESDE LOS DOS EXCEL (FUENTE DE VERDAD)
# ==============================================================================
def _localizar_fichero(nombre, ruta_preferida):
    """Busca un fichero en varias ubicaciones; si no aparece e intenta subirse en
    Colab (protegido). Devuelve la ruta encontrada o None."""
    candidatos = [ruta_preferida, os.path.join("/content", nombre), nombre,
                  os.path.join(".", nombre)]
    for c in candidatos:
        if c and os.path.exists(c):
            return c
    # Intento de subida en Google Colab (si procede).
    try:
        from google.colab import files  # type: ignore
        print(f"[ACCIÓN] Sube el fichero «{nombre}» cuando se te solicite...")
        subido = files.upload()
        for c in candidatos + [os.path.join("/content", k) for k in subido] + list(subido):
            if c and os.path.exists(c):
                return c
    except Exception:
        pass
    return None


def cargar_datos_excel(config):
    """
    Carga los dos ficheros Excel y devuelve tres DataFrames ya depurados:
        (df_personas, df_contactos, df_paises)

    Valida los recuentos esperados (150 clientes, 1500 contactos = 10/cliente,
    50 países/bancos) e informa por consola. Si falta algún fichero, lanza un
    error claro indicando qué subir.
    """
    print("=" * 72)
    print("CARGA DE DATOS DESDE EXCEL")
    print("=" * 72)

    ruta_cli = _localizar_fichero(config["NOMBRE_EXCEL_CLIENTES"], config["RUTA_EXCEL_CLIENTES"])
    ruta_pai = _localizar_fichero(config["NOMBRE_EXCEL_PAISES"], config["RUTA_EXCEL_PAISES"])
    if ruta_cli is None:
        raise FileNotFoundError(
            f"No se encuentra «{config['NOMBRE_EXCEL_CLIENTES']}». "
            f"Súbelo a /content/ en Colab y vuelve a ejecutar.")
    if ruta_pai is None:
        raise FileNotFoundError(
            f"No se encuentra «{config['NOMBRE_EXCEL_PAISES']}». "
            f"Súbelo a /content/ en Colab y vuelve a ejecutar.")

    # --- Fichero 1: Personas Principales (cabecera en la 4ª fila) ------------
    df_personas = pd.read_excel(ruta_cli, sheet_name="Personas Principales", header=3)
    df_personas.columns = [str(c).strip() for c in df_personas.columns]
    df_personas = df_personas.dropna(subset=["ID Persona"]).reset_index(drop=True)

    # --- Fichero 1: Contactos Asociados (cabecera en la 4ª fila) -------------
    df_contactos = pd.read_excel(ruta_cli, sheet_name="Contactos Asociados", header=3)
    df_contactos.columns = [str(c).strip() for c in df_contactos.columns]
    df_contactos = df_contactos.dropna(subset=["ID Contacto"]).reset_index(drop=True)

    # --- Fichero 2: Paises_Bancos_Riesgo (cabecera en la 1ª fila) ------------
    df_paises = pd.read_excel(ruta_pai, sheet_name="Paises_Bancos_Riesgo", header=0)
    df_paises.columns = [str(c).strip() for c in df_paises.columns]
    df_paises = df_paises.dropna(subset=["País"]).reset_index(drop=True)

    # --- Validaciones de recuentos ------------------------------------------
    n_cli, n_con, n_pai = len(df_personas), len(df_contactos), len(df_paises)
    print(f"  Personas principales (clientes) : {n_cli}  (esperado 150)")
    print(f"  Contactos asociados             : {n_con}  (esperado 1500)")
    print(f"  Países/bancos                   : {n_pai}  (esperado 50)")
    cont_por_cli = df_contactos["ID Persona Principal"].value_counts()
    diez_por_cliente = bool((cont_por_cli == config["CONTACTOS_POR_CLIENTE"]).all())
    if n_cli != 150:
        print(f"  [AVISO] Se esperaban 150 clientes y hay {n_cli}.")
    if n_con != 1500:
        print(f"  [AVISO] Se esperaban 1500 contactos y hay {n_con}.")
    if not diez_por_cliente:
        print("  [AVISO] No todos los clientes tienen exactamente 10 contactos.")
    if n_pai != 50:
        print(f"  [AVISO] Se esperaban 50 países/bancos y hay {n_pai}.")
    print("  Carga completada.\n")
    return df_personas, df_contactos, df_paises


# ==============================================================================
# 6) CLASE PRINCIPAL: FinancialSandbox
# ==============================================================================
class FinancialSandbox:
    """
    Genera el sistema financiero sintético de NextGen Bank como un grafo dirigido
    multi-arista (networkx.MultiDiGraph).

    Atributos públicos de salida (los consumirán los Scripts 2 y 3):
        - self.grafo             : MultiDiGraph (banco + clientes + personas activas + entidades).
        - self.df_clientes       : un cliente por fila (incluye ground truth de cuenta).
        - self.df_personas       : personas asociadas (cliente -> contacto) y si participan.
        - self.df_entidades      : entidades externas con sus atributos.
        - self.df_transacciones  : una transacción por fila, ordenada por timestamp.
        - self.metadatos_esquemas: dict {id_esquema -> {tipologia, profundidad, n_operaciones}}.
    """

    # -------------------------------------------------------------------------
    def __init__(self, config):
        """Inicializa el Sandbox: guarda config, fija la semilla (aleatoria o
        fija) y crea el grafo vacío y los índices internos."""
        self.config = dict(config)

        # --- Semilla: aleatoria por defecto (None) o fija (entero) ----------
        if self.config.get("SEMILLA") is None:
            self.semilla = secrets.randbelow(2 ** 32)
        else:
            self.semilla = int(self.config["SEMILLA"])
        random.seed(self.semilla)
        np.random.seed(self.semilla)

        # Grafo dirigido multi-arista (no se pierde ninguna transacción).
        self.grafo = nx.MultiDiGraph()

        # Ventana temporal.
        self.fecha_inicio = self.config["FECHA_INICIO"]
        self.ventana_dias = self.config["VENTANA_DIAS"]

        # Contadores e índices.
        self._contador_tx = 0
        self._contador_flujo = 0
        self._contador_esquema = {}      # {tipologia: n}
        self.metadatos_esquemas = {}     # {id_esquema: {...}}

        self.ids_clientes = []           # ["P001", ...]
        self.info_cliente = {}           # node_id -> attrs (acceso rápido)
        self.contactos_de = {}           # id_cliente -> [ {id_contacto, nombre}, ... ]
        self.nombre_persona = {}         # id_contacto -> nombre
        self.cliente_de_persona = {}     # id_contacto -> id_cliente
        self.entidad_persona = {}        # id_contacto -> node_id de su entidad (cuenta)

        self.entidades = {}              # node_id -> attrs
        self.entidades_por_tipo = {}     # tipo_entidad -> [node_id]
        self._peso_banco = {}            # node_id banco -> peso de muestreo
        self._entidades_usadas = set()   # cobertura: entidades que han aparecido
        self._personas_activas = set()   # personas que participan en alguna tx

        self._interacciones_cliente = {} # id_cliente -> nº interacciones de sus flujos
        self._contactos_usados_cliente = {}  # id_cliente -> set(id_contacto)

        # DataFrames de datos crudos del Excel.
        self._df_personas_xls = None
        self._df_contactos_xls = None
        self._df_paises_xls = None

        # Salidas.
        self.df_clientes = None
        self.df_personas = None
        self.df_entidades = None
        self.df_transacciones = None

    # =========================================================================
    # 6.1) UTILIDADES INTERNAS
    # =========================================================================
    def _siguiente_id_tx(self):
        self._contador_tx += 1
        return f"T{self._contador_tx:07d}"

    def _siguiente_id_flujo(self):
        self._contador_flujo += 1
        return f"F{self._contador_flujo:06d}"

    def _nuevo_id_esquema(self, tipologia):
        n = self._contador_esquema.get(tipologia, 0) + 1
        self._contador_esquema[tipologia] = n
        return f"ESQ_{tipologia}_{n:03d}"

    def _clase_nodo(self, node_id):
        """Devuelve la clase del nodo: 'banco_central', 'cliente', 'persona',
        'entidad' o None."""
        if node_id in self.grafo:
            return self.grafo.nodes[node_id].get("tipo_nodo")
        return None

    def _ts(self, dia, hora=None, minuto=None):
        """Construye un timestamp dentro de la ventana temporal."""
        dia = float(max(0, min(self.ventana_dias, dia)))
        base = self.fecha_inicio + timedelta(days=dia)
        if hora is None:
            hora = random.randint(7, 21)
        if minuto is None:
            minuto = random.randint(0, 59)
        return base.replace(hour=int(hora) % 24, minute=int(minuto),
                            second=0, microsecond=0)

    def _canal_para(self, tipo_operacion):
        if tipo_operacion in ("ingreso_efectivo", "retirada_efectivo"):
            return random.choice(["cajero", "oficina"])
        if tipo_operacion in ("compra_cripto", "cambio_divisas", "inversion"):
            return random.choice(["app_movil", "web"])
        if tipo_operacion == "pago_tarjeta":
            return random.choice(["web", "app_movil"])
        return random.choice(["app_movil", "web", "oficina"])

    def _juris_de(self, node_id, entidad_implicada=None):
        """Jurisdicción asociada a un extremo de una transacción."""
        clase = self._clase_nodo(node_id)
        if clase == "cliente":
            return self.info_cliente[node_id]["nacionalidad"]
        if clase == "banco_central":
            return "España"
        if clase == "entidad":
            return self.entidades[node_id]["jurisdiccion"]
        # persona: su jurisdicción es la de la entidad donde opera en este salto
        if entidad_implicada is not None:
            ent = self._entidad_por_nombre(entidad_implicada)
            if ent is not None:
                return ent["jurisdiccion"]
        return "Desconocida"

    def _entidad_por_nombre(self, nombre):
        for attrs in self.entidades.values():
            if attrs["nombre"] == nombre:
                return attrs
        return None

    def _nombre_titular(self, node_id, entidad_implicada=None):
        """Nombre del titular de la cuenta representada por un extremo."""
        clase = self._clase_nodo(node_id)
        if clase == "cliente":
            return self.info_cliente[node_id]["nombre"]
        if clase == "banco_central":
            return "NextGen Bank"
        if clase == "persona":
            return self.grafo.nodes[node_id]["nombre"]
        if clase == "entidad":
            return self.entidades[node_id]["nombre"]
        return str(node_id)

    # =========================================================================
    # 6.2) GENERACIÓN DE NODOS
    # =========================================================================
    def cargar_datos(self):
        """Carga los Excel y construye los índices internos de clientes,
        contactos y países."""
        dfp, dfc, dfpa = cargar_datos_excel(self.config)
        self._df_personas_xls, self._df_contactos_xls, self._df_paises_xls = dfp, dfc, dfpa

        # Índice de contactos por cliente (FIJOS).
        for _, fila in dfc.iterrows():
            idc = str(fila["ID Contacto"]).strip()
            idp = str(fila["ID Persona Principal"]).strip()
            nombre = str(fila["Nombre Completo Contacto"]).strip()
            self.contactos_de.setdefault(idp, []).append({"id_contacto": idc, "nombre": nombre})
            self.nombre_persona[idc] = nombre
            self.cliente_de_persona[idc] = idp

    def generar_banco_central(self):
        """Crea el nodo central NextGen Bank (aparece una sola vez)."""
        self.grafo.add_node(
            "NEXTGEN_BANK", node_id="NEXTGEN_BANK", nombre="NextGen Bank",
            tipo_nodo="banco_central", jurisdiccion="España",
            riesgo="Muy bajo", regulado=True)

    def generar_entidades(self):
        """Crea las 64 entidades externas (14 con nombre + 50 bancos del Excel)
        y prepara los pesos de muestreo de bancos."""
        # Entidades con nombre.
        for ent in ENTIDADES_CON_NOMBRE:
            node_id = "ENT_" + _slug(ent["nombre"])
            self._registrar_entidad(node_id, ent["nombre"], ent["tipo_entidad"],
                                    ent["jurisdiccion"], ent["riesgo"], ent["regulado"])

        # 50 bancos del Excel (uno por país; hereda el riesgo del país).
        bancos_excel = []
        for _, fila in self._df_paises_xls.iterrows():
            pais = str(fila["País"]).strip()
            banco = str(fila["Banco"]).strip()
            riesgo = str(fila["Riesgo banco"]).strip()
            node_id = "ENT_BANK_" + _slug(pais)
            if node_id in self.entidades:  # robustez ante duplicados
                node_id += "_" + _slug(banco)[:6]
            self._registrar_entidad(node_id, banco, "banco", pais, riesgo, True)
            bancos_excel.append(node_id)

        # Pesos de muestreo de bancos: los 8 con nombre acaparan ≥~60 %.
        bancos_nombre = [nid for nid in self.entidades_por_tipo.get("banco", [])
                         if nid not in bancos_excel]
        peso_nombre_total = self.config["PESO_BANCOS_NOMBRE"]
        peso_excel_total = 1.0 - peso_nombre_total
        if bancos_nombre:
            for nid in bancos_nombre:
                self._peso_banco[nid] = peso_nombre_total / len(bancos_nombre)
        if bancos_excel:
            for nid in bancos_excel:
                self._peso_banco[nid] = peso_excel_total / len(bancos_excel)

    def _registrar_entidad(self, node_id, nombre, tipo_entidad, jurisdiccion, riesgo, regulado):
        """Añade una entidad como nodo y la indexa."""
        attrs = {"node_id": node_id, "nombre": nombre, "tipo_nodo": "entidad",
                 "tipo_entidad": tipo_entidad, "jurisdiccion": jurisdiccion,
                 "riesgo": riesgo, "regulado": bool(regulado)}
        self.grafo.add_node(node_id, **attrs)
        self.entidades[node_id] = attrs
        self.entidades_por_tipo.setdefault(tipo_entidad, []).append(node_id)

    def generar_clientes(self):
        """Crea los 150 nodos cliente con todos sus atributos, asignando la
        nacionalidad correlacionada con su riesgo_kyc."""
        # Lista de países con su riesgo (entero) para el muestreo correlacionado.
        paises = [(str(f["País"]).strip(), str(f["Riesgo país"]).strip())
                  for _, f in self._df_paises_xls.iterrows()]

        for _, fila in self._df_personas_xls.iterrows():
            node_id = str(fila["ID Persona"]).strip()
            nombre = str(fila["Nombre Completo"]).strip()
            riesgo_kyc = str(fila["Nivel de Riesgo"]).strip()
            nivel_cli = ESCALA_RIESGO.get(riesgo_kyc, 3)

            # Nacionalidad correlacionada con el riesgo del cliente.
            nacionalidad, nacionalidad_riesgo = self._pais_correlacionado(paises, nivel_cli)

            ingresos, gastos, saldo = self._finanzas_cliente(nivel_cli)

            attrs = {
                "node_id": node_id, "nombre": nombre, "tipo_nodo": "cliente",
                "banco": "NextGen Bank", "riesgo_kyc": riesgo_kyc,
                "nacionalidad": nacionalidad, "nacionalidad_riesgo": nacionalidad_riesgo,
                "sector_actividad": random.choice(SECTORES),
                "ingresos_declarados": ingresos, "gastos_declarados": gastos,
                "saldo": saldo, "rol_red": "ninguno", "es_ilicito": False,
            }
            self.grafo.add_node(node_id, **attrs)
            self.info_cliente[node_id] = attrs
            self.ids_clientes.append(node_id)
            self._interacciones_cliente[node_id] = 0
            self._contactos_usados_cliente[node_id] = set()

    def _pais_correlacionado(self, paises, nivel_cli):
        """Elige un país cuyo riesgo se parezca al del cliente (ponderado)."""
        pesos = []
        for _, riesgo_pais in paises:
            nivel_pais = ESCALA_RIESGO.get(riesgo_pais, 3)
            # Cuanto más cerca el riesgo del país al del cliente, más probable.
            pesos.append(math.exp(-abs(nivel_pais - nivel_cli) / 1.2))
        idx = random.choices(range(len(paises)), weights=pesos, k=1)[0]
        return paises[idx][0], paises[idx][1]

    def _finanzas_cliente(self, nivel_cli):
        """Devuelve (ingresos, gastos, saldo) plausibles para un particular."""
        base = random.uniform(1500, 8000)
        if random.random() < 0.15:  # minoría con ingresos altos
            base = random.uniform(8000, 30000)
        ingresos = round(base, 2)
        gastos = round(ingresos * random.uniform(0.5, 0.9), 2)
        saldo = round(max(0.0, (ingresos - gastos) * random.uniform(1.0, 8.0)), 2)
        return ingresos, gastos, saldo

    def _asegurar_persona_nodo(self, id_contacto):
        """Añade (si no existe) el nodo de una persona asociada que participa,
        incluyendo la ENTIDAD donde tiene su cuenta (asignada en construir_escenario)."""
        if id_contacto not in self.grafo:
            ent_id = self.entidad_persona.get(id_contacto)
            ent = self.entidades.get(ent_id, {})
            self.grafo.add_node(
                id_contacto, node_id=id_contacto,
                nombre=self.nombre_persona.get(id_contacto, id_contacto),
                tipo_nodo="persona",
                cliente_asociado=self.cliente_de_persona.get(id_contacto),
                entidad=ent_id, entidad_nombre=ent.get("nombre"),
                entidad_tipo=ent.get("tipo_entidad"))
        self._personas_activas.add(id_contacto)

    def _asignar_entidades_personas(self):
        """Asigna a CADA una de las 1500 personas asociadas la ENTIDAD donde tiene
        su cuenta (una de las 64), de forma aleatoria por ejecución (reproducible
        con la semilla) y con sesgo realista: los contactos de clientes de mayor
        riesgo tienen más probabilidad de cuenta en exchange/wallet (cripto), y los
        de bajo riesgo, en bancos. Guarda el resultado en self.entidad_persona."""
        # Pesos por tipo de entidad según la banda de riesgo del cliente asociado.
        pesos_por_banda = {
            "bajo":  {"banco": 0.85, "app_inversion": 0.08, "exchange_cripto": 0.04, "wallet": 0.03},
            "medio": {"banco": 0.65, "app_inversion": 0.10, "exchange_cripto": 0.13, "wallet": 0.12},
            "alto":  {"banco": 0.40, "app_inversion": 0.08, "exchange_cripto": 0.28, "wallet": 0.24},
        }
        for idc, idp in self.cliente_de_persona.items():
            nivel = ESCALA_RIESGO.get(self.info_cliente.get(idp, {}).get("riesgo_kyc"), 3)
            banda = "bajo" if nivel <= 2 else ("alto" if nivel >= 5 else "medio")
            wt = pesos_por_banda[banda]
            tipo = random.choices(list(wt.keys()), weights=list(wt.values()), k=1)[0]
            candidatos = self.entidades_por_tipo.get(tipo, []) or list(self.entidades.keys())
            if tipo == "banco":
                pesos = [self._peso_banco.get(nid, 1.0) for nid in candidatos]
                ent = random.choices(candidatos, weights=pesos, k=1)[0]
            else:
                ent = random.choice(candidatos)
            self.entidad_persona[idc] = ent

    # =========================================================================
    # 6.3) SELECCIÓN DE ENTIDADES (PESOS + COBERTURA + SESGO DE RIESGO)
    # =========================================================================
    def _elegir_entidad(self, tipos=None, sesgo=None):
        """
        Elige el node_id de una entidad externa.

        tipos : lista de tipo_entidad permitidos (None = todos).
        sesgo : None | "alto" | "bajo" -> sesga hacia entidades de mayor / menor
                riesgo (para flujos ilícitos / lícitos respectivamente).
        Aplica pesos de banco (con nombre vs Excel) y un empujón de cobertura.
        """
        if tipos is None:
            tipos = list(self.entidades_por_tipo.keys())
        candidatos = []
        for t in tipos:
            candidatos.extend(self.entidades_por_tipo.get(t, []))
        if not candidatos:
            candidatos = list(self.entidades.keys())

        # Empujón de cobertura: a veces, prioriza entidades aún no usadas.
        no_usadas = [c for c in candidatos if c not in self._entidades_usadas]
        if no_usadas and random.random() < self.config["COBERTURA_NUDGE"]:
            candidatos = no_usadas

        pesos = []
        for nid in candidatos:
            attrs = self.entidades[nid]
            peso = self._peso_banco.get(nid, 1.0) if attrs["tipo_entidad"] == "banco" else 1.0
            nivel = ESCALA_RIESGO.get(attrs["riesgo"], 3)
            if sesgo == "alto":
                peso *= (nivel ** 2)
            elif sesgo == "bajo":
                peso *= ((7 - nivel) ** 2)
            pesos.append(max(peso, 1e-6))
        return random.choices(candidatos, weights=pesos, k=1)[0]

    # =========================================================================
    # 6.4) AÑADIR TRANSACCIONES (ARISTAS) AL GRAFO
    # =========================================================================
    def _agregar_tx(self, origen, destino, importe, timestamp, tipo_operacion,
                    titular_rem, titular_dest, entidad_implicada, sentido,
                    id_flujo, es_ilicito=False, tipologia=None, id_esquema=None):
        """Añade una transacción (arista) con TODOS sus atributos. Devuelve el
        id_transaccion (que actúa como key de la arista en el MultiDiGraph)."""
        # Coherencia: si un extremo es una persona asociada, la entidad implicada
        # es la de SU cuenta (cada persona tiene una entidad asignada). Si el
        # dinero va a la cuenta de la persona (destino) o sale de ella hacia un
        # cliente/otra persona, la entidad es la de esa persona; si la persona
        # envía a una ENTIDAD concreta, se respeta esa entidad de destino.
        if self._clase_nodo(destino) == "persona":
            ent_id = self.entidad_persona.get(destino)
            if ent_id is not None:
                entidad_implicada = self.entidades[ent_id]["nombre"]
        elif self._clase_nodo(origen) == "persona" and self._clase_nodo(destino) != "entidad":
            ent_id = self.entidad_persona.get(origen)
            if ent_id is not None:
                entidad_implicada = self.entidades[ent_id]["nombre"]
        id_tx = self._siguiente_id_tx()
        if entidad_implicada is not None:
            self._entidades_usadas.add("ENT_" + _slug(entidad_implicada))  # marca aproximada
            ent = self._entidad_por_nombre(entidad_implicada)
            if ent is not None:
                self._entidades_usadas.add(ent["node_id"])
        self.grafo.add_edge(
            origen, destino, key=id_tx,
            id_transaccion=id_tx, id_flujo=id_flujo,
            origen=origen, destino=destino,
            importe=round(float(importe), 2), timestamp=timestamp,
            tipo_operacion=tipo_operacion, canal=self._canal_para(tipo_operacion),
            titular_remitente=titular_rem, titular_destinatario=titular_dest,
            entidad_implicada=entidad_implicada,
            jurisdiccion_origen=self._juris_de(origen, entidad_implicada),
            jurisdiccion_destino=self._juris_de(destino, entidad_implicada),
            sentido=sentido,
            es_ilicito=bool(es_ilicito), tipologia=tipologia, id_esquema=id_esquema)
        return id_tx

    _PRIORIDAD_ROL = {"ninguno": 0, "destino": 1, "intermediario": 2, "origen": 3}

    def _marcar_cliente(self, node_id, rol):
        """Marca un cliente como ilícito y asigna su rol (conserva el de mayor
        prioridad si participa en varios esquemas)."""
        if self._clase_nodo(node_id) != "cliente":
            return
        attrs = self.grafo.nodes[node_id]
        attrs["es_ilicito"] = True
        if self._PRIORIDAD_ROL.get(rol, 0) > self._PRIORIDAD_ROL.get(attrs.get("rol_red", "ninguno"), 0):
            attrs["rol_red"] = rol
        self.info_cliente[node_id]["es_ilicito"] = True
        self.info_cliente[node_id]["rol_red"] = attrs["rol_red"]

    def _backbone_ingreso(self, cliente, dia, importe):
        """Arista de respaldo NextGen Bank -> cliente (dinero que entra al cliente
        por su banco). No cuenta como interacción de flujo."""
        ts = self._ts(dia)
        self._agregar_tx(
            "NEXTGEN_BANK", cliente, importe, ts, "transferencia",
            "NextGen Bank", self.info_cliente[cliente]["nombre"], None, "recibida",
            id_flujo=f"BACKBONE_{cliente}")

    def _backbone_retorno(self, cliente, dia, importe):
        """Arista de respaldo cliente -> NextGen Bank (el dinero vuelve al banco).
        Es backbone (no cuenta dentro del límite de 1-5 interacciones del flujo)."""
        ts = self._ts(dia)
        self._agregar_tx(
            cliente, "NEXTGEN_BANK", importe, ts, "transferencia",
            self.info_cliente[cliente]["nombre"], "NextGen Bank", None, "enviada",
            id_flujo=f"BACKBONE_{cliente}")

    # =========================================================================
    # 6.5) GENERACIÓN DE FLUJOS POR CLIENTE
    # =========================================================================
    def generar_actividad(self):
        """
        PASO 2 — Genera TODA la ACTIVIDAD (transacciones) sobre un escenario base
        ya construido. REQUIERE haber llamado antes a construir_escenario().

        En el proyecto, será el Script 2 (agente atacante, RL) quien invoque este
        método (o directamente los métodos inyectar_*) sobre el tablero base. Toda
        la lógica y los parámetros se conservan EXACTAMENTE igual.

        Para cada cliente genera sus flujos a lo largo de la ventana temporal:
          - 3 flujos sencillos "semilla" hacia 3 contactos distintos (garantiza
            el mínimo de contactos distintos).
          - flujos adicionales hasta alcanzar el objetivo de interacciones
            [20,100], la mayoría sencillos/lícitos y una minoría complejos/ilícitos.
          - aristas de respaldo (backbone) NextGen Bank <-> cliente.
        Tras generar la actividad, (re)construye los DataFrames completos (incluido
        df_transacciones) y valida la coherencia.
        """
        # Requiere el escenario ya construido (nodos cliente presentes).
        if not self.ids_clientes:
            raise RuntimeError(
                "generar_actividad() requiere construir_escenario() previo "
                "(no hay clientes en el grafo).")
        cfg = self.config
        for cliente in self.ids_clientes:
            info = self.info_cliente[cliente]
            nivel = ESCALA_RIESGO.get(info["riesgo_kyc"], 3)
            elegible_ilicito = nivel >= cfg["RIESGO_MIN_ILICITO"]
            # Sesgo de probabilidad de flujo complejo según el riesgo del cliente.
            # (Se modula a la baja para mantener lo ilícito en MINORÍA realista y
            #  para que algunos clientes elegibles no hagan ningún flujo complejo.)
            factor = {3: 0.20, 4: 0.35, 5: 0.50, 6: 0.70}.get(nivel, 0.0)
            p_complejo = cfg["PROB_FLUJO_COMPLEJO"] * factor if elegible_ilicito else 0.0

            objetivo = random.randint(cfg["INTERACCIONES_CLIENTE_MIN"],
                                      cfg["INTERACCIONES_CLIENTE_MAX"])

            # Backbone: 2-4 ingresos mensuales del banco (conexión garantizada).
            for _ in range(random.randint(2, 4)):
                self._backbone_ingreso(cliente, random.randint(0, self.ventana_dias),
                                       round(info["ingresos_declarados"] * random.uniform(0.5, 1.0), 2))

            # --- 3 flujos semilla: 3 contactos distintos (mín. garantizado) --
            contactos = list(self.contactos_de.get(cliente, []))
            random.shuffle(contactos)
            semillas = contactos[:cfg["MIN_CONTACTOS_DISTINTOS"]]
            realizado = 0
            for contacto in semillas:
                if realizado >= objetivo:
                    break
                self._flujo_sencillo(cliente, n_int=1, contacto_forzado=contacto)
                realizado += 1

            # --- Flujos adicionales hasta el objetivo ------------------------
            while realizado < objetivo:
                restante = objetivo - realizado
                hacer_complejo = (random.random() < p_complejo) and (restante >= 3)
                if hacer_complejo:
                    n_int = random.randint(3, min(cfg["INTERACCIONES_FLUJO_MAX"], restante))
                    self._flujo_complejo(cliente, n_int)
                else:
                    n_int = random.randint(1, min(2, restante))
                    self._flujo_sencillo(cliente, n_int)
                realizado += n_int

            self._interacciones_cliente[cliente] = realizado

        # (Re)construye los DataFrames completos y valida la coherencia.
        self.obtener_dataframes()
        self._validar_coherencia()
        return self

    # ---- Flujo SENCILLO (lícito) -------------------------------------------
    def _flujo_sencillo(self, cliente, n_int, contacto_forzado=None):
        """
        Flujo lícito de 1-2 interacciones:
          - 1 int: cliente -> contacto (a su cuenta en una entidad) o cliente ->
                   su propia cuenta en una entidad.
          - 2 int: cliente -> contacto -> entidad (el contacto reenvía a su cuenta).
        Todo es_ilicito=False, sentido "enviada".
        """
        id_flujo = self._siguiente_id_flujo()
        info = self.info_cliente[cliente]
        dia = random.randint(0, self.ventana_dias - 3)
        ts = self._ts(dia)

        usar_contacto = contacto_forzado is not None or random.random() < 0.75
        if usar_contacto:
            contacto = contacto_forzado or random.choice(self.contactos_de[cliente])
            idc, nombre_c = contacto["id_contacto"], contacto["nombre"]
            self._asegurar_persona_nodo(idc)
            self._contactos_usados_cliente[cliente].add(idc)
            # Entidad (sesgo bajo riesgo: actividad normal) donde el contacto cobra.
            ent_id = self._elegir_entidad(sesgo="bajo")
            ent_nombre = self.entidades[ent_id]["nombre"]
            self._agregar_tx(cliente, idc, round(info["ingresos_declarados"] * random.uniform(0.05, 0.6), 2),
                             ts, "transferencia", info["nombre"], nombre_c, ent_nombre,
                             "enviada", id_flujo=id_flujo)
            if n_int >= 2:
                # El contacto reenvía a su cuenta en la entidad (persona -> entidad).
                ts2 = ts + timedelta(hours=random.randint(2, 30))
                top = self._tipo_op_entidad(ent_id)
                self._agregar_tx(idc, ent_id, round(info["ingresos_declarados"] * random.uniform(0.05, 0.5), 2),
                                 ts2, top, nombre_c, ent_nombre, ent_nombre,
                                 "enviada", id_flujo=id_flujo)
        else:
            # Cuenta propia del cliente en una entidad.
            ent_id = self._elegir_entidad(sesgo="bajo")
            ent_nombre = self.entidades[ent_id]["nombre"]
            top = self._tipo_op_entidad(ent_id)
            self._agregar_tx(cliente, ent_id, round(info["ingresos_declarados"] * random.uniform(0.05, 0.8), 2),
                             ts, top, info["nombre"], info["nombre"], ent_nombre,
                             "enviada", id_flujo=id_flujo)
            if n_int >= 2:
                ts2 = ts + timedelta(hours=random.randint(2, 30))
                self._agregar_tx(ent_id, cliente, round(info["ingresos_declarados"] * random.uniform(0.05, 0.4), 2),
                                 ts2, "transferencia", info["nombre"], info["nombre"], ent_nombre,
                                 "recibida", id_flujo=id_flujo)

    def _tipo_op_entidad(self, ent_id):
        """Tipo de operación coherente con el tipo de entidad de destino."""
        tipo = self.entidades[ent_id]["tipo_entidad"]
        return {"exchange_cripto": "compra_cripto", "wallet": "compra_cripto",
                "app_inversion": "inversion", "banco": "transferencia"}.get(tipo, "transferencia")

    # ---- Flujo COMPLEJO (ilícito = una instancia de tipología) -------------
    def _flujo_complejo(self, cliente, n_int):
        """Genera un flujo complejo/ilícito eligiendo una de las 5 tipologías y
        delegando en su método. Todas las operaciones quedan etiquetadas."""
        tipologia = random.choice(["pitufeo", "flujo_circular", "abanico_dispersion",
                                   "concentracion", "capas_intermediacion"])
        metodo = {
            "pitufeo": self.inyectar_pitufeo,
            "flujo_circular": self.inyectar_flujo_circular,
            "abanico_dispersion": self.inyectar_abanico_dispersion,
            "concentracion": self.inyectar_concentracion,
            "capas_intermediacion": self.inyectar_capas_intermediacion,
        }[tipologia]
        metodo(cliente, n_int)

    def _contactos_para(self, cliente, n, max_apariciones=None):
        """Devuelve n contactos del cliente (con repetición controlada: una misma
        persona no más de `max_apariciones` veces dentro del flujo)."""
        if max_apariciones is None:
            max_apariciones = self.config["MAX_APARICIONES_PERSONA_FLUJO"]
        disponibles = list(self.contactos_de[cliente])
        random.shuffle(disponibles)
        seleccion, conteo = [], {}
        i = 0
        while len(seleccion) < n:
            c = disponibles[i % len(disponibles)]
            idc = c["id_contacto"]
            if conteo.get(idc, 0) < max_apariciones:
                seleccion.append(c)
                conteo[idc] = conteo.get(idc, 0) + 1
            i += 1
            if i > n * len(disponibles) + 10:  # salvaguarda
                break
        for c in seleccion:
            self._asegurar_persona_nodo(c["id_contacto"])
            self._contactos_usados_cliente[cliente].add(c["id_contacto"])
        return seleccion

    def _registrar_esquema(self, id_esquema, tipologia, profundidad, n_ops):
        self.metadatos_esquemas[id_esquema] = {
            "tipologia": tipologia, "profundidad": int(profundidad),
            "n_operaciones": int(n_ops)}

    # =========================================================================
    # 6.6) LAS 5 TIPOLOGÍAS (flujos complejos, multi-hop, ilícitos)
    # =========================================================================
    # Cada una construye un flujo de `n_int` interacciones dentro de la estructura
    # cliente <-> personas asociadas <-> entidades, ancla en NextGen Bank, marca el
    # ground truth (operaciones y cuentas) y respeta el orden temporal.

    def inyectar_pitufeo(self, cliente, n_int):
        """PITUFEO: el cliente fracciona una cantidad grande en n_int transferencias
        pequeñas (por debajo del umbral) hacia varios contactos."""
        cfg = self.config
        id_flujo = self._siguiente_id_flujo()
        id_esquema = self._nuevo_id_esquema("pitufeo")
        info = self.info_cliente[cliente]
        umbral = cfg["PITUFEO_UMBRAL"]
        dia = random.randint(0, self.ventana_dias - 8)
        # Ingreso ilícito que entra por el banco (ancla).
        self._backbone_ingreso(cliente, dia, round(umbral * random.uniform(1.5, 3.0), 2))

        self._marcar_cliente(cliente, "origen")
        contactos = self._contactos_para(cliente, n_int)
        for j, c in enumerate(contactos):
            importe = round(umbral * random.uniform(0.3, 0.95), 2)  # por debajo del umbral
            ts = self._ts(dia + j * (6.0 / max(1, n_int)))
            ent_nombre = self.entidades[self._elegir_entidad(sesgo="alto")]["nombre"]
            self._agregar_tx(cliente, c["id_contacto"], importe, ts, "transferencia",
                             info["nombre"], c["nombre"], ent_nombre, "enviada",
                             id_flujo=id_flujo, es_ilicito=True, tipologia="pitufeo",
                             id_esquema=id_esquema)
        self._registrar_esquema(id_esquema, "pitufeo", profundidad=1, n_ops=n_int)

    def inyectar_flujo_circular(self, cliente, n_int):
        """FLUJO CIRCULAR: el dinero recorre cliente -> contacto -> ... -> cliente y
        vuelve al banco. El último salto regresa al cliente ('recibida')."""
        id_flujo = self._siguiente_id_flujo()
        id_esquema = self._nuevo_id_esquema("flujo_circular")
        info = self.info_cliente[cliente]
        dia = random.randint(0, self.ventana_dias - 8)
        importe = round(random.uniform(8000, 25000), 2)
        self._backbone_ingreso(cliente, dia, importe)

        self._marcar_cliente(cliente, "origen")
        # n_int saltos: cliente -> c1 -> c2 -> ... -> cliente (cierre).
        contactos = self._contactos_para(cliente, max(1, n_int - 1))
        cadena = [cliente] + [c["id_contacto"] for c in contactos] + [cliente]
        ts = self._ts(dia)
        importe_actual = importe
        for i in range(n_int):
            o, d = cadena[i], cadena[i + 1]
            rem = self._nombre_titular(o)
            dest = self._nombre_titular(d)
            ent_nombre = self.entidades[self._elegir_entidad(sesgo="alto")]["nombre"]
            sentido = "recibida" if d == cliente else "enviada"
            if self._clase_nodo(d) == "persona":
                self._marcar_cliente(o, "intermediario")
            self._agregar_tx(o, d, round(importe_actual, 2), ts, "transferencia",
                             rem, dest, ent_nombre, sentido, id_flujo=id_flujo,
                             es_ilicito=True, tipologia="flujo_circular", id_esquema=id_esquema)
            for idc in (o, d):
                self._marcar_cliente(idc, "intermediario")
            ts = ts + timedelta(hours=random.randint(8, 30))
            importe_actual *= random.uniform(0.95, 0.99)
        self._marcar_cliente(cliente, "origen")
        # Cierre: el dinero vuelve al banco.
        self._backbone_retorno(cliente, dia + 6, round(importe_actual, 2))
        self._registrar_esquema(id_esquema, "flujo_circular", profundidad=n_int, n_ops=n_int)

    def inyectar_abanico_dispersion(self, cliente, n_int):
        """ABANICO (fan-out): el cliente reparte fondos entre varios contactos/
        entidades, con posible segundo nivel (un contacto reenvía a una entidad)."""
        id_flujo = self._siguiente_id_flujo()
        id_esquema = self._nuevo_id_esquema("abanico_dispersion")
        info = self.info_cliente[cliente]
        dia = random.randint(0, self.ventana_dias - 8)
        importe_total = round(random.uniform(15000, 45000), 2)
        self._backbone_ingreso(cliente, dia, importe_total)
        self._marcar_cliente(cliente, "origen")

        # Primer nivel: el cliente reparte a varios contactos.
        n_nivel1 = max(2, n_int - 1)
        contactos = self._contactos_para(cliente, n_nivel1)
        monto = importe_total / max(1, n_nivel1)
        ops = 0
        ultimos = []
        ts = self._ts(dia)  # timestamp running (monótono dentro del flujo)
        for c in contactos:
            ent_nombre = self.entidades[self._elegir_entidad(sesgo="alto")]["nombre"]
            self._agregar_tx(cliente, c["id_contacto"], round(monto, 2), ts, "transferencia",
                             info["nombre"], c["nombre"], ent_nombre, "enviada",
                             id_flujo=id_flujo, es_ilicito=True, tipologia="abanico_dispersion",
                             id_esquema=id_esquema)
            ops += 1
            ultimos.append(c)
            ts = ts + timedelta(hours=random.randint(4, 20))
        # Segundo nivel (si quedan interacciones): algún contacto reenvía a una entidad.
        while ops < n_int and ultimos:
            c = ultimos.pop(0)
            ent_id = self._elegir_entidad(tipos=["exchange_cripto", "wallet"], sesgo="alto")
            ent_nombre = self.entidades[ent_id]["nombre"]
            self._agregar_tx(c["id_contacto"], ent_id, round(monto * random.uniform(0.8, 1.0), 2),
                             ts, self._tipo_op_entidad(ent_id), c["nombre"], ent_nombre, ent_nombre,
                             "enviada", id_flujo=id_flujo, es_ilicito=True,
                             tipologia="abanico_dispersion", id_esquema=id_esquema)
            ops += 1
            ts = ts + timedelta(hours=random.randint(4, 20))
        self._registrar_esquema(id_esquema, "abanico_dispersion", profundidad=2, n_ops=ops)

    def inyectar_concentracion(self, cliente, n_int):
        """CONCENTRACIÓN (fan-in): el cliente alimenta a varios contactos que
        convergen enviando a una misma entidad (p. ej. un exchange)."""
        id_flujo = self._siguiente_id_flujo()
        id_esquema = self._nuevo_id_esquema("concentracion")
        info = self.info_cliente[cliente]
        dia = random.randint(0, self.ventana_dias - 8)
        importe_total = round(random.uniform(12000, 40000), 2)
        self._backbone_ingreso(cliente, dia, importe_total)
        self._marcar_cliente(cliente, "origen")

        # Beneficiario final común (entidad de alto riesgo).
        ent_id = self._elegir_entidad(tipos=["exchange_cripto", "wallet"], sesgo="alto")
        ent_nombre = self.entidades[ent_id]["nombre"]
        # n_int interacciones repartidas: alimentar a k contactos (cliente->contacto)
        # y que converjan (contacto->entidad), garantizando exactamente n_int aristas.
        k = max(1, n_int // 2)
        n_converg = n_int - k
        contactos = self._contactos_para(cliente, k)
        monto = importe_total / max(1, k)
        ops = 0
        ts = self._ts(dia)
        # Cliente -> contactos (reparto inicial).
        for c in contactos:
            self._agregar_tx(cliente, c["id_contacto"], round(monto, 2), ts, "transferencia",
                             info["nombre"], c["nombre"], ent_nombre, "enviada",
                             id_flujo=id_flujo, es_ilicito=True, tipologia="concentracion",
                             id_esquema=id_esquema)
            ops += 1
            ts = ts + timedelta(hours=random.randint(2, 12))
        # Contactos -> entidad final (convergencia); se reciclan contactos si hace falta.
        for j in range(n_converg):
            c = contactos[j % len(contactos)]
            self._agregar_tx(c["id_contacto"], ent_id, round(monto * random.uniform(0.85, 1.0), 2),
                             ts, self._tipo_op_entidad(ent_id), c["nombre"], ent_nombre, ent_nombre,
                             "enviada", id_flujo=id_flujo, es_ilicito=True,
                             tipologia="concentracion", id_esquema=id_esquema)
            ops += 1
            ts = ts + timedelta(hours=random.randint(2, 12))
        self._registrar_esquema(id_esquema, "concentracion", profundidad=2, n_ops=ops)

    def inyectar_capas_intermediacion(self, cliente, n_int):
        """CAPAS DE INTERMEDIACIÓN (multi-hop): cliente -> contacto -> entidad ->
        contacto -> ... encadenando saltos, con regreso final al cliente/banco."""
        id_flujo = self._siguiente_id_flujo()
        id_esquema = self._nuevo_id_esquema("capas_intermediacion")
        info = self.info_cliente[cliente]
        dia = random.randint(0, self.ventana_dias - 10)
        importe = round(random.uniform(10000, 40000), 2)
        self._backbone_ingreso(cliente, dia, importe)
        self._marcar_cliente(cliente, "origen")

        # Construye una cadena alterna persona/entidad de n_int saltos.
        contactos = self._contactos_para(cliente, n_int)
        nodos = [cliente]
        for i in range(n_int - 1):
            if i % 2 == 0:
                nodos.append(contactos[i % len(contactos)]["id_contacto"])
            else:
                nodos.append(self._elegir_entidad(sesgo="alto"))
        nodos.append(cliente)  # regreso final

        ts = self._ts(dia)
        importe_actual = importe
        for i in range(n_int):
            o, d = nodos[i], nodos[i + 1]
            ent_nombre = None
            if self._clase_nodo(o) == "entidad":
                ent_nombre = self.entidades[o]["nombre"]
            elif self._clase_nodo(d) == "entidad":
                ent_nombre = self.entidades[d]["nombre"]
            else:
                ent_nombre = self.entidades[self._elegir_entidad(sesgo="alto")]["nombre"]
            sentido = "recibida" if d == cliente else "enviada"
            top = self._tipo_op_entidad(d) if self._clase_nodo(d) == "entidad" else "transferencia"
            self._agregar_tx(o, d, round(importe_actual, 2), ts, top,
                             self._nombre_titular(o, ent_nombre), self._nombre_titular(d, ent_nombre),
                             ent_nombre, sentido, id_flujo=id_flujo, es_ilicito=True,
                             tipologia="capas_intermediacion", id_esquema=id_esquema)
            for nid in (o, d):
                if self._clase_nodo(nid) == "cliente" and nid != cliente:
                    self._marcar_cliente(nid, "intermediario")
            ts = ts + timedelta(hours=random.randint(6, 28))
            importe_actual *= random.uniform(0.9, 0.98)
        self._backbone_retorno(cliente, dia + 8, round(importe_actual, 2))
        self._registrar_esquema(id_esquema, "capas_intermediacion", profundidad=n_int, n_ops=n_int)

    # =========================================================================
    # 6.7) ORQUESTACIÓN Y DATAFRAMES
    # =========================================================================
    def construir_escenario(self):
        """
        PASO 1 — Construye SOLO el TABLERO BASE (escenario estático), SIN ninguna
        transacción.

        Carga los Excel y genera los NODOS: NextGen Bank (1) + 150 clientes + 64
        entidades. Las personas asociadas NO se añaden como nodos todavía (en el
        diseño una persona solo es nodo cuando participa en una transacción), pero
        sí quedan en df_personas (las 1500, con activa=False).

        Al terminar, el grafo tiene solo nodos y CERO aristas; df_transacciones
        queda VACÍO pero con todas sus columnas. Es el punto de partida que el
        Script 2 (atacante) recibirá para generar la actividad.
        """
        self.cargar_datos()
        self.generar_banco_central()
        self.generar_entidades()
        self.generar_clientes()
        self._asignar_entidades_personas()   # cada persona -> su entidad (cuenta)
        # DataFrames de la parte estática (df_transacciones vacío con columnas).
        self.obtener_dataframes()
        self._validar_escenario_base()
        return self

    def construir_sistema(self):
        """
        Orquestador de COMPATIBILIDAD: construye el escenario base y, a
        continuación, genera toda la actividad. Con una semilla ENTERA el sistema
        completo es reproducible (el orden de consumo de aleatoriedad es
        determinista); con SEMILLA=None cambia en cada ejecución.
        """
        self.construir_escenario()
        self.generar_actividad()
        return self

    def obtener_dataframes(self):
        """Construye los DataFrames de salida a partir del grafo y los índices."""
        # Clientes.
        cols_cli = ["node_id", "nombre", "tipo_nodo", "banco", "riesgo_kyc",
                    "nacionalidad", "nacionalidad_riesgo", "sector_actividad",
                    "ingresos_declarados", "gastos_declarados", "saldo",
                    "rol_red", "es_ilicito"]
        self.df_clientes = pd.DataFrame([self.grafo.nodes[c] for c in self.ids_clientes],
                                        columns=cols_cli)

        # Personas asociadas (las 1500 del Excel; marca si participan e incluye la
        # entidad donde cada una tiene su cuenta).
        filas_per = []
        for idp, lista in self.contactos_de.items():
            nombre_cli = self.info_cliente.get(idp, {}).get("nombre", idp)
            for c in lista:
                idc = c["id_contacto"]
                ent_id = self.entidad_persona.get(idc)
                ent = self.entidades.get(ent_id, {})
                filas_per.append({
                    "id_contacto": idc, "nombre": c["nombre"],
                    "id_cliente": idp, "nombre_cliente": nombre_cli,
                    "tipo_nodo": "persona",
                    "entidad": ent_id, "entidad_nombre": ent.get("nombre"),
                    "entidad_tipo": ent.get("tipo_entidad"),
                    "activa": idc in self._personas_activas})
        self.df_personas = pd.DataFrame(filas_per, columns=[
            "id_contacto", "nombre", "id_cliente", "nombre_cliente", "tipo_nodo",
            "entidad", "entidad_nombre", "entidad_tipo", "activa"])

        # Entidades.
        cols_ent = ["node_id", "nombre", "tipo_nodo", "tipo_entidad",
                    "jurisdiccion", "riesgo", "regulado"]
        filas_ent = []
        for nid, attrs in self.entidades.items():
            fila = dict(attrs)
            fila["activa"] = nid in self._entidades_usadas
            filas_ent.append(fila)
        self.df_entidades = pd.DataFrame(filas_ent, columns=cols_ent + ["activa"])

        # Transacciones.
        cols_tx = ["id_transaccion", "id_flujo", "origen", "destino", "importe",
                   "timestamp", "tipo_operacion", "canal", "titular_remitente",
                   "titular_destinatario", "entidad_implicada", "jurisdiccion_origen",
                   "jurisdiccion_destino", "sentido", "es_ilicito", "tipologia", "id_esquema"]
        filas_tx = [data for _, _, data in self.grafo.edges(data=True)]
        self.df_transacciones = pd.DataFrame(filas_tx, columns=cols_tx)
        if not self.df_transacciones.empty:
            self.df_transacciones = self.df_transacciones.sort_values("timestamp").reset_index(drop=True)
        return self.df_clientes, self.df_transacciones

    # =========================================================================
    # 6.8) VALIDACIONES Y RESUMEN
    # =========================================================================
    def _validar_escenario_base(self):
        """Validación LIGERA del escenario base (sin transacciones). No comprueba
        nada que dependa de la actividad y no lanza excepciones."""
        print("=" * 72)
        print("VALIDACIONES DEL ESCENARIO BASE (sin transacciones)")
        print("=" * 72)

        def chk(cond, desc):
            print(f"  [{'OK' if cond else 'AVISO'}] {desc}")

        n_cli = sum(1 for _, d in self.grafo.nodes(data=True) if d.get("tipo_nodo") == "cliente")
        n_ent = sum(1 for _, d in self.grafo.nodes(data=True) if d.get("tipo_nodo") == "entidad")
        n_banco = sum(1 for _, d in self.grafo.nodes(data=True) if d.get("tipo_nodo") == "banco_central")
        chk(n_banco == 1, f"NextGen Bank presente (1) ({n_banco}).")
        chk(n_cli == 150, f"150 clientes como nodos ({n_cli}).")
        chk(n_ent == 64, f"64 entidades externas como nodos ({n_ent}).")
        chk(len(self.df_personas) == 1500, f"1500 personas asociadas en df_personas ({len(self.df_personas)}).")
        chk(not self.df_personas["activa"].any(), "Ninguna persona activa todavía (activa=False).")
        chk(self.grafo.number_of_edges() == 0, f"CERO transacciones en el grafo ({self.grafo.number_of_edges()}).")
        cols_ok = list(self.df_transacciones.columns)
        chk(self.df_transacciones.empty and len(cols_ok) == 17,
            f"df_transacciones VACÍO pero con sus 17 columnas ({len(cols_ok)}).")
        print("  Escenario base listo para que el Script 2 (atacante) genere la actividad.\n")

    def _validar_coherencia(self):
        """Comprueba la coherencia del sistema (sin lanzar excepciones). Las
        comprobaciones que dependen de transacciones solo se ejecutan si las hay."""
        if self.df_transacciones is None or self.df_transacciones.empty:
            # Sin actividad generada: se delega en la validación del escenario base.
            self._validar_escenario_base()
            return
        print("=" * 72)
        print("VALIDACIONES DE COHERENCIA")
        print("=" * 72)

        def chk(cond, desc):
            print(f"  [{'OK' if cond else 'AVISO'}] {desc}")

        df = self.df_transacciones

        # Recuentos del Excel.
        chk(len(self.ids_clientes) == 150, f"150 clientes cargados ({len(self.ids_clientes)}).")
        chk(len(self.df_personas) == 1500, f"1500 contactos cargados ({len(self.df_personas)}).")
        chk(len(self.entidades) == 64, f"64 entidades externas (14 con nombre + 50 Excel) ({len(self.entidades)}).")

        # Ningún cliente interactúa con otro cliente.
        cli = set(self.ids_clientes)
        sin_cli_cli = not ((df["origen"].isin(cli)) & (df["destino"].isin(cli))).any()
        chk(sin_cli_cli, "Ningún cliente NextGen interactúa con otro cliente NextGen.")

        # Cada cliente con >= 3 contactos distintos.
        min_ok = all(len(s) >= self.config["MIN_CONTACTOS_DISTINTOS"]
                     for s in self._contactos_usados_cliente.values())
        chk(min_ok, "Cada cliente interactúa con ≥3 personas asociadas distintas.")

        # Una persona no aparece >3 veces en un mismo flujo.
        max_ap = self.config["MAX_APARICIONES_PERSONA_FLUJO"]
        ok_ap = True
        df_per = df[df["origen"].astype(str).str.startswith("C") | df["destino"].astype(str).str.startswith("C")]
        for idf, g in df.groupby("id_flujo"):
            cuenta = {}
            for _, r in g.iterrows():
                for nid in (r["origen"], r["destino"]):
                    if self._clase_nodo(nid) == "persona":
                        cuenta[nid] = cuenta.get(nid, 0) + 1
            if any(v > max_ap for v in cuenta.values()):
                ok_ap = False
                break
        chk(ok_ap, f"Ninguna persona aparece más de {max_ap} veces en un mismo flujo.")

        # Interacciones por cliente en [20,100].
        inter = list(self._interacciones_cliente.values())
        rango_ok = all(self.config["INTERACCIONES_CLIENTE_MIN"] <= v <= self.config["INTERACCIONES_CLIENTE_MAX"]
                       for v in inter)
        chk(rango_ok, f"Interacciones por cliente dentro de [20,100] "
                      f"(mín {min(inter)}, máx {max(inter)}).")

        # Flujos con 1-5 interacciones (excluyendo backbone).
        flujos_no_bb = df[~df["id_flujo"].astype(str).str.startswith("BACKBONE")]
        tam_flujo = flujos_no_bb.groupby("id_flujo").size()
        flujos_ok = bool(((tam_flujo >= 1) & (tam_flujo <= 5)).all()) if len(tam_flujo) else True
        chk(flujos_ok, "Todos los flujos tienen entre 1 y 5 interacciones.")

        # Timestamps en ventana.
        ini = self.fecha_inicio
        fin = self.fecha_inicio + timedelta(days=self.ventana_dias + 1)
        ts_ok = bool(((df["timestamp"] >= ini) & (df["timestamp"] <= fin)).all())
        chk(ts_ok, f"Todos los timestamps dentro de la ventana [{ini.date()} .. {fin.date()}].")

        # Orden temporal dentro de cada flujo.
        orden_ok = True
        for idf, g in flujos_no_bb.groupby("id_flujo"):
            ts = list(g.sort_values("id_transaccion")["timestamp"])
            if any(ts[i] > ts[i + 1] for i in range(len(ts) - 1)):
                orden_ok = False
                break
        chk(orden_ok, "En las cadenas, cada salto tiene timestamp posterior al anterior.")

        # Ground truth ilícito.
        ilic = df[df["es_ilicito"]]
        gt_ok = ilic["tipologia"].notna().all() and ilic["id_esquema"].notna().all()
        chk(gt_ok, "Toda operación ilícita tiene 'tipologia' e 'id_esquema'.")

        # Proporción de ilícito.
        prop = df["es_ilicito"].mean() if len(df) else 0.0
        chk(0.03 <= prop <= 0.15, f"Proporción de operaciones ilícitas = {prop:.1%} (minoría realista).")

        # Coberturas aproximadas.
        cobs = self._coberturas()
        chk(cobs["banco"] >= 0.55, f"Cobertura de bancos ≈ {cobs['banco']:.0%} (objetivo ~70 %).")
        chk(cobs["exchange_cripto"] >= 0.5, f"Cobertura de exchanges ≈ {cobs['exchange_cripto']:.0%} (objetivo ~50 %).")
        print()

    def _coberturas(self):
        """Devuelve la fracción de entidades de cada tipo que han aparecido."""
        res = {}
        for tipo, lista in self.entidades_por_tipo.items():
            usados = sum(1 for nid in lista if nid in self._entidades_usadas)
            res[tipo] = usados / len(lista) if lista else 0.0
        return res

    def resumen_escenario(self):
        """Resumen BREVE del escenario base (Paso 1): nodos por clase y
        confirmación de 0 transacciones. Apto cuando aún no hay actividad."""
        n_tx = 0 if self.df_transacciones is None else len(self.df_transacciones)
        modo = "ALEATORIA" if self.config.get("SEMILLA") is None else "FIJA (reproducible)"
        n_ent = len(self.entidades)
        print("=" * 72)
        print("RESUMEN DEL ESCENARIO BASE · NextGen Bank (Paso 1: tablero sin transacciones)")
        print("=" * 72)
        print(f"Semilla utilizada en esta ejecución: {self.semilla}  [{modo}]")
        print(f"  -> Fija CONFIG['SEMILLA'] = {self.semilla} para reproducir este escenario.")
        print("-" * 72)
        print("NODOS POR CLASE")
        print(f"  Banco central            : 1 (NextGen Bank)")
        print(f"  Clientes                 : {len(self.ids_clientes)}")
        print(f"  Entidades externas       : {n_ent}")
        print(f"  Personas asociadas (nodos activos): {len(self._personas_activas)} "
              f"(en df_personas: {len(self.df_personas)} relaciones cliente-contacto)")
        print(f"  Total nodos en el grafo  : {self.grafo.number_of_nodes()}")
        print("-" * 72)
        print(f"TRANSACCIONES              : {n_tx}  (escenario base = SIN actividad)")
        print("El Script 2 (atacante) generará la actividad con generar_actividad() / inyectar_*().")
        print("=" * 72)
        print()

    def resumen(self):
        """Imprime un resumen claro con las estadísticas clave del escenario.
        Si todavía no hay transacciones, delega en resumen_escenario()."""
        if self.df_transacciones is None or self.df_transacciones.empty:
            self.resumen_escenario()
            return
        df = self.df_transacciones
        n_tx = len(df)
        n_ilic = int(df["es_ilicito"].sum()) if n_tx else 0
        pct = (n_ilic / n_tx * 100) if n_tx else 0.0
        modo = "ALEATORIA" if self.config.get("SEMILLA") is None else "FIJA (reproducible)"

        print("=" * 72)
        print("RESUMEN DEL FINANCIAL SANDBOX · NextGen Bank")
        print("=" * 72)
        print(f"Semilla utilizada en esta ejecución: {self.semilla}  [{modo}]")
        print(f"  -> Fija CONFIG['SEMILLA'] = {self.semilla} para reproducir este escenario.")
        print(f"Ventana temporal           : {self.fecha_inicio.date()} -> "
              f"{(self.fecha_inicio + timedelta(days=self.ventana_dias)).date()} ({self.ventana_dias} días)")
        print("-" * 72)
        print("NODOS POR CLASE")
        print(f"  Banco central            : 1 (NextGen Bank)")
        print(f"  Clientes                 : {len(self.ids_clientes)}")
        print(f"  Personas asociadas (activas/total): {len(self._personas_activas)} / {len(self.df_personas)}")
        print(f"  Entidades externas       : {len(self.entidades)} (de ellas activas: {sum(self.df_entidades['activa'])})")
        print(f"  Total nodos en el grafo  : {self.grafo.number_of_nodes()}")
        print("-" * 72)
        print("TRANSACCIONES")
        print(f"  Total                    : {n_tx}")
        print(f"  Lícitas                  : {n_tx - n_ilic} ({100 - pct:.1f} %)")
        print(f"  Ilícitas                 : {n_ilic} ({pct:.1f} %)")
        sentidos = df["sentido"].value_counts().to_dict() if n_tx else {}
        print(f"  Reparto por sentido      : {sentidos}")
        print("-" * 72)
        print("GROUND TRUTH")
        n_mulas = int(self.df_clientes["es_ilicito"].sum())
        print(f"  Clientes implicados (mula): {n_mulas} / {len(self.ids_clientes)}")
        print(f"  Reparto de rol_red        : {self.df_clientes['rol_red'].value_counts().to_dict()}")
        if n_ilic:
            por_tip = (df[df["es_ilicito"]].groupby("tipologia")
                       .agg(instancias=("id_esquema", "nunique"),
                            operaciones=("id_transaccion", "count")))
            print("  Tipologías inyectadas (instancias / operaciones):")
            for tip, fila in por_tip.iterrows():
                print(f"    {tip:<24}: {int(fila['instancias'])} / {int(fila['operaciones'])}")
        profs = [m["profundidad"] for m in self.metadatos_esquemas.values()]
        if profs:
            print(f"  Profundidad cadenas ilícitas (media/máx): {np.mean(profs):.2f} / {int(np.max(profs))}")
        print("-" * 72)
        print("COBERTURAS DE ENTIDADES (fracción que aparece)")
        for tipo, frac in self._coberturas().items():
            print(f"  {tipo:<18}: {frac:.0%}")
        print("-" * 72)
        inter = list(self._interacciones_cliente.values())
        print("INTERACCIONES POR CLIENTE")
        print(f"  mín / media / máx        : {min(inter)} / {np.mean(inter):.1f} / {max(inter)}")
        if n_tx:
            print(f"RANGO TEMPORAL             : {df['timestamp'].min()} -> {df['timestamp'].max()}")
        print("=" * 72)
        print()

    # =========================================================================
    # 6.9) LAYOUT POR CAPAS (reproducible) PARA 2D Y 3D
    # =========================================================================
    def _layout_por_capas(self, dim=3):
        """
        Calcula posiciones reproducibles por clase de nodo en capas concéntricas:
        NextGen Bank en el centro, clientes (r=1), personas (r=2, cerca de su
        cliente) y entidades (r=3). Devuelve {node_id: (x,y[,z])}.
        """
        rng = np.random.RandomState(self.semilla)
        pos = {}
        # Banco central en el origen.
        pos["NEXTGEN_BANK"] = (0.0, 0.0, 0.0)[:dim] if dim == 3 else (0.0, 0.0)

        # Clientes en un anillo/esfera de radio 1.
        n_cli = len(self.ids_clientes)
        ang_cli = {}
        for i, c in enumerate(self.ids_clientes):
            theta = 2 * math.pi * i / max(1, n_cli)
            ang_cli[c] = theta
            if dim == 3:
                phi = math.acos(1 - 2 * (i + 0.5) / max(1, n_cli))  # distribución esférica
                r = 1.0
                pos[c] = (r * math.sin(phi) * math.cos(theta),
                          r * math.sin(phi) * math.sin(theta),
                          r * math.cos(phi))
            else:
                pos[c] = (math.cos(theta), math.sin(theta))

        # Personas activas cerca de su cliente (radio 2).
        personas_por_cli = {}
        for idc in self._personas_activas:
            idp = self.cliente_de_persona.get(idc)
            personas_por_cli.setdefault(idp, []).append(idc)
        for idp, lista in personas_por_cli.items():
            base = pos.get(idp, (0, 0, 0)[:dim])
            for k, idc in enumerate(lista):
                jitter = (rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25),
                          rng.uniform(-0.25, 0.25))
                escala = 1.9
                if dim == 3:
                    pos[idc] = (base[0] * escala + jitter[0],
                                base[1] * escala + jitter[1],
                                base[2] * escala + jitter[2])
                else:
                    pos[idc] = (base[0] * escala + jitter[0], base[1] * escala + jitter[1])

        # Entidades en la capa exterior (radio 3).
        ents = list(self.entidades.keys())
        for i, nid in enumerate(ents):
            theta = 2 * math.pi * i / max(1, len(ents))
            if dim == 3:
                phi = math.acos(1 - 2 * (i + 0.5) / max(1, len(ents)))
                r = 3.0
                pos[nid] = (r * math.sin(phi) * math.cos(theta),
                            r * math.sin(phi) * math.sin(theta),
                            r * math.cos(phi))
            else:
                pos[nid] = (3.0 * math.cos(theta), 3.0 * math.sin(theta))
        return pos

    # =========================================================================
    # 6.10) VISUALIZACIÓN 2D (MATPLOTLIB)
    # =========================================================================
    def visualizar(self):
        """
        Vista general 2D reproducible: NextGen Bank (centro), clientes, entidades
        y personas activas (tenues), con aristas coloreadas por lícito/ilícito y
        leyenda. Para legibilidad, dibuja un subconjunto de aristas.
        """
        pos = self._layout_por_capas(dim=2)
        df = self.df_transacciones

        # Subconjunto de aristas para legibilidad (todas las ilícitas + muestra lícitas).
        idx_ilic = df.index[df["es_ilicito"]].tolist()
        idx_lic = df.index[~df["es_ilicito"]].tolist()
        max2d = self.config["MAX_ARISTAS_2D"]
        random.shuffle(idx_lic)
        idx_lic = idx_lic[:max(0, max2d - len(idx_ilic))]
        sel = set(idx_ilic + idx_lic)

        plt.figure(figsize=self.config["FIGSIZE"])

        # Aristas.
        for i, row in df.iterrows():
            if i not in sel:
                continue
            o, d = row["origen"], row["destino"]
            if o not in pos or d not in pos:
                continue
            x0, y0 = pos[o]; x1, y1 = pos[d]
            if row["es_ilicito"]:
                plt.plot([x0, x1], [y0, y1], color="crimson", alpha=0.55, lw=1.1, zorder=1)
            else:
                plt.plot([x0, x1], [y0, y1], color="#9bb3d4", alpha=0.12, lw=0.5, zorder=0)

        # Nodos por clase.
        def _scatter(nodos, color, size, marker, label, z):
            xs = [pos[n][0] for n in nodos if n in pos]
            ys = [pos[n][1] for n in nodos if n in pos]
            plt.scatter(xs, ys, c=color, s=size, marker=marker, edgecolors="black",
                        linewidths=0.4, label=label, zorder=z)

        personas = list(self._personas_activas)
        clientes_lic = [c for c in self.ids_clientes if not self.grafo.nodes[c]["es_ilicito"]]
        clientes_ilic = [c for c in self.ids_clientes if self.grafo.nodes[c]["es_ilicito"]]
        ent_por_tipo = {t: [n for n in lst] for t, lst in self.entidades_por_tipo.items()}

        _scatter(personas, "#5fd0c0", 8, "o", "Persona asociada (activa)", 2)
        _scatter(clientes_lic, "#3b82f6", 40, "o", "Cliente legítimo", 3)
        _scatter(clientes_ilic, "#ff2b4e", 70, "o", "Cliente implicado (mula)", 4)
        _scatter(ent_por_tipo.get("banco", []), "#ffd24c", 90, "s", "Entidad: banco", 5)
        _scatter(ent_por_tipo.get("exchange_cripto", []), "#ff8c1a", 130, "D", "Entidad: exchange", 5)
        _scatter(ent_por_tipo.get("app_inversion", []), "#7CFC58", 110, "^", "Entidad: app inversión", 5)
        _scatter(ent_por_tipo.get("wallet", []), "#b15cff", 110, "P", "Entidad: wallet", 5)
        plt.scatter([0], [0], c="#fff2b0", s=420, marker="*", edgecolors="black",
                    linewidths=1.2, label="NextGen Bank", zorder=6)

        plt.title("NextGen AML — NextGen Bank · Red de transacciones (2D)\n"
                  "lícito (gris) vs. ilícito (rojo); subconjunto de aristas para legibilidad",
                  fontsize=12, fontweight="bold")
        plt.legend(loc="upper left", fontsize=8, framealpha=0.9, ncol=2)
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    # =========================================================================
    # 6.11) VISUALIZACIÓN 3D INTERACTIVA (PLOTLY)
    # =========================================================================
    def visualizar_3d(self, exportar_html=True,
                      ruta_html="/content/grafo_3d_nextgen.html",
                      max_aristas_3d=None):
        """
        Grafo 3D interactivo (Plotly) con estética futurista:
          - NextGen Bank central; capas clientes -> personas -> entidades.
          - Aristas CURVAS (arcos Bézier); color por sentido (enviada/recibida).
          - Lícitas = línea continua; ilícitas = mismos arcos con puntos blancos.
          - Hover por arista (importe, titulares, fecha, etc.) y por nodo.
          - Fondo oscuro, neón, halos glow, ejes ocultos; rotación/zoom.
        max_aristas_3d acota el nº de aristas dibujadas (None = config; los datos
        completos permanecen siempre en df_transacciones).
        """
        cfg = self.config
        if max_aristas_3d is None:
            max_aristas_3d = cfg.get("MAX_ARISTAS_3D")
        pos = self._layout_por_capas(dim=3)
        df = self.df_transacciones

        # --- Submuestreo SOLO para la visualización (prioriza ilícitas) ------
        idx_ilic = df.index[df["es_ilicito"]].tolist()
        idx_lic = df.index[~df["es_ilicito"]].tolist()
        if max_aristas_3d is not None and len(df) > max_aristas_3d:
            random.shuffle(idx_lic)
            idx_lic = idx_lic[:max(0, max_aristas_3d - len(idx_ilic))]
            print(f"[INFO] Visualización 3D: se dibujan {len(idx_ilic)} ilícitas + "
                  f"{len(idx_lic)} lícitas (de {len(df)} totales). "
                  f"Los DataFrames conservan el 100 % de los datos.")
        idx_dibujar = set(idx_ilic + idx_lic)

        # --- Construcción de arcos (curvas Bézier cuadráticas) ---------------
        res = cfg["ARCO_RESOLUCION"]
        coords = {"enviada": [[], [], []], "recibida": [[], [], []]}   # líneas por sentido
        puntos_blancos = [[], [], []]                                  # marcadores ilícitos
        hover_x, hover_y, hover_z, hover_txt = [], [], [], []

        for i, row in df.iterrows():
            if i not in idx_dibujar:
                continue
            o, d = row["origen"], row["destino"]
            if o not in pos or d not in pos:
                continue
            p0, p1 = np.array(pos[o], float), np.array(pos[d], float)
            arco = self._arco_bezier(p0, p1, res, semilla_local=hash(row["id_transaccion"]))
            xs, ys, zs = arco[:, 0], arco[:, 1], arco[:, 2]
            sent = row["sentido"] if row["sentido"] in coords else "enviada"
            coords[sent][0].extend(list(xs) + [None])
            coords[sent][1].extend(list(ys) + [None])
            coords[sent][2].extend(list(zs) + [None])
            if row["es_ilicito"]:
                # Puntos blancos consecutivos sobre el arco (líneas "punteadas").
                for k in range(0, len(xs), 2):
                    puntos_blancos[0].append(xs[k]); puntos_blancos[1].append(ys[k]); puntos_blancos[2].append(zs[k])
            # Marcador de hover en el punto medio del arco.
            mid = arco[len(arco) // 2]
            hover_x.append(mid[0]); hover_y.append(mid[1]); hover_z.append(mid[2])
            hover_txt.append(self._hover_arista(row))

        fig = go.Figure()

        # Aristas por sentido (líneas curvas).
        fig.add_trace(go.Scatter3d(
            x=coords["enviada"][0], y=coords["enviada"][1], z=coords["enviada"][2],
            mode="lines", line=dict(color=cfg["COLOR_ENVIADA"], width=2),
            opacity=0.45, hoverinfo="none", name="Operación enviada", showlegend=True))
        fig.add_trace(go.Scatter3d(
            x=coords["recibida"][0], y=coords["recibida"][1], z=coords["recibida"][2],
            mode="lines", line=dict(color=cfg["COLOR_RECIBIDA"], width=2),
            opacity=0.45, hoverinfo="none", name="Operación recibida", showlegend=True))
        # Puntos blancos = marca de ilicitud.
        fig.add_trace(go.Scatter3d(
            x=puntos_blancos[0], y=puntos_blancos[1], z=puntos_blancos[2],
            mode="markers", marker=dict(size=1.6, color=cfg["COLOR_PUNTOS_ILICITO"]),
            opacity=0.9, hoverinfo="none", name="Operación ilícita (puntos blancos)", showlegend=True))
        # Marcadores transparentes de hover por arista.
        fig.add_trace(go.Scatter3d(
            x=hover_x, y=hover_y, z=hover_z, mode="markers",
            marker=dict(size=4, color="rgba(255,255,255,0.01)"),
            hovertext=hover_txt, hoverinfo="text", showlegend=False, name="(info arista)"))

        # --- Enlaces "cuenta": persona -> su entidad (dónde tiene la cuenta) --
        lx, ly, lz = self._lineas_persona_entidad(pos)
        if lx:
            fig.add_trace(go.Scatter3d(
                x=lx, y=ly, z=lz, mode="lines",
                line=dict(color="rgba(95,208,192,0.16)", width=1),
                hoverinfo="none", name="Cuenta de persona (→ entidad)", showlegend=True))

        # --- Nodos: glow + nítidos, por clase --------------------------------
        self._añadir_nodos_3d(fig, pos)

        # --- Estética futurista (fondo oscuro, ejes ocultos) -----------------
        eje = dict(visible=False, showgrid=False, showbackground=False,
                   zeroline=False, showticklabels=False, title="")
        fig.update_layout(
            title=dict(text="NextGen AML — NextGen Bank · Red 3D de transacciones",
                       font=dict(color="#e6e6ff", size=19), x=0.5, xanchor="center"),
            paper_bgcolor="#05010f",
            scene=dict(bgcolor="#05010f", xaxis=eje, yaxis=eje, zaxis=eje, aspectmode="data"),
            legend=dict(font=dict(color="#e6e6ff", size=11),
                        bgcolor="rgba(10,10,22,0.65)", bordercolor="rgba(120,150,220,0.4)",
                        borderwidth=1, x=0.01, y=0.99),
            margin=dict(l=0, r=0, t=52, b=0), showlegend=True)

        # --- Mostrar en línea + exportar HTML autónomo -----------------------
        try:
            fig.show()
        except Exception as e:
            print(f"[AVISO] No se pudo mostrar la figura 3D en línea: {e}")
        if exportar_html:
            try:
                fig.write_html(ruta_html, include_plotlyjs=True, full_html=True)
                print(f"[OK] Grafo 3D exportado a HTML autónomo: {ruta_html}")
                print("     (NOTA: en Colab '/content/' es efímero; se borra al cerrar la sesión.)")
            except Exception as e:
                print(f"[AVISO] No se pudo exportar el HTML 3D: {e}")
            try:
                from google.colab import files  # type: ignore
                files.download(ruta_html)
            except Exception:
                pass
        return fig

    def _lineas_persona_entidad(self, pos, personas=None):
        """Devuelve (xs, ys, zs) con None como separador para dibujar, como líneas,
        el enlace de cada persona ACTIVA con la ENTIDAD donde tiene su cuenta. Es la
        forma de VER en el grafo 3D 'dónde acaba' el dinero de cada persona. Lo
        reutilizan los Scripts 2 y 3 para la misma capa visual."""
        if personas is None:
            personas = list(self._personas_activas)
        xs, ys, zs = [], [], []
        for p in personas:
            ent = self.grafo.nodes[p].get("entidad") if p in self.grafo else None
            if p in pos and ent in pos:
                x0, y0, z0 = pos[p]; x1, y1, z1 = pos[ent]
                xs += [x0, x1, None]; ys += [y0, y1, None]; zs += [z0, z1, None]
        return xs, ys, zs

    def _arco_bezier(self, p0, p1, res, semilla_local=0):
        """Devuelve un array (res,3) con los puntos de un arco Bézier cuadrático
        entre p0 y p1, con un punto de control desplazado perpendicularmente para
        que las aristas no se solapen."""
        medio = (p0 + p1) / 2.0
        direccion = p1 - p0
        norma = np.linalg.norm(direccion) + 1e-9
        # Vector perpendicular (variando con la semilla local del arco).
        rng = np.random.RandomState(abs(semilla_local) % (2 ** 32))
        aux = rng.normal(size=3)
        perp = np.cross(direccion, aux)
        perp_norm = np.linalg.norm(perp) + 1e-9
        perp = perp / perp_norm
        control = medio + perp * norma * 0.22
        ts = np.linspace(0, 1, res).reshape(-1, 1)
        arco = (1 - ts) ** 2 * p0 + 2 * (1 - ts) * ts * control + ts ** 2 * p1
        return arco

    def _hover_arista(self, row):
        """Texto de hover de una transacción (arista)."""
        ts = row["timestamp"]
        ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
        licit = "ILÍCITA" if row["es_ilicito"] else "lícita"
        ent = row["entidad_implicada"] if row["entidad_implicada"] else "—"
        return (f"<b>{row['importe']:,.2f} €</b> · {licit}<br>"
                f"{row['titular_remitente']} (remitente) → {row['titular_destinatario']} (destinatario)<br>"
                f"{ts_str} · {row['tipo_operacion']} · {row['sentido']}<br>"
                f"Entidad: {ent}"
                + (f"<br>Tipología: {row['tipologia']}" if row["es_ilicito"] else ""))

    def _añadir_nodos_3d(self, fig, pos):
        """Añade al figure las trazas de nodos (glow + nítidos) por clase, con
        hover enriquecido y etiquetas en banco/clientes/entidades."""
        def coords(nodos):
            return ([pos[n][0] for n in nodos if n in pos],
                    [pos[n][1] for n in nodos if n in pos],
                    [pos[n][2] for n in nodos if n in pos])

        def glow(nodos, color, size):
            x, y, z = coords(nodos)
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers",
                marker=dict(size=size, color=color, opacity=0.16, line=dict(width=0)),
                hoverinfo="none", showlegend=False))

        def nodos_traza(nodos, color, size, symbol, nombre, textos=None, hovers=None, mostrar_label=False):
            x, y, z = coords(nodos)
            kwargs = dict(x=x, y=y, z=z, name=nombre, showlegend=True)
            if mostrar_label and textos is not None:
                kwargs.update(mode="markers+text", text=textos,
                              textposition="top center", textfont=dict(color="#e6e6ff", size=8))
            else:
                kwargs.update(mode="markers")
            kwargs.update(marker=dict(size=size, color=color, symbol=symbol, opacity=0.95,
                                      line=dict(color="#e6e6ff", width=0.6)))
            if hovers is not None:
                kwargs.update(hovertext=hovers, hoverinfo="text")
            fig.add_trace(go.Scatter3d(**kwargs))

        # Personas activas (solo hover).
        personas = list(self._personas_activas)
        if personas:
            hov = [self._hover_persona(p) for p in personas]
            nodos_traza(personas, "#5fd0c0", 3, "circle", "Persona asociada", hovers=hov)

        # Clientes (legítimos / implicados), con etiqueta node_id.
        cli_lic = [c for c in self.ids_clientes if not self.grafo.nodes[c]["es_ilicito"]]
        cli_ilic = [c for c in self.ids_clientes if self.grafo.nodes[c]["es_ilicito"]]
        glow(cli_lic, "#3b82f6", 10); glow(cli_ilic, "#ff2b4e", 14)
        nodos_traza(cli_lic, "#3b82f6", 4.5, "circle", "Cliente legítimo",
                    textos=cli_lic, hovers=[self._hover_cliente(c) for c in cli_lic], mostrar_label=True)
        nodos_traza(cli_ilic, "#ff2b4e", 6.5, "circle", "Cliente implicado (mula)",
                    textos=cli_ilic, hovers=[self._hover_cliente(c) for c in cli_ilic], mostrar_label=True)

        # Entidades por subtipo (etiqueta con el nombre).
        estilos_ent = {
            "banco": ("#ffd24c", "diamond", "Entidad: banco"),
            "exchange_cripto": ("#ff8c1a", "diamond", "Entidad: exchange"),
            "app_inversion": ("#7CFC58", "square", "Entidad: app inversión"),
            "wallet": ("#b15cff", "square", "Entidad: wallet"),
        }
        for tipo, (color, symbol, nombre) in estilos_ent.items():
            nodos = self.entidades_por_tipo.get(tipo, [])
            if not nodos:
                continue
            glow(nodos, color, 12)
            etiquetas = [self.entidades[n]["nombre"] for n in nodos]
            nodos_traza(nodos, color, 7, symbol, nombre, textos=etiquetas,
                        hovers=[self._hover_entidad(n) for n in nodos], mostrar_label=True)

        # NextGen Bank (centro, prominente) con glow y etiqueta.
        glow(["NEXTGEN_BANK"], "#fff2b0", 26)
        nodos_traza(["NEXTGEN_BANK"], "#fff2b0", 16, "diamond", "NextGen Bank",
                    textos=["NextGen Bank"], hovers=[self._hover_banco()], mostrar_label=True)

    def _hover_banco(self):
        b = self.grafo.nodes["NEXTGEN_BANK"]
        return (f"<b>{b['nombre']}</b><br>Tipo: {b['tipo_nodo']}<br>"
                f"Jurisdicción: {b['jurisdiccion']}<br>Regulado: {'Sí' if b['regulado'] else 'No'}")

    def _hover_cliente(self, c):
        a = self.grafo.nodes[c]
        return (f"<b>{a['node_id']} · {a['nombre']}</b><br>"
                f"Riesgo KYC: {a['riesgo_kyc']}<br>"
                f"Nacionalidad: {a['nacionalidad']} (riesgo {a['nacionalidad_riesgo']})<br>"
                f"Sector: {a['sector_actividad']}<br>"
                f"Ingresos: {a['ingresos_declarados']:,.0f} · Gastos: {a['gastos_declarados']:,.0f} · "
                f"Saldo: {a['saldo']:,.0f}<br>"
                f"Rol red: {a['rol_red']} · ¿Ilícito?: {'Sí' if a['es_ilicito'] else 'No'}")

    def _hover_entidad(self, n):
        a = self.entidades[n]
        return (f"<b>{a['nombre']}</b><br>Tipo: {a['tipo_entidad']}<br>"
                f"Jurisdicción: {a['jurisdiccion']}<br>Riesgo: {a['riesgo']}<br>"
                f"Regulado: {'Sí' if a['regulado'] else 'No'}")

    def _hover_persona(self, p):
        a = self.grafo.nodes[p]
        idp = a.get("cliente_asociado")
        nombre_cli = self.info_cliente.get(idp, {}).get("nombre", idp)
        ent_nombre = a.get("entidad_nombre", "—")
        ent_tipo = a.get("entidad_tipo", "—")
        return (f"<b>{a['nombre']}</b> (persona asociada)<br>"
                f"Cuenta en: {ent_nombre} ({ent_tipo})<br>"
                f"Asociada al cliente: {idp} · {nombre_cli}")

    # =========================================================================
    # 6.12) EXPORTACIÓN OPCIONAL A CSV
    # =========================================================================
    def exportar_csv(self, ruta="/content/"):
        """Exporta los DataFrames a CSV (opcional, protegido). Recuerda que el
        sistema de archivos de Colab es EFÍMERO."""
        try:
            if not ruta.endswith("/"):
                ruta += "/"
            self.df_clientes.to_csv(f"{ruta}clientes.csv", index=False)
            self.df_personas.to_csv(f"{ruta}personas.csv", index=False)
            self.df_entidades.to_csv(f"{ruta}entidades.csv", index=False)
            self.df_transacciones.to_csv(f"{ruta}transacciones.csv", index=False)
            print(f"[OK] CSV exportados en '{ruta}'.")
        except Exception as e:
            print(f"[AVISO] No se pudieron exportar los CSV: {e}")
            return
        try:
            from google.colab import files  # type: ignore
            for f in ("clientes.csv", "personas.csv", "entidades.csv", "transacciones.csv"):
                files.download(f"{ruta}{f}")
        except Exception:
            pass


# ==============================================================================
# 7) BLOQUE DE DEMOSTRACIÓN
# ==============================================================================
if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # Interruptor de la demostración:
    #   False -> MODO ESCENARIO BASE (Paso 1 de la defensa): solo el tablero,
    #            SIN transacciones. Es lo que el Script 2 (atacante) recibirá.
    #   True  -> MODO SISTEMA COMPLETO (verificación): además genera la actividad
    #            (lo que en el proyecto hará el atacante) y muestra todo con
    #            transacciones. Sirve para comprobar que la refactorización NO
    #            altera el comportamiento previo (idéntico con semilla fija).
    # -------------------------------------------------------------------------
    GENERAR_ACTIVIDAD_DEMO = False

    # 1) Instanciar y construir SOLO el escenario base (tablero sin transacciones).
    sandbox = FinancialSandbox(CONFIG)
    sandbox.construir_escenario()

    if GENERAR_ACTIVIDAD_DEMO:
        # ---- MODO SISTEMA COMPLETO (verificación) ---------------------------
        # NOTA: en el proyecto, será el Script 2 (agente atacante, RL) quien
        # invoque generar_actividad() (o los métodos inyectar_*) sobre el
        # escenario base. Aquí se llama directamente solo para verificar.
        # Se llama inmediatamente después de construir_escenario(), sin nada que
        # consuma aleatoriedad en medio, para preservar la reproducibilidad.
        sandbox.generar_actividad()
        sandbox.resumen()

        print(">>> df_clientes (primeras filas):")
        print(sandbox.df_clientes.head(6).to_string(index=False))
        print("\n>>> df_transacciones (primeras filas):")
        cols = ["id_transaccion", "id_flujo", "origen", "destino", "importe", "timestamp",
                "tipo_operacion", "titular_remitente", "titular_destinatario", "sentido",
                "es_ilicito", "tipologia"]
        print(sandbox.df_transacciones[cols].head(12).to_string(index=False))
        print()

        # Exportación opcional a CSV (descomenta para guardar en /content/).
        # sandbox.exportar_csv("/content/")

        # Visualizaciones CON transacciones (todas las características visuales).
        sandbox.visualizar()
        sandbox.visualizar_3d(exportar_html=True,
                              ruta_html="/content/grafo_3d_nextgen.html",
                              max_aristas_3d=CONFIG["MAX_ARISTAS_3D"])
    else:
        # ---- MODO ESCENARIO BASE (Paso 1 de la defensa) ---------------------
        sandbox.resumen_escenario()

        # Visualizaciones del TABLERO BASE (solo nodos, sin aristas).
        sandbox.visualizar()
        sandbox.visualizar_3d(exportar_html=True,
                              ruta_html="/content/grafo_3d_escenario_base.html",
                              max_aristas_3d=CONFIG["MAX_ARISTAS_3D"])


# ==============================================================================
# 8) NOTA DE INTEGRACIÓN: CÓMO CONSUMIR ESTE SANDBOX (Scripts 2 y 3)
# ==============================================================================
# ------------------------------------------------------------------------------
# ESTRUCTURA DEL GRAFO Y ESQUEMA DE ATRIBUTOS
# ------------------------------------------------------------------------------
# self.grafo es un networkx.MultiDiGraph con 4 clases de nodo (atributo tipo_nodo):
#   * "banco_central" (NEXTGEN_BANK): node_id, nombre, tipo_nodo, jurisdiccion,
#       riesgo, regulado.
#   * "cliente" (P001..P150): node_id, nombre, tipo_nodo, banco, riesgo_kyc,
#       nacionalidad, nacionalidad_riesgo, sector_actividad, ingresos_declarados,
#       gastos_declarados, saldo, rol_red, es_ilicito.
#   * "persona" (C0001..C1500, solo las activas son nodos): node_id, nombre,
#       tipo_nodo, cliente_asociado.
#   * "entidad" (64): node_id, nombre, tipo_nodo, tipo_entidad, jurisdiccion,
#       riesgo, regulado.
# ARISTAS (transacciones; key = id_transaccion): id_transaccion, id_flujo, origen,
#   destino, importe, timestamp, tipo_operacion, canal, titular_remitente,
#   titular_destinatario, entidad_implicada, jurisdiccion_origen,
#   jurisdiccion_destino, sentido, es_ilicito, tipologia, id_esquema.
#
# NOTA DE PRIVACIDAD: solo de los 150 clientes de NextGen Bank se conocen saldo y
# características de cuenta. De cualquier cuenta externa (entidad), aunque su
# titular sea un cliente, NO se conocen saldo ni características: solo el titular y
# el movimiento (por eso las entidades no tienen saldo).
#
# ------------------------------------------------------------------------------
# SEPARACIÓN ESCENARIO / ACTIVIDAD (refactorización para el Script 2 atacante)
# ------------------------------------------------------------------------------
# La clase distingue dos responsabilidades:
#   * construir_escenario(): construye SOLO el TABLERO BASE estático (NextGen Bank
#     + 150 clientes + 64 entidades), SIN ninguna transacción. df_transacciones
#     queda vacío (con sus columnas) y df_personas contiene las 1500 relaciones
#     cliente-contacto con activa=False. Las personas aún NO son nodos del grafo.
#   * generar_actividad(): genera TODA la actividad (flujos sencillos lícitos y
#     complejos ilícitos = las 5 tipologías, backbone, titulares, sentido y ground
#     truth) sobre un escenario ya construido, y (re)construye/valida los DataFrames.
#   * construir_sistema(): compatibilidad = construir_escenario() + generar_actividad().
#     Con una semilla fija produce EXACTAMENTE el mismo sistema que antes de la
#     refactorización (el orden de consumo de aleatoriedad es idéntico).
# En el proyecto, el Script 2 (agente atacante, RL) recibirá un escenario base
# (construir_escenario) y será él quien llame a generar_actividad() o, con mayor
# control, a los métodos inyectar_pitufeo / inyectar_flujo_circular /
# inyectar_abanico_dispersion / inyectar_concentracion / inyectar_capas_intermediacion
# para crear, encadenar y combinar tipologías. Estos métodos se conservan intactos.
#
# ------------------------------------------------------------------------------
# MODELO DE FLUJOS (multi-hop) Y CÓMO LO CONSUMEN LOS SCRIPTS 2 Y 3
# ------------------------------------------------------------------------------
# El dinero entra/sale por NextGen Bank (aristas de respaldo NEXTGEN_BANK<->cliente,
# id_flujo que empieza por "BACKBONE_"). Cada FLUJO (id_flujo) agrupa 1-5
# interacciones de un cliente a través de sus personas asociadas y entidades.
# Los flujos SENCILLOS son lícitos; los COMPLEJOS son ilícitos y constituyen las 5
# tipologías (id_esquema agrupa cada instancia; ver self.metadatos_esquemas).
#
# Objetos públicos: self.grafo, self.df_clientes, self.df_personas,
# self.df_entidades, self.df_transacciones, self.metadatos_esquemas.
# Recorrer todas las transacciones:  for u,v,k,d in sandbox.grafo.edges(keys=True, data=True): ...
# Reconstruir una tipología:         df[df.id_esquema == "ESQ_capas_intermediacion_001"].sort_values("timestamp")
# Ground truth: es_ilicito/tipologia (operación) y es_ilicito/rol_red (cliente).
#
# PROBADO Y FUNCIONA: ejecutado tras la refactorización en ambos modos: escenario
# base (sin transacciones: visualizaciones 2D/3D solo con nodos) y sistema completo
# (idéntico al previo con semilla fija). SEMILLA=None da escenarios distintos;
# SEMILLA entera es reproducible. Incluye carga de Excel, resumen, validaciones y
# visualizaciones 2D y 3D (HTML autónomo).
# ==============================================================================
