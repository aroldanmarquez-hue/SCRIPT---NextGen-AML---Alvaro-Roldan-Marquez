# -*- coding: utf-8 -*-
"""
================================================================================
 NextGen AML — SCRIPT 2: AGENTE ATACANTE (Reinforcement Learning)
================================================================================
Trabajo Fin de Máster (TFM): «NextGen AML: ecosistema adversarial de IA para la
detección y anticipación del blanqueo de capitales con GNNs y Reinforcement
Learning». Máster Universitario en Tecnologías Financieras — Universidad
Pontificia Comillas (ICAI).

Este es el SCRIPT 2 del proyecto. Implementa el AGENTE ATACANTE, que GENERA TODAS
las transacciones del sistema sobre el ESCENARIO BASE creado por el Script 1
(Financial Sandbox). El atacante:
  - REUTILIZA (no reimplementa) la mecánica de transacciones del Sandbox: flujos
    sencillos lícitos (_flujo_sencillo) y las 5 tipologías ilícitas multi-hop
    (inyectar_pitufeo, inyectar_flujo_circular, inyectar_abanico_dispersion,
    inyectar_concentracion, inyectar_capas_intermediacion), con SUS MISMOS
    parámetros, límites y proporciones (no se cambia ningún valor).
  - Añade SOBRE ELLO una capa de REINFORCEMENT LEARNING ligero (numpy): una
    política de probabilidades sobre las 5 tipologías que se ACTUALIZA por prueba
    y error según la recompensa de un DEFENSOR PROXY heurístico interno. La
    recompensa incorpora la MAGNITUD del importe blanqueado (evadir moviendo más
    dinero recompensa más; ser detectado moviendo mucho penaliza más).
  - SEPARA el aprendizaje de la generación en DOS FASES: entrenar() aprende la
    política en muchos episodios simulados (sandbox temporal, hasta converger) y
    generar_actividad() genera la red definitiva con la política CONGELADA.
  - Genera la red de forma INCREMENTAL (conociendo el orden de aparición) para
    ANIMAR la aparición progresiva de las transacciones en un HTML 3D interactivo
    (Paso 2 de la defensa), con la MISMA estética del Script 1, mostrando además
    el importe blanqueado acumulado (dinámico) y un panel del aprendizaje.

IMPORTANTE — DEFENSOR PROXY: el "defensor proxy" de este script es SOLO un
mecanismo interno para dar señal de recompensa al atacante. NO es el agente
defensor del Script 3 (GNNs/Transformers), que se implementará aparte y no aquí.

--------------------------------------------------------------------------------
CÓMO SE ENLAZA CON EL SCRIPT 1 (REQUISITO):
  - Requiere que la clase `FinancialSandbox` (y CONFIG, ESCALA_RIESGO) del Script 1
    estén disponibles en el entorno: por importación (mismo directorio:
    `from financial_sandbox import ...`) o porque el Script 1 se ha pegado/ejecutado
    en una celda ANTERIOR de Colab (sus nombres ya están en memoria).
  - Ejecuta SIEMPRE el Script 1 antes que este Script 2.
--------------------------------------------------------------------------------
"""

# ==============================================================================
# 0) INSTALACIÓN OPCIONAL (en Colab ya está todo instalado)
# ==============================================================================
# !pip install numpy pandas networkx matplotlib plotly openpyxl --quiet


# ==============================================================================
# 1) IMPORTS Y ENLACE CON EL SCRIPT 1
# ==============================================================================
import math
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Enlace con el Script 1. Si el Sandbox se importa como módulo, traemos sus
# nombres; si se pegó en una celda anterior de Colab, ya estarán en memoria.
try:
    from financial_sandbox import FinancialSandbox, CONFIG, ESCALA_RIESGO  # noqa: F401
except Exception:
    # Se asume que FinancialSandbox / CONFIG / ESCALA_RIESGO ya existen (Script 1
    # ejecutado en una celda anterior). Si no, se avisa al instanciar el atacante.
    pass


# ==============================================================================
# 2) CONFIGURACIÓN DEL ATACANTE (solo hiperparámetros del RL y de la animación;
#    NO duplica ni cambia ningún parámetro del Sandbox)
# ==============================================================================
CONFIG_ATACANTE = {
    # ---- Reinforcement Learning --------------------------------------------
    "TASA_APRENDIZAJE": 0.06,     # lr de la política de tipologías (exponentiated gradient)
    "PROB_MIN": 0.03,             # suelo de probabilidad por tipología (nunca se anula)

    # ---- CAMBIO 1: recompensa con MAGNITUD (importe blanqueado) -------------
    # El importe blanqueado de un flujo = suma de los importes de sus aristas
    # ILÍCITAS. Se normaliza con un valor de referencia y se usa para que evadir
    # moviendo MÁS dinero recompense más (y ser detectado moviendo mucho penalice
    # más). recompensa = ±(1 + K_MAGNITUD * magnitud_norm), con magnitud_norm en
    # [0,1]. Con TASA_APRENDIZAJE=0.06, lr*recompensa ∈ ~[-0.15, 0.15] -> estable.
    "IMPORTE_REF_BLANQUEO": 60000.0,
    "K_MAGNITUD": 1.5,

    # ---- CAMBIO 2: fase de ENTRENAMIENTO separada --------------------------
    "N_EPISODIOS_ENTRENAMIENTO": 3000,   # episodios simulados hasta converger
    "SEMILLA_OFFSET_ENTRENAMIENTO": 10000,  # semilla_tmp = semilla_real + offset

    # ---- DIVERSIDAD en GENERACIÓN (política de Boltzmann sobre lo aprendido) -
    # La política de exponentiated gradient converge fuerte (winner-take-all), lo
    # que daría una red casi monotipología (malo para entrenar al defensor del
    # Script 3 y poco realista: un blanqueador real diversifica para no dejar un
    # patrón único). Para GENERAR la red usamos una política de Boltzmann/softmax
    # sobre los valores aprendidos Q (recompensa media por tipología):
    #   politica_generacion = softmax(Q / TEMPERATURA_GENERACION)
    # Mantiene la tipología preferida como dominante pero hace aparecer las 5 de
    # forma apreciable. NO altera el entrenamiento (la convergencia se sigue viendo
    # en la curva y en self.politica). T=0.7 -> mezcla ~45/22/14/10/9 (calibrado).
    "TEMPERATURA_GENERACION": 0.7,

    # ---- CAMBIO 3: calibración del % de transacciones ILÍCITAS -------------
    # Override (SOLO en el atacante) sobre la probabilidad de flujo complejo, sin
    # tocar PROB_FLUJO_COMPLEJO del Script 1. Ajustado empíricamente para que las
    # TRANSACCIONES ilícitas queden de forma estable en 5-12 % (objetivo ~8-10 %).
    # Valor final calibrado empíricamente: 1.25 -> transacciones ilícitas ~9 %
    # (rango medido 8.5-9.7 % en varias semillas), centrado en el objetivo 8-10 %.
    "CALIBRACION_FLUJO_COMPLEJO": 1.25,

    # Pesos del DEFENSOR PROXY (heurístico; calculados a partir de señales
    # estructurales de cada flujo, NO del ground truth).
    "PROXY_W_UMBRAL": 1.6,        # fragmentación con importes justo por debajo del umbral
    "PROXY_W_VELOCIDAD": 0.9,     # ráfaga rápida (poco tiempo entre operaciones)
    "PROXY_W_RIESGO": 1.2,        # multi-hop hacia entidades de alto riesgo
    "PROXY_W_HOPS": 0.7,          # nº de saltos (cadenas largas)
    "PROXY_W_RETORNO": 1.1,       # el dinero regresa al cliente de origen (ciclo)
    "PROXY_BIAS": 3.6,            # sesgo (controla la tasa media de detección ~40 %)

    # ---- Animación 3D (Paso 2) ---------------------------------------------
    # Tope de aristas DIBUJADAS (datos: 100 % en los DataFrames). Debe dejar
    # margen sobre las ~800-1100 ilícitas para mostrar también fondo lícito. Más
    # aristas/fotogramas = HTML más grande; reduce estos valores para un archivo
    # más ligero (la animación sigue mostrando todas las ilícitas + muestra lícita).
    "MAX_ARISTAS_ANIM": 2000,
    "N_FRAMES_ANIM": 16,          # nº de fotogramas (revelación por lotes temporales)
}

# Orden canónico de las 5 tipologías (acciones de la política).
TIPOLOGIAS = ["pitufeo", "flujo_circular", "abanico_dispersion",
              "concentracion", "capas_intermediacion"]

# Factor de modulación de la probabilidad de flujo complejo por nivel de riesgo.
# (Se REPLICA EXACTAMENTE el del Script 1 — está hardcodeado en su bucle, no en
#  CONFIG — para respetar el mismo valor sin cambiarlo.)
FACTOR_RIESGO_COMPLEJO = {3: 0.20, 4: 0.35, 5: 0.50, 6: 0.70}


# ==============================================================================
# 3) CLASE PRINCIPAL: AgenteAtacante
# ==============================================================================
class AgenteAtacante:
    """
    Agente atacante con Reinforcement Learning ligero que ORQUESTA la generación
    de transacciones del Financial Sandbox.

    El aprendizaje y la generación están SEPARADOS en dos fases (Cambio 2):
        - entrenar(): aprende la política en un sandbox temporal independiente
          (muchos episodios) hasta converger; no toca el sandbox real.
        - generar_actividad(): genera la red definitiva con la política CONGELADA.

    Atributos públicos de salida:
        - self.sandbox            : el FinancialSandbox (con el grafo y df ya poblados).
        - self.politica           : np.array(5) con la probabilidad de cada tipología.
        - self.df_entrenamiento   : registro por episodio de la fase de ENTRENAMIENTO.
        - self.df_recompensas     : registro por flujo complejo de la fase de GENERACIÓN.
        - self.historial_politica : evolución de la política durante el entrenamiento.
        - self.importe_blanqueado_total : € ilícitos movidos en la red generada.
    """

    def __init__(self, sandbox, config_atacante=None):
        """
        Parámetros
        ----------
        sandbox : FinancialSandbox
            Sandbox del Script 1. Si aún no tiene el escenario base construido, se
            construye aquí (construir_escenario). NO se toca su lógica ni parámetros.
        config_atacante : dict | None
            Hiperparámetros del RL/animación (por defecto CONFIG_ATACANTE).
        """
        if sandbox is None:
            raise ValueError("Debes pasar un FinancialSandbox (Script 1).")
        self.sandbox = sandbox
        self.cfg = dict(config_atacante or CONFIG_ATACANTE)

        # El RL comparte la semilla del Sandbox (reproducibilidad): random y
        # np.random ya fueron sembrados en FinancialSandbox.__init__.
        self.semilla = getattr(sandbox, "semilla", None)

        # Si el escenario base no está construido todavía, se construye.
        if not getattr(sandbox, "ids_clientes", None):
            sandbox.construir_escenario()

        # --- Política del RL -------------------------------------------------
        # Inicialización UNIFORME (coincide con el random.choice uniforme que usa
        # el Sandbox en _flujo_complejo: así partimos de los valores del Sandbox).
        self.pesos = np.ones(len(TIPOLOGIAS), dtype=float)
        self.politica = self.pesos / self.pesos.sum()          # se APRENDE (entrenamiento)
        self.politica_generacion = self.politica.copy()        # se usa para GENERAR (Boltzmann)
        self.q_tipologia = None                                # valores aprendidos Q por tipología

        # --- Registro del ENTRENAMIENTO (fase 1) ----------------------------
        self._registro_entrenamiento = []   # filas de df_entrenamiento
        self.df_entrenamiento = None
        self.historial_politica = [self.politica.copy()]
        self._recompensa_entrenamiento = 0.0
        self._entrenado = False

        # --- Registro de la GENERACIÓN (fase 2) -----------------------------
        self._registro = []                 # filas de df_recompensas (informativo)
        self.df_recompensas = None
        self._n_simples = 0
        self._n_complejos = 0
        self.importe_blanqueado_total = 0.0  # suma de aristas ilícitas (multi-hop)
        self.importe_inyectado_total = 0.0   # dinero realmente inyectado (sin doble conteo)

        # Mapa nombre_entidad -> nivel de riesgo (entero), para el proxy.
        self._riesgo_entidad = {}
        for _, e in sandbox.df_entidades.iterrows():
            self._riesgo_entidad[e["nombre"]] = ESCALA_RIESGO.get(e["riesgo"], 3)

        # Buffer para capturar las aristas de cada flujo recién generado (hook).
        self._buffer = []

    # =========================================================================
    # 3.1) HOOK PARA CAPTURAR LAS ARISTAS DE UN FLUJO (sin tocar el Script 1)
    # =========================================================================
    def _instalar_hook(self, sandbox=None):
        """Envuelve (a nivel de instancia) sandbox._agregar_tx para registrar en
        un buffer cada arista creada. NO modifica el archivo del Script 1 ni su
        lógica/aleatoriedad: solo añade un efecto colateral de registro. Funciona
        tanto sobre el sandbox real como sobre el temporal de entrenamiento."""
        sandbox = sandbox or self.sandbox
        self._hook_sandbox = sandbox
        self._agregar_tx_original = sandbox._agregar_tx

        def _wrap(origen, destino, *args, **kwargs):
            id_tx = self._agregar_tx_original(origen, destino, *args, **kwargs)
            try:
                self._buffer.append(dict(sandbox.grafo.edges[origen, destino, id_tx]))
            except Exception:
                pass
            return id_tx

        sandbox._agregar_tx = _wrap

    def _desinstalar_hook(self):
        """Restaura el método original en el sandbox que tenía el hook."""
        if hasattr(self, "_agregar_tx_original") and hasattr(self, "_hook_sandbox"):
            self._hook_sandbox._agregar_tx = self._agregar_tx_original

    # =========================================================================
    # 3.2) DEFENSOR PROXY (heurístico interno; NO es el Script 3)
    # =========================================================================
    def _proxy_detecta(self, edges, cliente):
        """
        Decide si un flujo ilícito es "detectado" por un defensor heurístico,
        usando SOLO señales estructurales del flujo (importes, ritmo, riesgo de
        entidades, nº de saltos, retorno al origen). NO usa es_ilicito/tipologia
        (no hace trampa con el ground truth). Devuelve (detectado: bool, prob).
        """
        ilic = [e for e in edges if e.get("es_ilicito")]
        if not ilic:
            return False, 0.0
        cfg = self.cfg
        U = self.sandbox.config["PITUFEO_UMBRAL"]

        # Señal 1: fragmentación con importes justo por debajo del umbral.
        importes = [e["importe"] for e in ilic]
        frac_umbral = float(np.mean([1.0 if (0.5 * U <= im < U) else 0.0 for im in importes]))

        # Señal 2: velocidad de la ráfaga (poco tiempo entre operaciones).
        ts = sorted(e["timestamp"] for e in ilic)
        if len(ts) >= 2:
            gaps_h = [(ts[i + 1] - ts[i]).total_seconds() / 3600.0 for i in range(len(ts) - 1)]
            gap_med = float(np.median(gaps_h))
            velocidad = 1.0 if gap_med < 24 else (0.5 if gap_med < 72 else 0.0)
        else:
            velocidad = 0.0

        # Señal 3: multi-hop hacia entidades de alto riesgo.
        riesgos = [self._riesgo_entidad.get(e["entidad_implicada"], 0)
                   for e in ilic if e.get("entidad_implicada")]
        riesgo_norm = (max(riesgos) / 6.0) if riesgos else 0.0

        # Señal 4: nº de saltos (cadenas largas).
        hops_norm = min(len(ilic), 6) / 6.0

        # Señal 5: el dinero REGRESA al cliente de origen (ciclo/round-trip).
        retorno = 1.0 if any(e["destino"] == cliente for e in ilic) else 0.0

        score = (cfg["PROXY_W_UMBRAL"] * frac_umbral
                 + cfg["PROXY_W_VELOCIDAD"] * velocidad
                 + cfg["PROXY_W_RIESGO"] * riesgo_norm
                 + cfg["PROXY_W_HOPS"] * hops_norm
                 + cfg["PROXY_W_RETORNO"] * retorno
                 - cfg["PROXY_BIAS"])
        prob = 1.0 / (1.0 + math.exp(-score))
        detectado = (random.random() < prob)
        return detectado, prob

    # =========================================================================
    # 3.3) ACTUALIZACIÓN DE LA POLÍTICA (exponentiated gradient, estable)
    # =========================================================================
    def _actualizar_politica(self, idx_tipologia, recompensa):
        """Sube/baja la probabilidad de la tipología usada según la recompensa
        (exponentiated gradient), renormalizando con un suelo para que ninguna se
        anule. La recompensa incorpora la magnitud del importe blanqueado (Cambio 1)."""
        cfg = self.cfg
        # prob *= exp(lr * recompensa) sobre la tipología elegida; renormalizar.
        nuevos = self.politica.copy()
        nuevos[idx_tipologia] *= math.exp(cfg["TASA_APRENDIZAJE"] * recompensa)
        nuevos = nuevos / nuevos.sum()
        nuevos = np.clip(nuevos, cfg["PROB_MIN"], None)
        nuevos = nuevos / nuevos.sum()
        self.politica = nuevos
        self.pesos = nuevos.copy()  # mantiene la escala acotada (estabilidad numérica)

    # =========================================================================
    # 3.3b) HELPERS COMPARTIDOS: elegir+generar tipología y evaluar (proxy+magnitud)
    # =========================================================================
    def _metodo_tipologia(self, sandbox, tipologia):
        """Devuelve el método inyectar_* del sandbox para una tipología."""
        return {
            "pitufeo": sandbox.inyectar_pitufeo,
            "flujo_circular": sandbox.inyectar_flujo_circular,
            "abanico_dispersion": sandbox.inyectar_abanico_dispersion,
            "concentracion": sandbox.inyectar_concentracion,
            "capas_intermediacion": sandbox.inyectar_capas_intermediacion,
        }[tipologia]

    def _elegir_y_generar(self, sandbox, cliente, n_int, politica=None):
        """ACCIÓN del RL: elige la tipología según `politica` (por defecto la que
        se está aprendiendo; en generación se pasa la política de Boltzmann) y
        genera el flujo complejo en `sandbox` reutilizando su método inyectar_*.
        Devuelve (idx, tipologia, edges_del_flujo)."""
        if politica is None:
            politica = self.politica
        idx = int(np.random.choice(len(TIPOLOGIAS), p=politica))
        tipologia = TIPOLOGIAS[idx]
        self._buffer = []                       # buffer limpio (lo llena el hook)
        self._metodo_tipologia(sandbox, tipologia)(cliente, n_int)
        return idx, tipologia, list(self._buffer)

    def _evaluar(self, edges, cliente):
        """Defensor proxy + RECOMPENSA CON MAGNITUD (Cambio 1).

        Devuelve (detectado, prob_det, importe_blanqueado, importe_inyectado,
        magnitud_norm, recompensa, id_flujo).
          - importe_blanqueado: SUMA de los importes de las aristas ILÍCITAS del
            flujo (incluye la recirculación multi-hop; se usa para la recompensa).
          - importe_inyectado: dinero REALMENTE blanqueado, SIN doble conteo
            multi-hop = suma de las aristas ilícitas cuyo ORIGEN es el cliente del
            esquema (lo que el blanqueador saca de su cuenta hacia el esquema).
        """
        cfg = self.cfg
        detectado, prob_det = self._proxy_detecta(edges, cliente)
        ilic = [e for e in edges if e.get("es_ilicito")]
        importe_blanqueado = float(sum(e["importe"] for e in ilic))
        importe_inyectado = float(sum(e["importe"] for e in ilic if e["origen"] == cliente))
        magnitud_norm = min(importe_blanqueado / cfg["IMPORTE_REF_BLANQUEO"], 1.0)
        base = 1.0 + cfg["K_MAGNITUD"] * magnitud_norm
        recompensa = -base if detectado else base
        id_flujo = ilic[0]["id_flujo"] if ilic else None
        return (detectado, prob_det, importe_blanqueado, importe_inyectado,
                magnitud_norm, recompensa, id_flujo)

    # =========================================================================
    # 3.4) FASE 1 — ENTRENAMIENTO (sandbox temporal independiente)  [CAMBIO 2]
    # =========================================================================
    def entrenar(self, n_episodios=None, verbose=True):
        """
        Entrena la POLÍTICA del atacante en muchos EPISODIOS simulados, sobre un
        SANDBOX TEMPORAL e independiente (NO toca el sandbox real de generación),
        hasta que la política converge. En cada episodio: elige un cliente
        elegible, elige tipología según la política, genera el flujo complejo,
        lo evalúa con el defensor proxy y la RECOMPENSA CON MAGNITUD (Cambio 1), y
        actualiza la política (exponentiated gradient).

        REPRODUCIBILIDAD: se guarda y restaura el estado de los RNG globales
        alrededor del entrenamiento, de modo que la fase de generación procede
        EXACTAMENTE igual que si el entrenamiento no hubiera tocado los globales
        (el entrenamiento influye en la generación SOLO a través de la política).
        """
        cfg = self.cfg
        if n_episodios is None:
            n_episodios = cfg["N_EPISODIOS_ENTRENAMIENTO"]

        # --- Guardar el estado de los RNG globales (reproducibilidad) --------
        estado_random = random.getstate()
        estado_np = np.random.get_state()

        # --- Sandbox TEMPORAL con semilla derivada (reproducible, independiente).
        config_tmp = dict(self.sandbox.config)
        semilla_real = self.semilla if self.semilla is not None else 0
        config_tmp["SEMILLA"] = int(semilla_real) + int(cfg["SEMILLA_OFFSET_ENTRENAMIENTO"])
        sandbox_tmp = FinancialSandbox(config_tmp)
        sandbox_tmp.construir_escenario()  # carga Excel y crea nodos (rápido)

        # Clientes ELEGIBLES (riesgo >= RIESGO_MIN_ILICITO), ponderados por el
        # mismo factor de riesgo que usa el Sandbox (quién hace más esquemas).
        elegibles, pesos_cli = [], []
        rmin = sandbox_tmp.config["RIESGO_MIN_ILICITO"]
        for c in sandbox_tmp.ids_clientes:
            nivel = ESCALA_RIESGO.get(sandbox_tmp.info_cliente[c]["riesgo_kyc"], 3)
            if nivel >= rmin:
                elegibles.append(c)
                pesos_cli.append(FACTOR_RIESGO_COMPLEJO.get(nivel, 0.2))
        pesos_cli = np.array(pesos_cli, dtype=float)
        pesos_cli = pesos_cli / pesos_cli.sum()

        self._instalar_hook(sandbox_tmp)
        try:
            for ep in range(1, n_episodios + 1):
                cliente = str(np.random.choice(elegibles, p=pesos_cli))
                n_int = random.randint(sandbox_tmp.config["INTERACCIONES_FLUJO_MIN"] + 2,
                                       sandbox_tmp.config["INTERACCIONES_FLUJO_MAX"])  # [3,5]
                idx, tipologia, edges = self._elegir_y_generar(sandbox_tmp, cliente, n_int)
                detectado, prob, importe, inyectado, mag, recompensa, idf = self._evaluar(edges, cliente)

                # APRENDIZAJE.
                self._actualizar_politica(idx, recompensa)
                self.historial_politica.append(self.politica.copy())
                self._recompensa_entrenamiento += recompensa

                fila = {"episodio": ep, "cliente": cliente, "tipologia": tipologia,
                        "detectado": bool(detectado), "prob_deteccion": round(float(prob), 4),
                        "importe_blanqueado": round(importe, 2),
                        "importe_inyectado": round(inyectado, 2),
                        "magnitud_norm": round(float(mag), 4),
                        "recompensa": round(float(recompensa), 4),
                        "recompensa_acumulada": round(self._recompensa_entrenamiento, 4)}
                for t, p in zip(TIPOLOGIAS, self.politica):
                    fila[f"p_{t}"] = round(float(p), 4)
                self._registro_entrenamiento.append(fila)

                # Limpieza: eliminar las aristas del flujo del grafo temporal para
                # NO acumular memoria a lo largo de miles de episodios.
                for e in edges:
                    try:
                        sandbox_tmp.grafo.remove_edge(e["origen"], e["destino"], e["id_transaccion"])
                    except Exception:
                        pass
        finally:
            self._desinstalar_hook()
            # Restaurar el estado de los RNG globales: la generación procede igual.
            random.setstate(estado_random)
            np.random.set_state(estado_np)
            del sandbox_tmp  # se descarta el sandbox temporal

        self.df_entrenamiento = pd.DataFrame(self._registro_entrenamiento)
        self._entrenado = True

        # --- POLÍTICA DE GENERACIÓN (Boltzmann sobre los valores aprendidos) --
        # Q[t] = recompensa media obtenida con cada tipología durante el
        # entrenamiento (valor de acción aprendido). La política de generación es
        # softmax(Q / T): mantiene la preferida dominante pero diversifica (las 5
        # tipologías aparecen), para un dataset realista y útil al defensor.
        dfe = self.df_entrenamiento
        q = np.array([dfe.loc[dfe["tipologia"] == t, "recompensa"].mean()
                      if (dfe["tipologia"] == t).any() else 0.0 for t in TIPOLOGIAS], dtype=float)
        q = np.nan_to_num(q, nan=0.0)
        self.q_tipologia = q
        T = max(1e-3, float(self.cfg["TEMPERATURA_GENERACION"]))
        e = np.exp((q - q.max()) / T)
        self.politica_generacion = e / e.sum()

        if verbose:
            self._resumen_entrenamiento()
        return self

    def _resumen_entrenamiento(self):
        """Breve resumen de la convergencia del entrenamiento."""
        df = self.df_entrenamiento
        if df is None or len(df) == 0:
            return
        evas = 1.0 - df["detectado"].mean()
        pref = TIPOLOGIAS[int(np.argmax(self.politica))]
        print("=" * 72)
        print(f"ENTRENAMIENTO RL COMPLETADO · {len(df)} episodios")
        print("=" * 72)
        print(f"  Recompensa total de entrenamiento : {self._recompensa_entrenamiento:+.1f}")
        print(f"  Evasión media (sobre el proxy)     : {100*evas:.1f} %")
        print(f"  Importe blanqueado medio por flujo : {df['importe_blanqueado'].mean():,.0f} €")
        print(f"  Tipología preferida (convergida)   : {pref} (p={self.politica.max():.3f})")
        print("  Política APRENDIDA (converge) | política de GENERACIÓN (Boltzmann, diversa):")
        for i in np.argsort(-self.politica):
            pg = self.politica_generacion[i] if self.politica_generacion is not None else float("nan")
            print(f"    {TIPOLOGIAS[i]:<24}: aprendida {self.politica[i]:.3f}  ->  generación {pg:.3f}")
        print()

    # =========================================================================
    # 3.4b) FASE 2 — GENERACIÓN de la red definitiva (política CONGELADA)
    # =========================================================================
    def generar_actividad(self, verbose=True):
        """
        Genera la red DEFINITIVA sobre el SANDBOX REAL recorriendo los 150 clientes
        con la MISMA estructura de bucle, parámetros y límites del Script 1.
        Usa la POLÍTICA YA ENTRENADA y CONGELADA para elegir la tipología de los
        flujos complejos (en esta fase NO se actualiza la política).

        Calibración (Cambio 3): la probabilidad de flujo complejo se multiplica por
        CALIBRACION_FLUJO_COMPLEJO (override del atacante; NO toca el Sandbox) para
        que las TRANSACCIONES ilícitas queden establemente en 5-12 %.
        """
        sb = self.sandbox
        if not sb.ids_clientes:
            raise RuntimeError("El escenario base no está construido (Script 1).")
        if not self._entrenado:
            print("[AVISO] generar_actividad() sin entrenar: se usa la política inicial "
                  "(uniforme). Llama antes a entrenar() para una política aprendida.")
        cfg = sb.config
        calib = self.cfg["CALIBRACION_FLUJO_COMPLEJO"]

        self._instalar_hook(sb)
        try:
            for cliente in sb.ids_clientes:
                info = sb.info_cliente[cliente]
                nivel = ESCALA_RIESGO.get(info["riesgo_kyc"], 3)
                elegible = nivel >= cfg["RIESGO_MIN_ILICITO"]
                factor = FACTOR_RIESGO_COMPLEJO.get(nivel, 0.0)
                p_complejo_base = cfg["PROB_FLUJO_COMPLEJO"] * factor if elegible else 0.0

                objetivo = random.randint(cfg["INTERACCIONES_CLIENTE_MIN"],
                                          cfg["INTERACCIONES_CLIENTE_MAX"])

                # Backbone: 2-4 ingresos del banco (idéntico al Sandbox).
                for _ in range(random.randint(2, 4)):
                    sb._backbone_ingreso(cliente, random.randint(0, sb.ventana_dias),
                                         round(info["ingresos_declarados"] * random.uniform(0.5, 1.0), 2))

                # 3 flujos semilla hacia 3 contactos distintos (mín. garantizado).
                contactos = list(sb.contactos_de.get(cliente, []))
                random.shuffle(contactos)
                semillas = contactos[:cfg["MIN_CONTACTOS_DISTINTOS"]]
                realizado = 0
                for contacto in semillas:
                    if realizado >= objetivo:
                        break
                    sb._flujo_sencillo(cliente, n_int=1, contacto_forzado=contacto)
                    self._n_simples += 1
                    realizado += 1

                # Flujos adicionales hasta el objetivo.
                while realizado < objetivo:
                    restante = objetivo - realizado
                    p_complejo = p_complejo_base * calib  # override de calibración
                    hacer_complejo = (random.random() < p_complejo) and (restante >= 3)
                    if hacer_complejo:
                        n_int = random.randint(3, min(cfg["INTERACCIONES_FLUJO_MAX"], restante))
                        self._generar_complejo_congelado(cliente, n_int)
                        self._n_complejos += 1
                    else:
                        n_int = random.randint(1, min(2, restante))
                        sb._flujo_sencillo(cliente, n_int)
                        self._n_simples += 1
                    realizado += n_int

                sb._interacciones_cliente[cliente] = realizado
        finally:
            self._desinstalar_hook()

        # DataFrames del Sandbox + registro informativo del atacante.
        sb.obtener_dataframes()
        self.df_recompensas = pd.DataFrame(self._registro)
        if verbose:
            sb._validar_coherencia()
        return self

    def _generar_complejo_congelado(self, cliente, n_int):
        """Flujo complejo en la fase de generación: elige tipología con la POLÍTICA
        DE GENERACIÓN (Boltzmann, diversa) CONGELADA (sin aprender). Calcula
        importe blanqueado/inyectado y detección del proxy SOLO de forma
        informativa (para el resumen y el HTML); acumula los importes."""
        idx, tipologia, edges = self._elegir_y_generar(
            self.sandbox, cliente, n_int, politica=self.politica_generacion)
        (detectado, prob, importe, inyectado, mag,
         recompensa, id_flujo) = self._evaluar(edges, cliente)
        self.importe_blanqueado_total += importe
        self.importe_inyectado_total += inyectado
        fila = {"paso": len(self._registro) + 1, "id_flujo": id_flujo, "cliente": cliente,
                "tipologia": tipologia, "detectado": bool(detectado),
                "prob_deteccion": round(float(prob), 4),
                "importe_blanqueado": round(importe, 2),
                "importe_inyectado": round(inyectado, 2),
                "magnitud_norm": round(float(mag), 4),
                "recompensa_informativa": round(float(recompensa), 4)}
        self._registro.append(fila)

    # =========================================================================
    # 3.4c) CONVENIENCIA: entrenar + generar de una vez
    # =========================================================================
    def ejecutar(self, n_episodios=None, verbose=True):
        """Atajo: entrena la política (fase 1) y genera la red definitiva (fase 2)."""
        self.entrenar(n_episodios=n_episodios, verbose=verbose)
        self.generar_actividad(verbose=verbose)
        return self

    # Alias de compatibilidad con la interfaz anterior (entrena + genera).
    def generar_actividad_con_aprendizaje(self, verbose=True):
        """[Compatibilidad] Equivale a ejecutar(): entrena y luego genera."""
        return self.ejecutar(verbose=verbose)

    # =========================================================================
    # 3.5) RESUMEN POR CONSOLA
    # =========================================================================
    def resumen(self):
        """Resumen del atacante: reporta POR SEPARADO (Cambio 3) la proporción de
        FLUJOS complejos y la de TRANSACCIONES ilícitas (métrica vinculante), más
        el resultado del entrenamiento y el importe blanqueado."""
        sb = self.sandbox
        df = sb.df_transacciones
        n_tx = len(df)
        n_ilic = int(df["es_ilicito"].sum()) if n_tx else 0
        pct_tx = (n_ilic / n_tx * 100) if n_tx else 0.0
        # Flujos (sin backbone).
        no_bb = df[~df["id_flujo"].astype(str).str.startswith("BACKBONE")]
        n_flujos = no_bb["id_flujo"].nunique()
        n_complejos = self._n_complejos
        n_simples = n_flujos - n_complejos
        pct_flujos_complejos = 100 * n_complejos / max(1, n_flujos)

        print("=" * 72)
        print("RESUMEN DEL AGENTE ATACANTE (RL) · NextGen AML")
        print("=" * 72)
        modo = "ALEATORIA" if sb.config.get("SEMILLA") is None else "FIJA (reproducible)"
        print(f"Semilla (compartida con el Sandbox): {self.semilla}  [{modo}]")
        print("-" * 72)
        print("ACTIVIDAD GENERADA (red definitiva, política congelada)")
        print(f"  Transacciones totales    : {n_tx}")
        print("-" * 72)
        print("DOS MÉTRICAS DISTINTAS (se reportan por separado, Cambio 3):")
        print(f"  (a) FLUJOS: complejos {n_complejos} ({pct_flujos_complejos:.1f} %) | "
              f"sencillos {n_simples} ({100-pct_flujos_complejos:.1f} %)")
        print(f"  (b) TRANSACCIONES ilícitas: {n_ilic} ({pct_tx:.1f} %)  <-- MÉTRICA VINCULANTE")
        print("  La inmensa mayoría de la actividad es lícita; los esquemas de blanqueo")
        print("  (flujos complejos) son una minoría. NO se fuerza un '80/20' de flujos: como")
        print("  cada flujo complejo aporta 3-5 operaciones, mantener lo ilícito por")
        print(f"  TRANSACCIÓN en el rango realista 5-12 % implica pocos flujos complejos.")
        print(f"  (CALIBRACION_FLUJO_COMPLEJO = {self.cfg['CALIBRACION_FLUJO_COMPLEJO']})")
        print("-" * 72)
        # VOLUMEN DE DINERO (por VALOR), con desglose lícito/ilícito y la cifra
        # de blanqueo REALISTA (inyectado, sin doble conteo multi-hop).
        vol_total = float(df["importe"].sum()) if n_tx else 0.0
        vol_ilic = float(df.loc[df["es_ilicito"], "importe"].sum()) if n_ilic else 0.0
        vol_lic = vol_total - vol_ilic
        print("VOLUMEN DE DINERO MOVIDO (3 meses, por VALOR)")
        print(f"  Total movido             : {vol_total:,.0f} €")
        print(f"    - lícito               : {vol_lic:,.0f} € ({100*vol_lic/max(1,vol_total):.1f} %)")
        print(f"    - ilícito (recirculado): {vol_ilic:,.0f} € ({100*vol_ilic/max(1,vol_total):.1f} %)")
        print(f"  BLANQUEADO REAL (inyectado, sin doble conteo): {self.importe_inyectado_total:,.0f} € "
              f"({100*self.importe_inyectado_total/max(1,vol_total):.1f} % del total)")
        print(f"    (la suma de TODAS las aristas ilícitas, {self.importe_blanqueado_total:,.0f} €, "
              f"infla x{self.importe_blanqueado_total/max(1,self.importe_inyectado_total):.1f} por")
        print("     contar el mismo dinero en cada salto multi-hop; la cifra realista es la inyectada.)")
        if n_complejos:
            print(f"  Blanqueado medio por esquema : {self.importe_inyectado_total/n_complejos:,.0f} €")
        print("-" * 72)
        print("APRENDIZAJE POR REFUERZO (fase de ENTRENAMIENTO previa)")
        if self.df_entrenamiento is not None and len(self.df_entrenamiento):
            dfe = self.df_entrenamiento
            print(f"  Episodios de entrenamiento     : {len(dfe)}")
            print(f"  Recompensa total entrenamiento : {self._recompensa_entrenamiento:+.1f}")
            print(f"  Evasión media (sobre el proxy) : {100*(1-dfe['detectado'].mean()):.1f} %")
        else:
            print("  (Sin entrenamiento: política uniforme.)")
        print("  Política APRENDIDA (converge) vs política de GENERACIÓN (Boltzmann, diversa):")
        orden = np.argsort(-self.politica_generacion)
        for i in orden:
            marca = "  <-- preferida" if i == orden[0] else ""
            print(f"    {TIPOLOGIAS[i]:<24}: aprendida {self.politica[i]:.3f} | "
                  f"generación {self.politica_generacion[i]:.3f}{marca}")
        # Diversidad REAL de tipologías en la red generada (clave para el Script 3).
        if n_ilic:
            mix = df.loc[df["es_ilicito"]].groupby("tipologia")["id_esquema"].nunique()
            print("  Tipologías presentes en la red (nº de esquemas) -> diversidad para el defensor:")
            for t in TIPOLOGIAS:
                print(f"    {t:<24}: {int(mix.get(t, 0))}")
        # Detección del proxy sobre la red generada (informativo, no aprende aquí).
        if self.df_recompensas is not None and len(self.df_recompensas):
            dr = self.df_recompensas
            print(f"  (Informativo) detección del proxy en la red generada: "
                  f"{100*dr['detectado'].mean():.0f} % de los flujos complejos.")
        print("-" * 72)
        inter = list(sb._interacciones_cliente.values())
        print(f"INTERACCIONES POR CLIENTE  : mín {min(inter)} / media {np.mean(inter):.1f} / máx {max(inter)}")
        if n_tx:
            print(f"RANGO TEMPORAL             : {df['timestamp'].min()} -> {df['timestamp'].max()}")
        print("=" * 72)
        print("(El Script 3 — agente defensor con GNNs/Transformers — se conectará después.)")
        print()

    # =========================================================================
    # 3.6) VISUALIZACIÓN DEL APRENDIZAJE (Matplotlib)
    # =========================================================================
    def visualizar_aprendizaje(self):
        """Curva de aprendizaje de la FASE DE ENTRENAMIENTO (Cambio 2), basada en
        df_entrenamiento (miles de episodios -> converge claramente):
          (1) recompensa acumulada por episodio (incluye magnitud) + tasa de
              evasión (media móvil), y
          (2) evolución de la probabilidad de cada tipología en la política."""
        if self.df_entrenamiento is None or len(self.df_entrenamiento) == 0:
            print("[AVISO] No hay entrenamiento registrado; llama antes a entrenar().")
            return
        df = self.df_entrenamiento
        hist = np.array(self.historial_politica)  # (episodios+1, 5)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # (1) Recompensa acumulada + media móvil de "evasión".
        ax1.plot(df["episodio"], df["recompensa_acumulada"], color="#19d3ff", lw=2,
                 label="Recompensa acumulada")
        evade = (df["recompensa"] > 0).astype(float)
        if len(evade) >= 10:
            mm = evade.rolling(max(20, len(evade) // 30), min_periods=1).mean()
            ax1b = ax1.twinx()
            ax1b.plot(df["episodio"], mm, color="#ff8c1a", lw=1.5, alpha=0.85,
                      label="Tasa de evasión (media móvil)")
            ax1b.set_ylabel("Tasa de evasión", color="#ff8c1a")
            ax1b.set_ylim(0, 1)
        ax1.axhline(0, color="gray", lw=0.6, ls="--")
        ax1.set_title("Entrenamiento: recompensa acumulada (con magnitud del importe)")
        ax1.set_xlabel("Episodio de entrenamiento")
        ax1.set_ylabel("Recompensa acumulada", color="#19d3ff")
        ax1.legend(loc="upper left", fontsize=8)

        # (2) Evolución de la política (probabilidad por tipología) -> converge.
        colores = {"pitufeo": "#ff2b6e", "flujo_circular": "#19d3ff",
                   "abanico_dispersion": "#ffd24c", "concentracion": "#7CFC58",
                   "capas_intermediacion": "#b15cff"}
        for i, t in enumerate(TIPOLOGIAS):
            ax2.plot(range(hist.shape[0]), hist[:, i], lw=2, color=colores[t], label=t)
        ax2.set_title("Convergencia de la política (probabilidad por tipología)")
        ax2.set_xlabel("Episodio de entrenamiento")
        ax2.set_ylabel("Probabilidad")
        ax2.set_ylim(0, 1)
        ax2.legend(loc="upper right", fontsize=8)

        plt.suptitle("NextGen AML — Agente atacante: aprende por prueba y error "
                     "(entrena hasta converger, luego genera)",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.show()

    # =========================================================================
    # 3.7) ANIMACIÓN 3D INCREMENTAL (PASO 2: "Agente atacante")
    # =========================================================================
    def visualizar_animacion_atacante(self, exportar_html=True,
                                      ruta_html="/content/grafo_3d_atacante.html",
                                      max_aristas_anim=None, n_frames=None):
        """
        Genera un HTML 3D interactivo que ANIMA la aparición progresiva de las
        transacciones sobre el tablero base (Paso 2 de la defensa), con la MISMA
        estética y convenciones del Script 1: NextGen Bank central, capas, aristas
        CURVAS (arcos Bézier reutilizando sandbox._arco_bezier), COLOR por SENTIDO,
        ILÍCITAS con PUNTOS BLANCOS, hover por arista y por nodo, fondo futurista,
        ejes ocultos, rotación/zoom.

        La revelación se DOSIFICA por LOTES temporales (n_frames fotogramas a lo
        largo de la ventana de 90 días) para no saturar el navegador. Las personas
        asociadas aparecen al activarse (cuando participan en una transacción).
        Por rendimiento, la VISUALIZACIÓN submuestrea las aristas (priorizando las
        ilícitas); los DataFrames conservan el 100 % de los datos.

        El botón "▶ Agente atacante" lanza la animación. (Estructura preparada para
        que el Script 3 añada un tercer botón "Agente defensor" sin rehacer nada.)
        """
        sb = self.sandbox
        cfg_sb = sb.config
        cfg_at = self.cfg
        if max_aristas_anim is None:
            max_aristas_anim = cfg_at["MAX_ARISTAS_ANIM"]
        if n_frames is None:
            n_frames = cfg_at["N_FRAMES_ANIM"]

        df = sb.df_transacciones
        if df is None or df.empty:
            print("[AVISO] No hay transacciones; genera la actividad antes de animar.")
            return None
        pos = sb._layout_por_capas(dim=3)

        # --- Submuestreo SOLO para la animación (prioriza ilícitas) ----------
        df = df.sort_values("timestamp").reset_index(drop=True)
        idx_ilic = df.index[df["es_ilicito"]].tolist()
        idx_lic = df.index[~df["es_ilicito"]].tolist()
        if len(df) > max_aristas_anim:
            random.shuffle(idx_lic)
            idx_lic = idx_lic[:max(0, max_aristas_anim - len(idx_ilic))]
            print(f"[INFO] Animación: se dibujan {len(idx_ilic)} ilícitas + {len(idx_lic)} "
                  f"lícitas (de {len(df)} totales). Los DataFrames conservan el 100 %.")
        sel = df.loc[sorted(set(idx_ilic + idx_lic))].sort_values("timestamp").reset_index(drop=True)

        # --- Asignación de cada arista a un LOTE temporal --------------------
        t0 = sel["timestamp"].min()
        t1 = sel["timestamp"].max()
        span = (t1 - t0).total_seconds() or 1.0
        def _lote(ts):
            frac = (ts - t0).total_seconds() / span
            return min(n_frames - 1, int(frac * n_frames))

        # Precálculo de arcos / hover / metadatos por arista (reutiliza Script 1).
        res = cfg_sb["ARCO_RESOLUCION"]
        precalc = []  # (lote, sentido, es_ilicito, arco(np), mid, hovertext, personas_endpoint)
        for _, row in sel.iterrows():
            o, d = row["origen"], row["destino"]
            if o not in pos or d not in pos:
                continue
            arco = sb._arco_bezier(np.array(pos[o], float), np.array(pos[d], float),
                                   res, semilla_local=hash(row["id_transaccion"]))
            mid = arco[len(arco) // 2]
            pers = [n for n in (o, d) if sb._clase_nodo(n) == "persona"]
            precalc.append({
                "lote": _lote(row["timestamp"]),
                "sentido": row["sentido"] if row["sentido"] in ("enviada", "recibida") else "enviada",
                "ilic": bool(row["es_ilicito"]),
                # 'inyección' = arista ilícita cuyo origen es un cliente (dinero que
                # el blanqueador saca hacia el esquema): la cifra REAL blanqueada,
                # sin doble conteo de la recirculación multi-hop.
                "inyeccion": bool(row["es_ilicito"]) and sb._clase_nodo(o) == "cliente",
                "importe": float(row["importe"]),
                "arco": arco, "mid": mid,
                "hover": sb._hover_arista(row), "personas": pers,
            })

        # Lote en el que aparece cada persona (su primera arista).
        lote_persona = {}
        for p in precalc:
            for per in p["personas"]:
                lote_persona[per] = min(lote_persona.get(per, n_frames), p["lote"])

        # --- Construcción de los fotogramas (acumulativos) -------------------
        def _acumular(hasta_lote):
            """Devuelve las arrays de las 5 trazas dinámicas acumuladas hasta el lote."""
            ex, ey, ez = [], [], []     # líneas "enviada"
            rx, ry, rz = [], [], []     # líneas "recibida"
            wx, wy, wz = [], [], []     # puntos blancos (ilícitas)
            hx, hy, hz, ht = [], [], [], []  # hover por arista
            for p in precalc:
                if p["lote"] > hasta_lote:
                    continue
                xs, ys, zs = p["arco"][:, 0], p["arco"][:, 1], p["arco"][:, 2]
                if p["sentido"] == "enviada":
                    ex += list(xs) + [None]; ey += list(ys) + [None]; ez += list(zs) + [None]
                else:
                    rx += list(xs) + [None]; ry += list(ys) + [None]; rz += list(zs) + [None]
                if p["ilic"]:
                    for k in range(0, len(xs), 2):
                        wx.append(xs[k]); wy.append(ys[k]); wz.append(zs[k])
                hx.append(p["mid"][0]); hy.append(p["mid"][1]); hz.append(p["mid"][2]); ht.append(p["hover"])
            # Personas activas hasta este lote.
            pers = [per for per, lo in lote_persona.items() if lo <= hasta_lote]
            px = [pos[n][0] for n in pers]; py = [pos[n][1] for n in pers]; pz = [pos[n][2] for n in pers]
            phov = [sb._hover_persona(n) for n in pers]
            # Enlaces "cuenta": persona -> su entidad (se revelan con la persona).
            alx, aly, alz = sb._lineas_persona_entidad(pos, personas=pers)
            return ((ex, ey, ez), (rx, ry, rz), (wx, wy, wz), (hx, hy, hz, ht),
                    (px, py, pz, phov), (alx, aly, alz))

        def _trazas_dinamicas(hasta_lote):
            env, rec, wd, hov, per, acc = _acumular(hasta_lote)
            return [
                go.Scatter3d(x=env[0], y=env[1], z=env[2], mode="lines",
                             line=dict(color=cfg_sb["COLOR_ENVIADA"], width=2), opacity=0.45,
                             hoverinfo="none", name="Operación enviada", showlegend=True),
                go.Scatter3d(x=rec[0], y=rec[1], z=rec[2], mode="lines",
                             line=dict(color=cfg_sb["COLOR_RECIBIDA"], width=2), opacity=0.45,
                             hoverinfo="none", name="Operación recibida", showlegend=True),
                go.Scatter3d(x=wd[0], y=wd[1], z=wd[2], mode="markers",
                             marker=dict(size=1.6, color=cfg_sb["COLOR_PUNTOS_ILICITO"]), opacity=0.9,
                             hoverinfo="none", name="Operación ilícita (puntos blancos)", showlegend=True),
                go.Scatter3d(x=hov[0], y=hov[1], z=hov[2], mode="markers",
                             marker=dict(size=4, color="rgba(255,255,255,0.01)"),
                             hovertext=hov[3], hoverinfo="text", showlegend=False, name="(info arista)"),
                go.Scatter3d(x=per[0], y=per[1], z=per[2], mode="markers",
                             marker=dict(size=3, color="#5fd0c0", opacity=0.95, line=dict(width=0)),
                             hovertext=per[3], hoverinfo="text", name="Persona asociada", showlegend=True),
                go.Scatter3d(x=acc[0], y=acc[1], z=acc[2], mode="lines",
                             line=dict(color="rgba(95,208,192,0.16)", width=1), hoverinfo="none",
                             name="Cuenta de persona (→ entidad)", showlegend=True),
            ]

        # --- AÑADIDO VISUAL: anotaciones de dinero (dinámica) y resumen RL ----
        # (1) Dinero BLANQUEADO (inyectado) ACUMULADO por lote -> crece por frame.
        #     Usa la cifra REALISTA (aristas ilícitas con origen=cliente), sin el
        #     doble conteo de la recirculación multi-hop.
        blanqueado_cum = []
        for k in range(n_frames):
            blanqueado_cum.append(sum(p["importe"] for p in precalc
                                      if p["inyeccion"] and p["lote"] <= k))

        def _M(v):  # formato compacto en millones
            return f"{v/1e6:.2f} M€" if abs(v) >= 1e6 else f"{v:,.0f} €"

        def _ann_blanqueado(valor):
            return dict(xref="paper", yref="paper", x=0.99, y=0.99, xanchor="right",
                        yanchor="top", showarrow=False, align="right",
                        text=("<b>Dinero blanqueado acumulado</b><br>"
                              f"{valor:,.0f} €  ({_M(valor)})"),
                        font=dict(color="#ff4fd8", size=14),
                        bgcolor="rgba(10,10,22,0.72)", bordercolor="rgba(255,79,216,0.55)",
                        borderwidth=1, borderpad=6)

        # (2) Panel ESTÁTICO: desglose de VOLUMEN (total/lícito/ilícito) + RL.
        #     El volumen se calcula sobre el 100 % de los datos (sb.df_transacciones).
        df_full = sb.df_transacciones
        vol_total = float(df_full["importe"].sum())
        vol_ilic = float(df_full.loc[df_full["es_ilicito"], "importe"].sum())
        vol_lic = vol_total - vol_ilic
        inyectado = float(self.importe_inyectado_total)
        if self.df_entrenamiento is not None and len(self.df_entrenamiento):
            evas_pct = 100 * (1 - self.df_entrenamiento["detectado"].mean())
        elif self.df_recompensas is not None and len(self.df_recompensas):
            evas_pct = 100 * (1 - self.df_recompensas["detectado"].mean())
        else:
            evas_pct = 0.0
        pref = TIPOLOGIAS[int(np.argmax(self.politica_generacion))]
        panel_rl = dict(xref="paper", yref="paper", x=0.99, y=0.84, xanchor="right",
                        yanchor="top", showarrow=False, align="right",
                        text=("<b>Volumen movido (3 meses)</b><br>"
                              f"Total: {_M(vol_total)}<br>"
                              f"Lícito: {_M(vol_lic)} ({100*vol_lic/max(1,vol_total):.0f} %)<br>"
                              f"Ilícito (recirculado): {_M(vol_ilic)} ({100*vol_ilic/max(1,vol_total):.0f} %)<br>"
                              f"Blanqueado real: {_M(inyectado)}<br>"
                              "──────────<br>"
                              "<b>Aprendizaje (RL)</b><br>"
                              f"Tipología preferida: {pref}<br>"
                              f"Evasión aprendida: {evas_pct:.0f} %"),
                        font=dict(color="#e6e6ff", size=11),
                        bgcolor="rgba(10,10,22,0.72)", bordercolor="rgba(120,150,220,0.45)",
                        borderwidth=1, borderpad=6)

        # --- Figura base = primer fotograma + capa de nodos estáticos --------
        fig = go.Figure(data=_trazas_dinamicas(0))   # trazas dinámicas: índices 0..4
        self._añadir_nodos_estaticos(fig, pos)        # banco + clientes + entidades (índices 5+)

        # Fotogramas (acumulativos); cada uno actualiza las trazas 0..4 y su layout
        # (anotación de importe blanqueado del lote + panel RL estático constante).
        frames = []
        for k in range(n_frames):
            frames.append(go.Frame(
                name=str(k), data=_trazas_dinamicas(k), traces=[0, 1, 2, 3, 4, 5],
                layout=go.Layout(annotations=[_ann_blanqueado(blanqueado_cum[k]), panel_rl])))
        fig.frames = frames

        # --- Controles: botón "Agente atacante" (Play) + Pausa + slider ------
        boton_play = dict(
            type="buttons", showactive=False, x=0.02, y=0.04, xanchor="left", yanchor="bottom",
            bgcolor="#19d3ff", font=dict(color="#05010f", size=12),
            buttons=[
                dict(label="▶ Agente atacante", method="animate",
                     args=[None, dict(frame=dict(duration=420, redraw=True),
                                      fromcurrent=True, transition=dict(duration=0))]),
                dict(label="⏸ Pausa", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
            ])
        # ESTRUCTURA PREPARADA PARA EL SCRIPT 3: aquí se podrá añadir, en otra
        # barra de botones, el botón "Agente defensor" que muestre las detecciones.
        slider = dict(active=0, x=0.12, len=0.8, pad=dict(t=20),
                      currentvalue=dict(prefix="Lote temporal: ", font=dict(color="#e6e6ff")),
                      steps=[dict(method="animate", label=str(k),
                                  args=[[str(k)], dict(mode="immediate",
                                                       frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))])
                             for k in range(n_frames)])

        eje = dict(visible=False, showgrid=False, showbackground=False,
                   zeroline=False, showticklabels=False, title="")
        fig.update_layout(
            title=dict(text="NextGen AML — PASO 2 · Agente atacante: aparición de transacciones",
                       font=dict(color="#e6e6ff", size=18), x=0.5, xanchor="center"),
            paper_bgcolor="#05010f",
            scene=dict(bgcolor="#05010f", xaxis=eje, yaxis=eje, zaxis=eje, aspectmode="data"),
            legend=dict(font=dict(color="#e6e6ff", size=11), bgcolor="rgba(10,10,22,0.65)",
                        bordercolor="rgba(120,150,220,0.4)", borderwidth=1, x=0.01, y=0.99),
            margin=dict(l=0, r=0, t=52, b=0), showlegend=True,
            annotations=[_ann_blanqueado(blanqueado_cum[0]), panel_rl],
            updatemenus=[boton_play], sliders=[slider])

        # --- Mostrar + exportar HTML autónomo --------------------------------
        try:
            fig.show()
        except Exception as e:
            print(f"[AVISO] No se pudo mostrar la animación 3D en línea: {e}")
        if exportar_html:
            try:
                fig.write_html(ruta_html, include_plotlyjs=True, full_html=True)
                print(f"[OK] Animación 3D exportada a HTML autónomo: {ruta_html}")
                print("     (NOTA: en Colab '/content/' es efímero; se borra al cerrar la sesión.)")
            except Exception as e:
                print(f"[AVISO] No se pudo exportar el HTML de la animación: {e}")
            try:
                from google.colab import files  # type: ignore
                files.download(ruta_html)
            except Exception:
                pass
        return fig

    def _añadir_nodos_estaticos(self, fig, pos):
        """Capa de nodos estáticos (NextGen Bank + clientes + entidades) con la
        MISMA estética del Script 1. Las personas NO se incluyen aquí porque se
        revelan progresivamente en la animación (traza dinámica)."""
        sb = self.sandbox

        def coords(nodos):
            return ([pos[n][0] for n in nodos if n in pos],
                    [pos[n][1] for n in nodos if n in pos],
                    [pos[n][2] for n in nodos if n in pos])

        def glow(nodos, color, size):
            x, y, z = coords(nodos)
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers",
                marker=dict(size=size, color=color, opacity=0.16, line=dict(width=0)),
                hoverinfo="none", showlegend=False))

        def nodos_traza(nodos, color, size, symbol, nombre, textos, hovers):
            x, y, z = coords(nodos)
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers+text", name=nombre, showlegend=True,
                text=textos, textposition="top center", textfont=dict(color="#e6e6ff", size=8),
                marker=dict(size=size, color=color, symbol=symbol, opacity=0.95,
                            line=dict(color="#e6e6ff", width=0.6)),
                hovertext=hovers, hoverinfo="text"))

        cli_lic = [c for c in sb.ids_clientes if not sb.grafo.nodes[c]["es_ilicito"]]
        cli_ilic = [c for c in sb.ids_clientes if sb.grafo.nodes[c]["es_ilicito"]]
        glow(cli_lic, "#3b82f6", 10); glow(cli_ilic, "#ff2b4e", 14)
        nodos_traza(cli_lic, "#3b82f6", 4.5, "circle", "Cliente legítimo",
                    cli_lic, [sb._hover_cliente(c) for c in cli_lic])
        nodos_traza(cli_ilic, "#ff2b4e", 6.5, "circle", "Cliente implicado (mula)",
                    cli_ilic, [sb._hover_cliente(c) for c in cli_ilic])

        estilos = {"banco": ("#ffd24c", "diamond", "Entidad: banco"),
                   "exchange_cripto": ("#ff8c1a", "diamond", "Entidad: exchange"),
                   "app_inversion": ("#7CFC58", "square", "Entidad: app inversión"),
                   "wallet": ("#b15cff", "square", "Entidad: wallet")}
        for tipo, (color, symbol, nombre) in estilos.items():
            nodos = sb.entidades_por_tipo.get(tipo, [])
            if not nodos:
                continue
            glow(nodos, color, 12)
            nodos_traza(nodos, color, 7, symbol, nombre,
                        [sb.entidades[n]["nombre"] for n in nodos],
                        [sb._hover_entidad(n) for n in nodos])

        glow(["NEXTGEN_BANK"], "#fff2b0", 26)
        nodos_traza(["NEXTGEN_BANK"], "#fff2b0", 16, "diamond", "NextGen Bank",
                    ["NextGen Bank"], [sb._hover_banco()])


# ==============================================================================
# 4) BLOQUE DE DEMOSTRACIÓN
# ==============================================================================
# Ejecuta el Script 1 ANTES (importado o pegado en una celda anterior). Aquí:
#   1) se construye el escenario base con el Sandbox;
#   2) el atacante genera TODA la actividad con aprendizaje (RL);
#   3) se imprime el resumen y se grafican el aprendizaje y la animación 3D.
if __name__ == "__main__":
    if "FinancialSandbox" not in globals():
        raise ImportError(
            "No se encuentra FinancialSandbox. Ejecuta primero el Script 1 "
            "(financial_sandbox.py) en el mismo entorno/celda anterior.")

    # 1) ESCENARIO BASE (Script 1). SEMILLA en CONFIG: None = aleatorio; int = reproducible.
    sandbox = FinancialSandbox(CONFIG)
    sandbox.construir_escenario()

    # 2) AGENTE ATACANTE.
    atacante = AgenteAtacante(sandbox, CONFIG_ATACANTE)

    # 2a) FASE 1 — ENTRENAMIENTO: la política aprende en un sandbox temporal hasta
    #     converger (no toca el sandbox real). En el proyecto, esta política es la
    #     "estrategia" que el atacante ha aprendido.
    atacante.entrenar()

    # 2b) FASE 2 — GENERACIÓN: genera la red definitiva con la política CONGELADA.
    atacante.generar_actividad()

    # 3) Resumen (reporta ambas métricas) + DataFrames.
    atacante.resumen()
    print(">>> df_entrenamiento (últimos episodios):")
    if atacante.df_entrenamiento is not None and len(atacante.df_entrenamiento):
        cols = ["episodio", "tipologia", "detectado", "importe_blanqueado",
                "recompensa", "recompensa_acumulada"]
        print(atacante.df_entrenamiento[cols].tail(8).to_string(index=False))
    print()

    # 4) Gráfica del aprendizaje (curva de entrenamiento que converge).
    atacante.visualizar_aprendizaje()

    # 5) Animación 3D incremental (Paso 2) con leyenda de importe blanqueado
    #    (dinámica) y panel del aprendizaje (estático), exportada a HTML autónomo.
    atacante.visualizar_animacion_atacante(
        exportar_html=True, ruta_html="/content/grafo_3d_atacante.html")

    # NOTA: el Script 3 (agente defensor, GNNs/Transformers) se conectará después
    # y añadirá el tercer botón ("Agente defensor") con las detecciones (Paso 3).


# ==============================================================================
# 5) NOTA DE INTEGRACIÓN
# ==============================================================================
# - Este Script 2 NO modifica el Script 1: reutiliza FinancialSandbox y sus
#   métodos (_flujo_sencillo, inyectar_*, _backbone_*, _arco_bezier, _hover_*,
#   _layout_por_capas) sin cambiar parámetros ni el esquema de datos.
# - DOS FASES (Cambio 2): entrenar() aprende la política (self.politica sobre las
#   5 tipologías) en un SANDBOX TEMPORAL independiente, por prueba y error con la
#   señal del DEFENSOR PROXY y la RECOMPENSA CON MAGNITUD (Cambio 1); luego
#   generar_actividad() genera la red definitiva con la política CONGELADA.
#   Reproducibilidad: se guardan/restauran los RNG globales alrededor del
#   entrenamiento (random.getstate/np.random.get_state ... setstate/set_state).
#   Registro público: self.df_entrenamiento, self.historial_politica (curva que
#   converge), self.df_recompensas (informativo de la red generada).
# - DIVERSIDAD: la política APRENDIDA (self.politica) converge a la mejor
#   tipología, pero para GENERAR se usa self.politica_generacion = softmax(Q/T)
#   (Boltzmann sobre los valores aprendidos Q, T=TEMPERATURA_GENERACION), de modo
#   que aparecen las 5 tipologías (dataset variado para el defensor) manteniendo
#   la preferida como dominante. No altera el entrenamiento.
# - DINERO: self.importe_inyectado_total = blanqueo REAL (sin doble conteo
#   multi-hop = aristas ilícitas con origen=cliente); self.importe_blanqueado_total
#   = suma de todas las aristas ilícitas (recirculación incluida). El resumen y el
#   HTML muestran el volumen total, su desglose lícito/ilícito y el blanqueo real.
# - PROPORCIONES (Cambio 3): se reportan POR SEPARADO la fracción de FLUJOS
#   complejos y la de TRANSACCIONES ilícitas; la VINCULANTE (realista) es la de
#   transacciones, calibrada al 5-12 % con CALIBRACION_FLUJO_COMPLEJO (override del
#   atacante; NO toca el Sandbox). No se afirma ningún "80/20" de flujos.
# - Salida de datos: la actividad queda en sandbox.grafo y sandbox.df_transacciones
#   (100 % de los datos); la animación 3D solo submuestrea la VISUALIZACIÓN y añade
#   anotaciones (importe blanqueado acumulado dinámico + panel de aprendizaje).
# - Reproducible con SEMILLA entera en CONFIG (del Script 1); con None cambia.
# - El Script 3 (defensor) consumirá sandbox.df_transacciones / sandbox.grafo y
#   añadirá su botón/animación de detecciones sobre esta misma estética.
#
# PROBADO Y FUNCIONA: ejecutado junto al Script 1 (escenario base -> entrenamiento
# que converge -> generación de la red definitiva con política congelada ->
# resumen con ambas métricas -> gráfica de RL -> animación 3D con leyenda de
# importe blanqueado). Reproducible con semilla fija. Límites/proporciones del
# Sandbox respetados; transacciones ilícitas en el rango 5-12 %.
# ==============================================================================
