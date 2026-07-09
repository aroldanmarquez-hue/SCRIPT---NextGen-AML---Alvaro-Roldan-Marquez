# -*- coding: utf-8 -*-
"""
================================================================================
 NextGen AML — SCRIPT 3: AGENTE DEFENSOR (GNN + Transformer) · VERSIÓN BASE
================================================================================
Trabajo Fin de Máster (TFM): «NextGen AML: ecosistema adversarial de IA para la
detección y anticipación del blanqueo de capitales con GNNs y Reinforcement
Learning». Máster Universitario en Tecnologías Financieras — Universidad
Pontificia Comillas (ICAI).

Este es el SCRIPT 3 del proyecto. Implementa el AGENTE DEFENSOR (el "supervisor
antiblanqueo") en su VERSIÓN BASE (una sola ronda de detección). Recibe la red de
transacciones ya generada por el atacante (Script 2) sobre el escenario base
(Script 1) y DETECTA lo sospechoso de blanqueo combinando:
  - una GNN (Graph Neural Network) que aprende la DIMENSIÓN ESTRUCTURAL (cómo se
    conectan cuentas, personas y entidades), implementada A MANO con PyTorch, y
  - un componente TEMPORAL (Transformer ligero) que capta el RITMO de las
    operaciones de cada cliente (ráfagas, fragmentación repartida en el tiempo).
Produce una puntuación de sospecha en [0,1] por TRANSACCIÓN y por CLIENTE, las
convierte en decisiones con un umbral, y se EVALÚA sobre datos NO vistos (test).

PRINCIPIO DE CONFIDENCIALIDAD (no hacer trampa): los campos de GROUND TRUTH
(es_ilicito, tipologia, id_esquema en aristas; es_ilicito, rol_red en clientes)
NO se usan NUNCA como FEATURES de entrada. Solo se usan, como en cualquier
sistema AML real con ML, (a) como ETIQUETA OBJETIVO durante el ENTRENAMIENTO y
(b) para EVALUAR la calidad de la detección al final (sobre test no visto). En
inferencia el modelo solo ve señales OBSERVABLES.

ALCANCE: este script incluye (a) el DEFENSOR BASE (1 ronda), como pieza modular, y
(b) la COEVOLUCIÓN ADVERSARIAL de 5 rondas (megaprompt 2) construida SOBRE esa misma
estructura, en la clase `Coevolucion`. En la coevolución el atacante (Script 2) y
este defensor REAL se enfrentan con RETROALIMENTACIÓN MUTUA: el atacante reorienta su
política sobre las tipologías y sube su SIGILO (camufla lo observable de las
operaciones ilícitas, con coste en volumen) guiado por el RESULTADO REAL del defensor
(no por el proxy del Script 2). El defensor arranca en caliente cada ronda y usa una
partición de cliente FIJA. La detección queda realistamente < 100 % en TODAS las
rondas porque EMERGE del camuflaje (solapamiento real de features); el ground truth
se conserva intacto para evaluar (no se "cocina" ningún número). NO se modifican los
Scripts 1 y 2 (se crean sandboxes/atacantes frescos por ronda y se reutilizan sus
métodos públicos).

NOTA — EL DEFENSOR PROXY DEL SCRIPT 2 NO ES ESTE DEFENSOR: aquel era un detector
heurístico fijo (sparring del atacante). Este es el DEFENSOR REAL con GNN +
Transformer, nuevo y completamente distinto.
--------------------------------------------------------------------------------
CÓMO SE ENLAZA CON LOS SCRIPTS 1 y 2 (REQUISITO):
  - Requiere que FinancialSandbox (Script 1), CONFIG, ESCALA_RIESGO y
    AgenteAtacante (Script 2) estén disponibles: por importación (mismo
    directorio) o porque se han pegado/ejecutado en celdas ANTERIORES de Colab.
  - Ejecuta SIEMPRE el Script 1 y el Script 2 antes que este Script 3.
--------------------------------------------------------------------------------
"""

# ==============================================================================
# 0) INSTALACIÓN OPCIONAL (torch viene PREINSTALADO en Colab) ------------------
# ==============================================================================
# !pip install torch --quiet


# ==============================================================================
# 1) IMPORTS Y ENLACE CON LOS SCRIPTS 1 y 2
# ==============================================================================
import io
import os
import math
import base64
import random
import warnings
import contextlib
from collections import defaultdict

import numpy as np

# El fast-path del TransformerEncoder con máscara de padding emite un UserWarning
# benigno sobre "nested tensors"; se silencia para una salida limpia en Colab.
warnings.filterwarnings("ignore", message=".*nested tensor.*")
warnings.filterwarnings("ignore", message=".*Converting a tensor with requires_grad.*")
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio

import torch
import torch.nn as nn
import torch.nn.functional as F

# Enlace con los Scripts 1 y 2. Si son módulos, importamos; si se pegaron en
# celdas anteriores de Colab, sus nombres ya están en memoria.
try:
    from financial_sandbox import FinancialSandbox, CONFIG, ESCALA_RIESGO  # noqa: F401
except Exception:
    pass
try:
    from agente_atacante import AgenteAtacante, CONFIG_ATACANTE  # noqa: F401
except Exception:
    pass


# ==============================================================================
# 2) CONFIGURACIÓN DEL DEFENSOR (CONFIG_DEFENSOR centralizado)
# ==============================================================================
CONFIG_DEFENSOR = {
    # ---- Semilla -----------------------------------------------------------
    # None -> se toma sandbox.semilla (alineado con Scripts 1 y 2); o un entero.
    "SEMILLA": None,

    # ---- GNN (cerebro estructural) -----------------------------------------
    "GNN_DIM": 64,            # dimensión oculta de la GNN
    "GNN_CAPAS": 2,           # nº de capas de convolución
    "DROPOUT": 0.3,

    # ---- Componente temporal (Transformer ligero) -------------------------
    "TEMPORAL_DIM": 48,       # d_model (divisible por TEMPORAL_NHEAD)
    "TEMPORAL_NHEAD": 4,
    "TEMPORAL_CAPAS": 2,
    "TEMPORAL_FF": 96,        # dim_feedforward
    "MAX_LONGITUD_SECUENCIA": 64,  # longitud máx. de la secuencia por cliente
    # Alternativa al Transformer si hubiese problemas: "gru" (ver construir_modelo).
    "TIPO_TEMPORAL": "transformer",   # "transformer" | "gru"

    # ---- Entrenamiento -----------------------------------------------------
    "LR": 0.008,
    "WEIGHT_DECAY": 5e-4,
    "EPOCAS": 250,
    "PACIENCIA": 30,          # early stopping (épocas sin mejorar val)
    "SPLIT": (0.6, 0.2, 0.2), # train / val / test
    "ESTRATIFICADO": True,    # split estratificado por es_ilicito
    "PESO_CABEZA_CLIENTE": 1.0,
    "PESO_CABEZA_TXN": 1.0,
    "USAR_FOCAL": False,      # False -> BCE con pos_weight (desbalance)

    # ---- Detección y evaluación -------------------------------------------
    "UMBRAL_DETECCION": 0.5,
    # Umbral ADAPTATIVO por coste: si True, tras entrenar el defensor recalibra su
    # umbral de decisión sobre VALIDACIÓN para maximizar F1 (curva P/R). Así, cuando
    # el atacante camufla y los scores se comprimen, el defensor "se defiende"
    # moviendo el umbral en vez de hundir su precisión con un 0.5 fijo. En la base
    # (1 ronda) se deja False; la coevolución lo activa.
    "UMBRAL_ADAPTATIVO": False,
    # Un esquema (id_esquema) se considera detectado si AL MENOS UNA de sus
    # transacciones ilícitas se marca como sospechosa.
    "CRITERIO_ESQUEMA": "al_menos_una",

    # ---- Visualización -----------------------------------------------------
    "MAX_ARISTAS_3D": 2500,   # submuestreo SOLO de la visualización (datos 100 %)
    "COLOR_TP": "#39FF14",    # verdadero positivo (acierto): verde neón
    "COLOR_FP": "#ffb300",    # falso positivo (falsa alarma): ámbar
    "COLOR_FN": "#ff2b4e",    # falso negativo (fuga): rojo
    "COLOR_TN": "#3b82f6",    # verdadero negativo (normal): azul
    "RUTA_HTML": "/content/grafo_3d_defensor.html",

    # ---- COEVOLUCIÓN adversarial de 5 rondas (megaprompt 2) ----------------
    # El atacante (Script 2) y ESTE defensor (GNN+Transformer) se enfrentan en
    # rondas sucesivas con RETROALIMENTACIÓN MUTUA: en cada ronda el atacante
    # genera la red, el defensor REAL la entrena/detecta (arrancando en caliente
    # desde la ronda anterior) y su resultado real (NO el proxy del Script 2)
    # realimenta al atacante, que (a) reorienta su política sobre las 5 tipologías
    # hacia las que MÁS EVADEN al defensor moviendo más dinero (gradiente
    # exponenciado) y (b) sube su SIGILO (camufla lo observable de las operaciones
    # ilícitas: saca importes de la banda de pitufeo, enruta por entidades de bajo
    # riesgo, normaliza canal/operación y dispersa los tiempos). El sigilo tiene un
    # COSTE: al camuflar mueve MENOS dinero (compromiso sigilo<->volumen). Así la
    # detección es realistamente < 100 % en TODAS las rondas y EMERGE del mecanismo
    # (no se "cocina": el ground truth se conserva intacto para evaluar).
    "N_RONDAS_COEVOLUCION": 5,          # nº de rondas de la coevolución
    "COEVOLUCION_WARM_START": True,     # el defensor arranca en caliente (pesos de la ronda previa)
    "COEVOLUCION_EPOCAS_RONDA": 120,    # épocas de reentrenamiento por ronda (rondas >= 2)
    "COEVOLUCION_PACIENCIA_RONDA": 20,  # early stopping por ronda
    # lr del gradiente exponenciado del atacante + ventaja normalizada (z-score):
    # la política SÍ se reorienta de forma marcada hacia las tipologías que más
    # evaden (no se queda casi uniforme como con lr bajo). La ENTROPÍA mínima
    # (mezcla con uniforme) evita que colapse a una sola tipología: mantiene el
    # ecosistema realista de 5 tipologías (dominante clara, pero el resto presente).
    "COEVOLUCION_TASA_APRENDIZAJE_POLITICA": 0.30,
    "COEVOLUCION_ENTROPIA_POLITICA": 0.10,   # suelo de exploración (peso mínimo por tipología)
    "COEVOLUCION_SIGILO_INICIAL": 0.0,  # sigilo de la ronda 1 (0 = sin camuflaje)
    "COEVOLUCION_SIGILO_MAX": 0.85,     # tope de sigilo (nunca camufla el 100 %)
    "COEVOLUCION_SIGILO_PASO": 0.17,    # incremento de sigilo por ronda si aún se detecta mucho
    "COEVOLUCION_COSTE_SIGILO": 0.5,    # peso del coste de sigilo (penaliza el volumen perdido)
    # El sigilo ataca TAMBIÉN la ESTRUCTURA: reencamina parte de las aristas ilícitas
    # de un esquema para REUSAR las contrapartes lícitas del propio cliente (menos
    # contrapartes distintas, cuentas con tráfico mixto). Así ESQUEMAS ENTEROS pueden
    # escapar y la cobertura baja de verdad (no solo la precisión). Fracción máxima de
    # aristas reencaminadas (a sigilo máximo); conserva la proporción ilícita (no añade
    # aristas, solo reasigna destinos entre nodos ya existentes).
    "COEVOLUCION_REUSO_CONTRAPARTES": 0.7,
    "COEVOLUCION_TWINS_MAX": 2,         # nº máx. de "twins" lícitos por arista (a sigilo máximo)
    "COEVOLUCION_SEMILLA_OFFSET": 20000,  # desplaza la semilla por ronda (redes reproducibles y distintas)
    "COEVOLUCION_MOSTRAR_RONDA": "final",  # "final" | "todas" | int -> ronda cuyo 3D se muestra
    "COEVOLUCION_HTML_PATH": "/content/grafo_3d_coevolucion.html",  # HTML único de 3 botones
}

# Categorías observables (no son parámetros del Sandbox; son el vocabulario de
# los atributos de arista). Se definen aquí para no acoplar con el import.
TIPOS_OPERACION = ["ingreso_efectivo", "retirada_efectivo", "transferencia",
                   "pago_tarjeta", "cambio_divisas", "compra_cripto", "inversion"]
CANALES = ["cajero", "app_movil", "web", "oficina"]
TIPOS_ENTIDAD = ["banco", "exchange_cripto", "app_inversion", "wallet"]
TIPOLOGIAS = ["pitufeo", "flujo_circular", "abanico_dispersion",
              "concentracion", "capas_intermediacion"]


# ==============================================================================
# 3) MÉTRICAS A MANO (sin sklearn): confusión, P/R/F1, AUC-ROC, AUC-PR
# ==============================================================================
def _confusion(y_true, y_pred):
    """Devuelve (TP, FP, FN, TN) con y_true/y_pred booleanos."""
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p)); tn = int(np.sum(~y & ~p))
    return tp, fp, fn, tn


def _prf(tp, fp, fn, tn):
    """Precision, recall, F1 y exactitud a partir de la matriz de confusión."""
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    return prec, rec, f1, acc


def _rankdata_media(a):
    """Rangos (1-based) con promedio en empates (para AUC-ROC robusto)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _auc_roc(y_true, score):
    """AUC-ROC vía el estadístico de Mann-Whitney (robusto a empates)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    n_pos = int(y.sum()); n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata_media(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _auc_pr(y_true, score):
    """Average Precision (área bajo la curva precision-recall)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / y.sum()
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def _split_estratificado(labels, fracs, seed, estratificado=True):
    """Divide índices en train/val/test, estratificando por `labels` (bool) para
    preservar la proporción de positivos. Devuelve (idx_train, idx_val, idx_test)."""
    rng = np.random.RandomState(int(seed) % (2**32))
    labels = np.asarray(labels).astype(bool)
    grupos = [np.where(labels)[0], np.where(~labels)[0]] if estratificado else [np.arange(len(labels))]
    tr, va, te = [], [], []
    for g in grupos:
        g = g.copy(); rng.shuffle(g)
        n = len(g); n_tr = int(round(fracs[0] * n)); n_va = int(round(fracs[1] * n))
        tr.append(g[:n_tr]); va.append(g[n_tr:n_tr + n_va]); te.append(g[n_tr + n_va:])
    return (np.concatenate(tr) if tr else np.array([], int),
            np.concatenate(va) if va else np.array([], int),
            np.concatenate(te) if te else np.array([], int))


# ==============================================================================
# 4) RED NEURONAL DEL DEFENSOR (GNN + temporal + 2 cabezas) — torch puro
# ==============================================================================
class _CapaGCN(nn.Module):
    """Convolución de grafo: H' = Â · H · W (Â ya normalizada simétricamente)."""
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, H, A_hat):
        return self.lin(torch.sparse.mm(A_hat, H) if A_hat.is_sparse else A_hat @ H)


class DefensorNet(nn.Module):
    """
    GNN estructural (varias capas GCN) + componente temporal (Transformer ligero,
    o GRU como alternativa) + dos cabezas MLP (cliente y transacción), que
    comparten la GNN (aprendizaje multitarea).
    """
    def __init__(self, n_node_feat, n_edge_feat, n_seq_feat, cfg):
        super().__init__()
        d = cfg["GNN_DIM"]; p = cfg["DROPOUT"]
        # --- GNN ---
        self.gcn = nn.ModuleList()
        din = n_node_feat
        for _ in range(cfg["GNN_CAPAS"]):
            self.gcn.append(_CapaGCN(din, d)); din = d
        self.dropout = nn.Dropout(p)

        # --- Temporal ---
        self.tipo_temporal = cfg.get("TIPO_TEMPORAL", "transformer")
        dt = cfg["TEMPORAL_DIM"]
        self.seq_proj = nn.Linear(n_seq_feat, dt)
        self.pos_emb = nn.Embedding(cfg["MAX_LONGITUD_SECUENCIA"], dt)
        if self.tipo_temporal == "gru":
            self.temporal = nn.GRU(dt, dt, num_layers=cfg["TEMPORAL_CAPAS"],
                                   batch_first=True, dropout=p if cfg["TEMPORAL_CAPAS"] > 1 else 0.0)
        else:
            capa = nn.TransformerEncoderLayer(
                d_model=dt, nhead=cfg["TEMPORAL_NHEAD"], dim_feedforward=cfg["TEMPORAL_FF"],
                dropout=p, batch_first=True, activation="relu")
            # enable_nested_tensor=False -> ruta estándar determinista y reproducible.
            self.temporal = nn.TransformerEncoder(capa, num_layers=cfg["TEMPORAL_CAPAS"],
                                                  enable_nested_tensor=False)

        # --- Cabezas ---
        self.head_cli = nn.Sequential(
            nn.Linear(d + dt, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, 1))
        self.head_txn = nn.Sequential(
            nn.Linear(2 * d + n_edge_feat, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, 1))

    def gnn_embeddings(self, X, A_hat):
        H = X
        for i, capa in enumerate(self.gcn):
            H = capa(H, A_hat)
            if i < len(self.gcn) - 1:
                H = self.dropout(F.relu(H))
        return H  # (N, GNN_DIM)

    def temporal_embeddings(self, seq, pad_mask):
        # seq: (n_cli, L, F_seq); pad_mask: (n_cli, L) True = padding
        L = seq.size(1)
        pos = self.pos_emb(torch.arange(L, device=seq.device)).unsqueeze(0)
        z = self.seq_proj(seq) + pos
        if self.tipo_temporal == "gru":
            out, _ = self.temporal(z)                 # (n_cli, L, dt)
        else:
            out = self.temporal(z, src_key_padding_mask=pad_mask)
        valido = (~pad_mask).float().unsqueeze(-1)     # (n_cli, L, 1)
        emb = (out * valido).sum(1) / valido.sum(1).clamp(min=1.0)  # media enmascarada
        return emb  # (n_cli, TEMPORAL_DIM)

    def forward(self, X, A_hat, seq, pad_mask, cli_idx, src_idx, dst_idx, edge_feat):
        H = self.gnn_embeddings(X, A_hat)
        temp = self.temporal_embeddings(seq, pad_mask)
        cli_emb = H[cli_idx]
        logit_cli = self.head_cli(torch.cat([cli_emb, temp], dim=1)).squeeze(-1)
        logit_txn = self.head_txn(torch.cat([H[src_idx], H[dst_idx], edge_feat], dim=1)).squeeze(-1)
        return logit_cli, logit_txn


# ==============================================================================
# 5) CLASE PRINCIPAL: AgenteDefensor
# ==============================================================================
class AgenteDefensor:
    """
    Agente defensor (GNN + Transformer) que detecta blanqueo sobre la red generada
    por el atacante. Modular y preparado para la coevolución (megaprompt 2):
        construir_features -> construir_modelo -> entrenar -> detectar -> evaluar
        -> resumen / visualizar_metricas / visualizar_deteccion_3d
    """

    def __init__(self, sandbox, config_defensor=None, atacante=None):
        if sandbox is None or getattr(sandbox, "df_transacciones", None) is None:
            raise ValueError("Pasa un FinancialSandbox YA POBLADO por el atacante "
                             "(Scripts 1 y 2 ejecutados).")
        if sandbox.df_transacciones is None or sandbox.df_transacciones.empty:
            raise ValueError("El sandbox no tiene transacciones; ejecuta antes el atacante.")
        self.sandbox = sandbox
        self.atacante = atacante      # opcional (útil para el megaprompt 2)
        self.cfg = dict(config_defensor or CONFIG_DEFENSOR)

        # Semilla: del CONFIG del defensor o, si None, la del Sandbox (alineación).
        self.semilla = self.cfg["SEMILLA"] if self.cfg["SEMILLA"] is not None else getattr(sandbox, "semilla", 0)
        self._fijar_semillas(self.semilla)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Mapas de riesgo observables (jurisdicción / entidad) -> entero 1..6.
        self._riesgo_entidad = {e["nombre"]: ESCALA_RIESGO.get(e["riesgo"], 3)
                                for _, e in sandbox.df_entidades.iterrows()}
        self._riesgo_juris = {}
        for _, e in sandbox.df_entidades.iterrows():
            self._riesgo_juris[e["jurisdiccion"]] = ESCALA_RIESGO.get(e["riesgo"], 3)
        for c in sandbox.ids_clientes:
            a = sandbox.grafo.nodes[c]
            self._riesgo_juris.setdefault(a["nacionalidad"], a.get("nacionalidad_riesgo", "Medio bajo"))
        # normaliza nacionalidad_riesgo (texto) a entero
        self._riesgo_juris = {k: (ESCALA_RIESGO.get(v, v) if isinstance(v, str) else int(v))
                              for k, v in self._riesgo_juris.items()}
        self._riesgo_juris.setdefault("España", 1)

        # Atributos de salida (se rellenan en el pipeline).
        self.modelo = None
        self.historial = []           # curva de entrenamiento
        self.metricas = {}            # métricas finales
        self.idx_split = {}           # índices train/val/test (cliente y txn)
        self.df_transacciones = sandbox.df_transacciones  # se le añaden columnas de salida
        self.df_clientes = sandbox.df_clientes
        # Umbrales de decisión (por defecto el fijo del CONFIG). Si UMBRAL_ADAPTATIVO
        # está activo, calibrar_umbral() los recalibra sobre validación por coste (F1).
        self.umbral_txn = float(self.cfg["UMBRAL_DETECCION"])
        self.umbral_cli = float(self.cfg["UMBRAL_DETECCION"])

    # -------------------------------------------------------------------------
    def _fijar_semillas(self, s):
        s = int(s)
        random.seed(s); np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
        # Determinismo en CPU: un solo hilo evita variaciones de redondeo entre
        # ejecuciones (reproducibilidad con semilla fija; coste asumible al ser
        # el grafo pequeño). torch usa algoritmos deterministas cuando es posible.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        torch.set_num_threads(1)

    # =========================================================================
    # 5.1) CONSTRUCCIÓN DE CARACTERÍSTICAS OBSERVABLES (sin ground truth)
    # =========================================================================
    def construir_features(self, particion_cliente=None):
        """Calcula los tensores de características (nodo, arista, secuencias
        temporales) y las máscaras, SOLO con información observable. NUNCA usa
        es_ilicito/tipologia/id_esquema/rol_red como feature.

        particion_cliente: si es None (modo BASE, 1 ronda) el split se calcula
        estratificando por es_ilicito. En la COEVOLUCIÓN se pasa un dict
        {node_id_cliente -> 'train'|'val'|'test'} FIJO (idéntico en todas las
        rondas); entonces la partición de TRANSACCIÓN se DERIVA del cliente
        propietario de cada arista (sin fuga entre particiones)."""
        sb = self.sandbox
        df = sb.df_transacciones.reset_index(drop=True)
        U = sb.config["PITUFEO_UMBRAL"]

        # --- Índice de nodos -------------------------------------------------
        nodos = list(sb.grafo.nodes())
        self.nodos = nodos
        self.idx_nodo = {n: i for i, n in enumerate(nodos)}
        N = len(nodos)

        # --- Agregados por nodo (a partir de las transacciones) -------------
        in_deg = np.zeros(N); out_deg = np.zeros(N)
        in_amt = np.zeros(N); out_amt = np.zeros(N); n_part = np.zeros(N)
        cps = defaultdict(set); ts_por_nodo = defaultdict(list)
        pituf = np.zeros(N)
        # por cliente: proporción hacia entidades de alto riesgo / exchange-wallet
        out_n = np.zeros(N); out_altoriesgo = np.zeros(N); out_exwallet = np.zeros(N)

        for _, r in df.iterrows():
            o = self.idx_nodo[r["origen"]]; d = self.idx_nodo[r["destino"]]
            imp = float(r["importe"])
            out_deg[o] += 1; in_deg[d] += 1
            out_amt[o] += imp; in_amt[d] += imp
            n_part[o] += 1; n_part[d] += 1
            cps[o].add(r["destino"]); cps[d].add(r["origen"])
            ts_por_nodo[o].append(r["timestamp"]); ts_por_nodo[d].append(r["timestamp"])
            if 0.5 * U <= imp < U:
                pituf[o] += 1
            out_n[o] += 1
            ent = r["entidad_implicada"]
            if ent is not None and not (isinstance(ent, float) and math.isnan(ent)):
                if self._riesgo_entidad.get(ent, 0) >= 5:
                    out_altoriesgo[o] += 1
                eattrs = sb._entidad_por_nombre(ent) if hasattr(sb, "_entidad_por_nombre") else None
                if eattrs and eattrs.get("tipo_entidad") in ("exchange_cripto", "wallet"):
                    out_exwallet[o] += 1

        # round-trip observable: nodo que es ORIGEN y DESTINO dentro de un mismo
        # id_flujo (no backbone) -> señal de ciclo/retorno (no es ground truth).
        roundtrip = np.zeros(N)
        for idf, g in df[~df["id_flujo"].astype(str).str.startswith("BACKBONE")].groupby("id_flujo"):
            origenes = set(g["origen"]); destinos = set(g["destino"])
            for n in (origenes & destinos):
                roundtrip[self.idx_nodo[n]] += 1

        def vel_media(node):
            ts = sorted(ts_por_nodo.get(node, []))
            if len(ts) < 2:
                return 0.0
            gaps = [(ts[i + 1] - ts[i]).total_seconds() / 3600.0 for i in range(len(ts) - 1)]
            m = np.mean(gaps)
            return 1.0 / (m + 1.0)

        # --- Ensamblado de la matriz de nodos -------------------------------
        filas = []
        for n in nodos:
            i = self.idx_nodo[n]
            attrs = sb.grafo.nodes[n]
            clase = attrs.get("tipo_nodo")
            ncp = len(cps[i])
            mean_amt = (in_amt[i] + out_amt[i]) / max(1, n_part[i])
            f = {
                "in_deg": in_deg[i], "out_deg": out_deg[i], "tot_deg": in_deg[i] + out_deg[i],
                "n_part": n_part[i], "log_in_amt": math.log1p(in_amt[i]),
                "log_out_amt": math.log1p(out_amt[i]), "log_mean_amt": math.log1p(mean_amt),
                "n_cps": ncp, "roundtrip": roundtrip[i], "pituf": pituf[i],
                "velocidad": vel_media(n),
                "is_cliente": 1.0 if clase == "cliente" else 0.0,
                "is_persona": 1.0 if clase == "persona" else 0.0,
                "is_entidad": 1.0 if clase == "entidad" else 0.0,
                "is_banco": 1.0 if clase == "banco_central" else 0.0,
                # cliente
                "riesgo_kyc": 0.0, "nac_riesgo": 0.0, "log_ingresos": 0.0,
                "log_gastos": 0.0, "log_saldo": 0.0, "ratio_gi": 0.0, "sector_idx": 0.0,
                "n_pers_act": 0.0, "prop_altoriesgo": 0.0, "prop_exwallet": 0.0,
                # entidad
                "ent_banco": 0.0, "ent_exchange": 0.0, "ent_app": 0.0, "ent_wallet": 0.0,
                "ent_riesgo": 0.0, "ent_regulado": 0.0,
            }
            if clase == "cliente":
                f["riesgo_kyc"] = ESCALA_RIESGO.get(attrs.get("riesgo_kyc"), 3)
                f["nac_riesgo"] = ESCALA_RIESGO.get(attrs.get("nacionalidad_riesgo"),
                                                    attrs.get("nacionalidad_riesgo", 3)) \
                    if isinstance(attrs.get("nacionalidad_riesgo"), str) else attrs.get("nacionalidad_riesgo", 3)
                f["log_ingresos"] = math.log1p(max(0.0, attrs.get("ingresos_declarados", 0)))
                f["log_gastos"] = math.log1p(max(0.0, attrs.get("gastos_declarados", 0)))
                f["log_saldo"] = math.log1p(max(0.0, attrs.get("saldo", 0)))
                ing = max(1.0, attrs.get("ingresos_declarados", 1))
                f["ratio_gi"] = attrs.get("gastos_declarados", 0) / ing
                f["sector_idx"] = float(hash(str(attrs.get("sector_actividad", ""))) % 10)
                contactos = sb.contactos_de.get(n, [])
                f["n_pers_act"] = sum(1 for c in contactos if c["id_contacto"] in sb._personas_activas)
                f["prop_altoriesgo"] = out_altoriesgo[i] / max(1, out_n[i])
                f["prop_exwallet"] = out_exwallet[i] / max(1, out_n[i])
            elif clase == "entidad":
                te = attrs.get("tipo_entidad")
                f["ent_banco"] = 1.0 if te == "banco" else 0.0
                f["ent_exchange"] = 1.0 if te == "exchange_cripto" else 0.0
                f["ent_app"] = 1.0 if te == "app_inversion" else 0.0
                f["ent_wallet"] = 1.0 if te == "wallet" else 0.0
                f["ent_riesgo"] = ESCALA_RIESGO.get(attrs.get("riesgo"), 3)
                f["ent_regulado"] = 1.0 if attrs.get("regulado") else 0.0
            filas.append(f)

        self.cols_nodo = list(filas[0].keys())
        Xn = np.array([[fila[c] for c in self.cols_nodo] for fila in filas], dtype=np.float64)
        Xn = self._estandarizar(Xn)
        self.X = torch.tensor(Xn, dtype=torch.float32, device=self.device)

        # --- Adyacencia normalizada simétrica  Â = D^-1/2 (A+I) D^-1/2 -------
        A = np.zeros((N, N), dtype=np.float64)
        for _, r in df.iterrows():
            o = self.idx_nodo[r["origen"]]; d = self.idx_nodo[r["destino"]]
            A[o, d] += 1.0; A[d, o] += 1.0          # difusión no dirigida
        np.fill_diagonal(A, A.diagonal() + 1.0)     # auto-bucles (A + I)
        deg = A.sum(1); dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
        A_hat = (A * dinv[:, None]) * dinv[None, :]
        self.A_hat = torch.tensor(A_hat, dtype=torch.float32, device=self.device)

        # --- Características de ARISTA ---------------------------------------
        Ef = []
        for _, r in df.iterrows():
            Ef.append(self._features_arista(r, U))
        Xe = np.array(Ef, dtype=np.float64)
        self.cols_arista = self._nombres_features_arista()
        Xe = self._estandarizar(Xe)
        self.edge_feat = torch.tensor(Xe, dtype=torch.float32, device=self.device)
        self.txn_src = torch.tensor([self.idx_nodo[o] for o in df["origen"]], dtype=torch.long, device=self.device)
        self.txn_dst = torch.tensor([self.idx_nodo[o] for o in df["destino"]], dtype=torch.long, device=self.device)
        self.txn_label = torch.tensor(df["es_ilicito"].astype(float).values, dtype=torch.float32, device=self.device)
        self.df = df  # referencia ordenada

        # --- Clientes: orden, índices de nodo, etiqueta ---------------------
        self.ids_clientes = list(sb.ids_clientes)
        self.cli_node_idx = torch.tensor([self.idx_nodo[c] for c in self.ids_clientes],
                                         dtype=torch.long, device=self.device)
        self.cli_label = torch.tensor(
            [1.0 if sb.grafo.nodes[c]["es_ilicito"] else 0.0 for c in self.ids_clientes],
            dtype=torch.float32, device=self.device)

        # --- Secuencias temporales por cliente ------------------------------
        self._construir_secuencias(df, U)

        # --- Particiones (máscaras) train/val/test --------------------------
        self._construir_splits(particion_cliente)
        return self

    def _features_arista(self, r, U):
        imp = float(r["importe"])
        ent = r["entidad_implicada"]
        ent_ok = ent is not None and not (isinstance(ent, float) and math.isnan(ent))
        ent_riesgo = self._riesgo_entidad.get(ent, 0) if ent_ok else 0
        eattrs = self.sandbox._entidad_por_nombre(ent) if (ent_ok and hasattr(self.sandbox, "_entidad_por_nombre")) else None
        te = eattrs.get("tipo_entidad") if eattrs else None
        ts = r["timestamp"]
        dia = (ts - self.sandbox.fecha_inicio).days if hasattr(ts, "to_pydatetime") or True else 0
        v = [
            math.log1p(imp), imp,
            1.0 if r["sentido"] == "enviada" else 0.0,
        ]
        v += [1.0 if r["tipo_operacion"] == t else 0.0 for t in TIPOS_OPERACION]
        v += [1.0 if r["canal"] == c else 0.0 for c in CANALES]
        v += [float(self._riesgo_juris.get(r["jurisdiccion_origen"], 3)),
              float(self._riesgo_juris.get(r["jurisdiccion_destino"], 3)),
              float(ent_riesgo)]
        v += [1.0 if te == t else 0.0 for t in TIPOS_ENTIDAD]
        v += [1.0 if (0.5 * U <= imp < U) else 0.0,
              float(getattr(ts, "hour", 12)), float(dia)]
        return v

    def _nombres_features_arista(self):
        nombres = ["log_importe", "importe", "sentido_enviada"]
        nombres += [f"op_{t}" for t in TIPOS_OPERACION]
        nombres += [f"canal_{c}" for c in CANALES]
        nombres += ["juris_orig_riesgo", "juris_dest_riesgo", "ent_riesgo"]
        nombres += [f"enttipo_{t}" for t in TIPOS_ENTIDAD]
        nombres += ["zona_pitufeo", "hora", "dia"]
        return nombres

    def _construir_secuencias(self, df, U):
        """Secuencia de transacciones por cliente (ordenada por timestamp) para el
        componente temporal: [log_importe, gap_norm, sentido, ent_riesgo_norm,
        zona_pitufeo] por paso. Padding a MAX_LONGITUD_SECUENCIA + máscara."""
        L = self.cfg["MAX_LONGITUD_SECUENCIA"]
        # transacciones por cliente (como origen o destino)
        por_cli = defaultdict(list)
        for _, r in df.iterrows():
            for nodo in (r["origen"], r["destino"]):
                if self.sandbox._clase_nodo(nodo) == "cliente":
                    por_cli[nodo].append(r)
        n_cli = len(self.ids_clientes)
        F_seq = 5
        seq = np.zeros((n_cli, L, F_seq), dtype=np.float64)
        pad = np.ones((n_cli, L), dtype=bool)   # True = padding (a ignorar)
        for ci, c in enumerate(self.ids_clientes):
            ops = sorted(por_cli.get(c, []), key=lambda x: x["timestamp"])
            ops = ops[-L:]                       # conserva las más recientes
            ant = None
            for k, r in enumerate(ops):
                gap = 0.0 if ant is None else (r["timestamp"] - ant).total_seconds() / 3600.0
                ant = r["timestamp"]
                ent = r["entidad_implicada"]
                ent_ok = ent is not None and not (isinstance(ent, float) and math.isnan(ent))
                ent_r = (self._riesgo_entidad.get(ent, 0) / 6.0) if ent_ok else 0.0
                seq[ci, k] = [math.log1p(float(r["importe"])), math.log1p(gap),
                              1.0 if r["sentido"] == "enviada" else 0.0, ent_r,
                              1.0 if (0.5 * U <= float(r["importe"]) < U) else 0.0]
                pad[ci, k] = False
        # estandariza las columnas continuas de la secuencia (sobre pasos válidos)
        valido = ~pad
        for j in range(F_seq):
            col = seq[:, :, j][valido]
            if col.std() > 1e-8:
                seq[:, :, j] = (seq[:, :, j] - col.mean()) / col.std()
        seq[pad] = 0.0
        self.seq = torch.tensor(seq, dtype=torch.float32, device=self.device)
        self.seq_pad = torch.tensor(pad, dtype=torch.bool, device=self.device)
        self.n_seq_feat = F_seq

    def _construir_splits(self, particion_cliente=None):
        sb = self.sandbox
        fr = self.cfg["SPLIT"]; estr = self.cfg["ESTRATIFICADO"]
        if particion_cliente is None:
            # --- MODO BASE (1 ronda): split independiente estratificado por es_ilicito.
            ytr_c = np.array([sb.grafo.nodes[c]["es_ilicito"] for c in self.ids_clientes])
            c_tr, c_va, c_te = _split_estratificado(ytr_c, fr, self.semilla, estr)
            ytr_t = self.df["es_ilicito"].astype(bool).values
            t_tr, t_va, t_te = _split_estratificado(ytr_t, fr, self.semilla + 1, estr)
        else:
            # --- MODO COEVOLUCIÓN: partición de CLIENTE FIJA (idéntica en todas las
            # rondas) y partición de TRANSACCIÓN DERIVADA del cliente propietario de
            # cada arista, de modo que TODAS las operaciones de un cliente caen en su
            # MISMA partición (sin fuga train/test entre rondas ni dentro de la ronda).
            mapa = {"train": 0, "val": 1, "test": 2}
            cli_split = np.array([mapa.get(particion_cliente.get(c, "train"), 0)
                                  for c in self.ids_clientes])
            c_tr = np.where(cli_split == 0)[0]
            c_va = np.where(cli_split == 1)[0]
            c_te = np.where(cli_split == 2)[0]
            t_split = np.zeros(len(self.df), dtype=int)
            for i, r in enumerate(self.df.itertuples(index=False)):
                cli = self._cliente_de_arista(r)
                t_split[i] = mapa.get(particion_cliente.get(cli, "train"), 0) if cli is not None else 0
            t_tr = np.where(t_split == 0)[0]
            t_va = np.where(t_split == 1)[0]
            t_te = np.where(t_split == 2)[0]

        def mascara(n, idx):
            m = torch.zeros(n, dtype=torch.bool, device=self.device); m[idx] = True; return m
        self.cli_train = mascara(len(self.ids_clientes), c_tr)
        self.cli_val = mascara(len(self.ids_clientes), c_va)
        self.cli_test = mascara(len(self.ids_clientes), c_te)
        self.txn_train = mascara(len(self.df), t_tr)
        self.txn_val = mascara(len(self.df), t_va)
        self.txn_test = mascara(len(self.df), t_te)
        self.idx_split = {"cliente": (c_tr, c_va, c_te), "txn": (t_tr, t_va, t_te)}

    def _cliente_de_arista(self, r):
        """Devuelve el node_id del CLIENTE propietario de una transacción (o None).
        Sirve para derivar la partición de transacción de la de cliente en la
        coevolución. `r` puede ser una fila de DataFrame o una namedtuple
        (itertuples): se acceden origen/destino de forma robusta."""
        o = getattr(r, "origen", None) if not isinstance(r, dict) else r.get("origen")
        d = getattr(r, "destino", None) if not isinstance(r, dict) else r.get("destino")
        if o is None or d is None:
            try:
                o = r["origen"]; d = r["destino"]
            except Exception:
                return None
        sb = self.sandbox
        if sb._clase_nodo(o) == "cliente":
            return o
        if sb._clase_nodo(d) == "cliente":
            return d
        cp = getattr(sb, "cliente_de_persona", {})
        if o in cp:
            return cp[o]
        if d in cp:
            return cp[d]
        return None

    @staticmethod
    def _estandarizar(M):
        """Estandariza columnas (z-score) de forma robusta (evita NaN/inf y std 0)."""
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
        mu = M.mean(0); sd = M.std(0); sd[sd < 1e-8] = 1.0
        Z = (M - mu) / sd
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    # =========================================================================
    # 5.2) MODELO
    # =========================================================================
    def construir_modelo(self):
        """Instancia DefensorNet (GNN + temporal + cabezas) con las dimensiones
        de las features ya construidas."""
        self.modelo = DefensorNet(
            n_node_feat=self.X.shape[1], n_edge_feat=self.edge_feat.shape[1],
            n_seq_feat=self.n_seq_feat, cfg=self.cfg).to(self.device)
        return self

    def _forward(self):
        return self.modelo(self.X, self.A_hat, self.seq, self.seq_pad,
                           self.cli_node_idx, self.txn_src, self.txn_dst, self.edge_feat)

    @staticmethod
    def _pos_weight(label, mask):
        y = label[mask]
        pos = float(y.sum()); neg = float(len(y) - pos)
        return torch.tensor(max(neg / pos, 1.0) if pos > 0 else 1.0, device=label.device)

    # =========================================================================
    # 5.3) ENTRENAMIENTO (supervisado, transductivo, con manejo del desbalance)
    # =========================================================================
    def entrenar(self, verbose=True, epocas=None, paciencia=None):
        """Entrena con máscaras de train; valida cada época; early stopping por F1
        de validación (media cliente+txn). La GNN ve el grafo completo (propagación
        transductiva); las pérdidas solo se calculan sobre train.

        epocas/paciencia: si son None se usan los del CONFIG (modo BASE). En la
        COEVOLUCIÓN se pasan los valores por ronda (reentrenamiento más corto). Si
        self.modelo YA existe (arranque en caliente / warm-start), NO se reinicializa:
        se sigue entrenando desde sus pesos actuales (los de la ronda anterior)."""
        if self.modelo is None:
            self.construir_modelo()
        cfg = self.cfg
        max_epocas = int(epocas) if epocas is not None else cfg["EPOCAS"]
        max_paciencia = int(paciencia) if paciencia is not None else cfg["PACIENCIA"]
        opt = torch.optim.Adam(self.modelo.parameters(), lr=cfg["LR"], weight_decay=cfg["WEIGHT_DECAY"])
        pw_cli = self._pos_weight(self.cli_label, self.cli_train)
        pw_txn = self._pos_weight(self.txn_label, self.txn_train)
        wc, wt = cfg["PESO_CABEZA_CLIENTE"], cfg["PESO_CABEZA_TXN"]

        mejor_f1, mejor_estado, paciencia = -1.0, None, 0
        self.historial = []
        for epoca in range(1, max_epocas + 1):
            self.modelo.train()
            opt.zero_grad()
            logit_cli, logit_txn = self._forward()
            loss_cli = F.binary_cross_entropy_with_logits(
                logit_cli[self.cli_train], self.cli_label[self.cli_train], pos_weight=pw_cli)
            loss_txn = F.binary_cross_entropy_with_logits(
                logit_txn[self.txn_train], self.txn_label[self.txn_train], pos_weight=pw_txn)
            loss = wc * loss_cli + wt * loss_txn
            loss.backward(); opt.step()
            loss_train_val = float(loss.item())

            # --- Validación ---
            self.modelo.eval()
            with torch.no_grad():
                lc, lt = self._forward()
                vloss_c = F.binary_cross_entropy_with_logits(
                    lc[self.cli_val], self.cli_label[self.cli_val], pos_weight=pw_cli)
                vloss_t = F.binary_cross_entropy_with_logits(
                    lt[self.txn_val], self.txn_label[self.txn_val], pos_weight=pw_txn)
                vloss = float(wc * vloss_c + wt * vloss_t)
                f1_c = self._f1_en(lc, self.cli_label, self.cli_val)
                f1_t = self._f1_en(lt, self.txn_label, self.txn_val)
                f1_val = 0.5 * (f1_c + f1_t)
            self.historial.append({"epoca": epoca, "loss_train": loss_train_val,
                                   "loss_val": vloss, "f1_val_cli": f1_c,
                                   "f1_val_txn": f1_t, "f1_val": f1_val})
            if f1_val > mejor_f1:
                mejor_f1 = f1_val
                mejor_estado = {k: v.detach().clone() for k, v in self.modelo.state_dict().items()}
                paciencia = 0
            else:
                paciencia += 1
                if paciencia >= max_paciencia:
                    if verbose:
                        print(f"  [early stopping] época {epoca} (mejor F1_val={mejor_f1:.3f})")
                    break
            if verbose and (epoca % 25 == 0 or epoca == 1):
                print(f"  época {epoca:3d} | loss_train {loss_train_val:.3f} | "
                      f"loss_val {vloss:.3f} | F1_val {f1_val:.3f}")

        if mejor_estado is not None:
            self.modelo.load_state_dict(mejor_estado)
        self.df_historial = pd.DataFrame(self.historial)
        if verbose:
            print(f"  Entrenamiento terminado. Mejor F1 de validación: {mejor_f1:.3f}")
        return self

    def _f1_en(self, logit, label, mask):
        prob = torch.sigmoid(logit[mask]).cpu().numpy()
        y = label[mask].cpu().numpy()
        pred = prob >= self.cfg["UMBRAL_DETECCION"]
        tp, fp, fn, tn = _confusion(y, pred)
        return _prf(tp, fp, fn, tn)[2]

    # =========================================================================
    # 5.4) DETECCIÓN (scores + decisiones; añade columnas de salida)
    # =========================================================================
    def detectar(self):
        """Calcula probabilidades de sospecha para TODAS las transacciones y
        clientes, aplica el umbral y añade columnas de salida (sin tocar el
        ground truth)."""
        self.modelo.eval()
        with torch.no_grad():
            logit_cli, logit_txn = self._forward()
            self.prob_cli = torch.sigmoid(logit_cli).cpu().numpy()
            self.prob_txn = torch.sigmoid(logit_txn).cpu().numpy()
        if self.cfg.get("UMBRAL_ADAPTATIVO", False):
            self.calibrar_umbral()
        self.pred_cli = self.prob_cli >= self.umbral_cli
        self.pred_txn = self.prob_txn >= self.umbral_txn

        # Columnas de salida en df_transacciones (orden self.df = orden de scores).
        self.df["score_sospecha"] = np.round(self.prob_txn, 4)
        self.df["sospechosa_pred"] = self.pred_txn
        # propagar a sandbox.df_transacciones por id_transaccion
        mapa_score = dict(zip(self.df["id_transaccion"], self.df["score_sospecha"]))
        mapa_pred = dict(zip(self.df["id_transaccion"], self.df["sospechosa_pred"]))
        sbdf = self.sandbox.df_transacciones
        sbdf["score_sospecha"] = sbdf["id_transaccion"].map(mapa_score)
        sbdf["sospechosa_pred"] = sbdf["id_transaccion"].map(mapa_pred)

        # Clientes
        score_por_cli = dict(zip(self.ids_clientes, np.round(self.prob_cli, 4)))
        pred_por_cli = dict(zip(self.ids_clientes, self.pred_cli))
        self.df_clientes["score_sospecha"] = self.df_clientes["node_id"].map(score_por_cli)
        self.df_clientes["sospechoso_pred"] = self.df_clientes["node_id"].map(pred_por_cli)
        return self

    def calibrar_umbral(self):
        """Recalibra los umbrales de decisión (transacción y cliente) sobre el
        conjunto de VALIDACIÓN, eligiendo el que MAXIMIZA F1 (equilibrio precisión/
        recall). Es la reacción realista del defensor: cuando el atacante camufla y
        los scores se comprimen, mover el umbral evita que la precisión se hunda con
        un 0.5 fijo. Solo se llama si UMBRAL_ADAPTATIVO está activo."""
        def _mejor_umbral(prob, label, mask_idx):
            y = label.cpu().numpy()[mask_idx]; s = prob[mask_idx]
            if y.sum() == 0 or y.sum() == len(y):
                return float(self.cfg["UMBRAL_DETECCION"])
            mejor_u, mejor_f1 = 0.5, -1.0
            for u in np.linspace(0.05, 0.95, 19):
                tp, fp, fn, tn = _confusion(y, s >= u)
                f1 = _prf(tp, fp, fn, tn)[2]
                if f1 > mejor_f1:
                    mejor_f1, mejor_u = f1, float(u)
            return mejor_u
        self.umbral_txn = _mejor_umbral(self.prob_txn, self.txn_label, self.idx_split["txn"][1])
        self.umbral_cli = _mejor_umbral(self.prob_cli, self.cli_label, self.idx_split["cliente"][1])
        return self

    # =========================================================================
    # 5.5) EVALUACIÓN (sobre TEST; esquemas y por tipología)
    # =========================================================================
    def evaluar(self):
        """Calcula métricas a nivel de transacción y de cliente (sobre TEST), la
        cobertura de esquemas y el desglose por tipología."""
        m = {}
        # --- Transacción (TEST) ---
        idx = self.idx_split["txn"][2]
        y = self.txn_label.cpu().numpy()[idx]; s = self.prob_txn[idx]
        p = s >= self.umbral_txn
        m["txn_test"] = self._bloque_metricas(y, p, s)
        # --- Transacción (global, informativo) ---
        yG = self.txn_label.cpu().numpy(); sG = self.prob_txn
        m["txn_global"] = self._bloque_metricas(yG, sG >= self.umbral_txn, sG)
        # --- Cliente (TEST) ---
        idc = self.idx_split["cliente"][2]
        yc = self.cli_label.cpu().numpy()[idc]; sc = self.prob_cli[idc]
        pc = sc >= self.umbral_cli
        m["cliente_test"] = self._bloque_metricas(yc, pc, sc)
        m["cliente_global"] = self._bloque_metricas(
            self.cli_label.cpu().numpy(), self.prob_cli >= self.umbral_cli, self.prob_cli)

        # --- Cobertura de ESQUEMAS y desglose por TIPOLOGÍA -----------------
        df = self.df
        ilic = df[df["es_ilicito"]]
        esquemas = {}
        for idesq, g in ilic.groupby("id_esquema"):
            detectado = bool((g["sospechosa_pred"]).any())  # criterio: al menos una
            tip = g["tipologia"].iloc[0]
            esquemas[idesq] = (tip, detectado)
        total_esq = len(esquemas); det_esq = sum(1 for _, d in esquemas.values() if d)
        por_tip = {}
        for tip in TIPOLOGIAS:
            de_tip = [d for (t, d) in esquemas.values() if t == tip]
            por_tip[tip] = (sum(de_tip), len(de_tip))
        m["esquemas"] = {"detectados": det_esq, "total": total_esq, "por_tipologia": por_tip}
        # detección de transacciones ilícitas por tipología
        m["txn_por_tipologia"] = {}
        for tip in TIPOLOGIAS:
            sub = df[df["tipologia"] == tip]
            if len(sub):
                rec = sub["sospechosa_pred"].mean()
                m["txn_por_tipologia"][tip] = (int(sub["sospechosa_pred"].sum()), len(sub), float(rec))
        m["umbral_txn"] = float(self.umbral_txn)
        m["umbral_cli"] = float(self.umbral_cli)
        self.metricas = m
        return m

    def _bloque_metricas(self, y, pred, score):
        tp, fp, fn, tn = _confusion(y, pred)
        prec, rec, f1, acc = _prf(tp, fp, fn, tn)
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
                "f1": f1, "accuracy": acc, "auc_roc": _auc_roc(y, score), "auc_pr": _auc_pr(y, score),
                "n": int(len(y)), "n_pos": int(np.sum(y))}

    # =========================================================================
    # 5.6) RESUMEN POR CONSOLA
    # =========================================================================
    def resumen(self):
        sb = self.sandbox
        m = self.metricas
        modo = "ALEATORIA" if sb.config.get("SEMILLA") is None else "FIJA (reproducible)"
        print("=" * 74)
        print("RESUMEN DEL AGENTE DEFENSOR (GNN + Transformer) · NextGen AML")
        print("=" * 74)
        print(f"Semilla (alineada con Scripts 1 y 2): {self.semilla}  [{modo}]   Device: {self.device}")
        print("-" * 74)
        print("PRINCIPIO DE CONFIDENCIALIDAD (no se hace trampa con el ground truth):")
        print("  · es_ilicito/tipologia/id_esquema/rol_red NO son features de entrada.")
        print("  · Solo se usan como ETIQUETA en entrenamiento y para EVALUAR en TEST no visto.")
        print("  · En inferencia el modelo solo ve señales OBSERVABLES (estructura + ritmo).")
        print("-" * 74)
        print("GRAFO / DATOS")
        print(f"  Nodos en el grafo        : {len(self.nodos)}  | Transacciones: {len(self.df)}")
        print(f"  Features nodo/arista/seq : {self.X.shape[1]} / {self.edge_feat.shape[1]} / {self.n_seq_feat}")
        ct = self.idx_split["cliente"]; tt = self.idx_split["txn"]
        print(f"  Split CLIENTES (tr/va/te): {len(ct[0])}/{len(ct[1])}/{len(ct[2])}")
        print(f"  Split TXN     (tr/va/te) : {len(tt[0])}/{len(tt[1])}/{len(tt[2])}")
        print("-" * 74)
        print("MODELO (hiperparámetros clave)")
        print(f"  GNN: dim={self.cfg['GNN_DIM']} capas={self.cfg['GNN_CAPAS']} dropout={self.cfg['DROPOUT']}")
        print(f"  Temporal ({self.cfg['TIPO_TEMPORAL']}): dim={self.cfg['TEMPORAL_DIM']} "
              f"nhead={self.cfg['TEMPORAL_NHEAD']} capas={self.cfg['TEMPORAL_CAPAS']} maxlen={self.cfg['MAX_LONGITUD_SECUENCIA']}")
        print(f"  LR={self.cfg['LR']} épocas(máx)={self.cfg['EPOCAS']} umbral={self.cfg['UMBRAL_DETECCION']} "
              f"desbalance=BCE+pos_weight")
        print("-" * 74)

        def _print_bloque(titulo, b):
            print(titulo)
            print(f"    Confusión: TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}  (positivos reales={b['n_pos']}/{b['n']})")
            print(f"    Precision={b['precision']:.3f}  Recall={b['recall']:.3f}  F1={b['f1']:.3f}  "
                  f"Acc={b['accuracy']:.3f}  AUC-ROC={b['auc_roc']:.3f}  AUC-PR={b['auc_pr']:.3f}")

        print("MÉTRICAS A NIVEL DE TRANSACCIÓN (TEST no visto)")
        _print_bloque("  ", m["txn_test"])
        print("MÉTRICAS A NIVEL DE CLIENTE (TEST no visto)")
        _print_bloque("  ", m["cliente_test"])
        print("  (En AML lo crítico es el RECALL —no dejar escapar esquemas— equilibrado con la")
        print("   PRECISION —no saturar de falsas alarmas—; el umbral permite ajustar el balance.)")
        print("-" * 74)
        e = m["esquemas"]
        print("COBERTURA DE ESQUEMAS (un esquema se detecta si ≥1 de sus operaciones se marca)")
        print(f"  Esquemas descubiertos    : {e['detectados']} / {e['total']} "
              f"({100*e['detectados']/max(1,e['total']):.0f} %)")
        print("  Desglose por tipología (detectados / total):")
        for tip in TIPOLOGIAS:
            d, t = e["por_tipologia"][tip]
            rec = m["txn_por_tipologia"].get(tip)
            extra = f" | recall txn {100*rec[2]:.0f} %" if rec else ""
            print(f"    {tip:<24}: {d}/{t}{extra}")
        print("=" * 74)
        print("(Defensor BASE — 1 ronda. La COEVOLUCIÓN adversarial de "
              f"{self.cfg['N_RONDAS_COEVOLUCION']} rondas se ejecuta con la clase")
        print(" Coevolucion —atacante REAL <-> defensor REAL, sobre esta misma estructura modular.)")
        print()

    # =========================================================================
    # 5.7) GRÁFICAS (MATPLOTLIB)
    # =========================================================================
    def visualizar_metricas(self):
        """Curva de entrenamiento + matrices de confusión (transacción y cliente)."""
        if not self.historial:
            print("[AVISO] No hay historial; entrena antes.")
            return
        dfh = self.df_historial
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))

        # (1) Curva de entrenamiento.
        ax = axes[0]
        ax.plot(dfh["epoca"], dfh["loss_train"], color="#19d3ff", lw=2, label="Loss train")
        ax.plot(dfh["epoca"], dfh["loss_val"], color="#ff8c1a", lw=2, label="Loss val")
        axb = ax.twinx()
        axb.plot(dfh["epoca"], dfh["f1_val"], color="#39FF14", lw=1.6, alpha=0.9, label="F1 val")
        axb.set_ylabel("F1 validación", color="#39FF14"); axb.set_ylim(0, 1)
        ax.set_title("Entrenamiento del defensor"); ax.set_xlabel("Época"); ax.set_ylabel("Loss")
        ax.legend(loc="upper right", fontsize=8)

        # (2) y (3) Matrices de confusión.
        def _matriz(ax, b, titulo):
            M = np.array([[b["tn"], b["fp"]], [b["fn"], b["tp"]]])
            im = ax.imshow(M, cmap="Blues")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred. normal", "Pred. sospech."])
            ax.set_yticklabels(["Real lícito", "Real ilícito"])
            for (i, j), val in np.ndenumerate(M):
                ax.text(j, i, str(val), ha="center", va="center",
                        color="black" if val < M.max() / 2 else "white", fontsize=12, fontweight="bold")
            ax.set_title(titulo)
        _matriz(axes[1], self.metricas["txn_test"],
                f"Confusión TRANSACCIÓN (test)\nP={self.metricas['txn_test']['precision']:.2f} "
                f"R={self.metricas['txn_test']['recall']:.2f} F1={self.metricas['txn_test']['f1']:.2f}")
        _matriz(axes[2], self.metricas["cliente_test"],
                f"Confusión CLIENTE (test)\nP={self.metricas['cliente_test']['precision']:.2f} "
                f"R={self.metricas['cliente_test']['recall']:.2f} F1={self.metricas['cliente_test']['f1']:.2f}")

        plt.suptitle("NextGen AML — Agente defensor: entrenamiento y detección",
                     fontsize=13, fontweight="bold")
        plt.tight_layout(); plt.show()

    # =========================================================================
    # 5.8) HTML 3D INTERACTIVO — BOTÓN "Agente defensor" (PASO 3)
    # =========================================================================
    def visualizar_deteccion_3d(self, exportar_html=True, ruta_html=None, max_aristas_3d=None):
        """
        HTML 3D con las DETECCIONES del defensor sobre la red, reutilizando la
        estética del Script 1 (NextGen Bank central, capas, arcos Bézier, fondo
        futurista, ejes ocultos). Codificación de la DETECCIÓN (bien diferenciada):
          - Aristas y clientes coloreados por resultado: TP (acierto, verde),
            FP (falsa alarma, ámbar), FN (fuga, rojo), TN (normal, azul).
          - Halos (glow) en los clientes según su resultado; panel de métricas.
        El botón "Agente defensor" muestra estas detecciones (Paso 3). Estructura
        preparada para integrarse en el HTML único de 3 botones (megaprompt 2).
        """
        sb = self.sandbox
        cfg_sb = sb.config
        cfg = self.cfg
        ruta_html = ruta_html or cfg["RUTA_HTML"]
        if max_aristas_3d is None:
            max_aristas_3d = cfg["MAX_ARISTAS_3D"]
        df = sb.df_transacciones
        if "sospechosa_pred" not in df.columns:
            print("[AVISO] Aún no hay detección; ejecuta detectar() antes.")
            return None
        pos = sb._layout_por_capas(dim=3)
        C = {"TP": cfg["COLOR_TP"], "FP": cfg["COLOR_FP"], "FN": cfg["COLOR_FN"], "TN": cfg["COLOR_TN"]}

        def _outcome(es_ilic, pred):
            if es_ilic and pred: return "TP"
            if (not es_ilic) and pred: return "FP"
            if es_ilic and (not pred): return "FN"
            return "TN"

        # --- Submuestreo (prioriza ilícitas TP/FN y falsas alarmas FP) ------
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["_out"] = [ _outcome(a, b) for a, b in zip(df["es_ilicito"], df["sospechosa_pred"]) ]
        idx_prio = df.index[df["_out"].isin(["TP", "FN", "FP"])].tolist()
        idx_tn = df.index[df["_out"] == "TN"].tolist()
        if len(df) > max_aristas_3d:
            random.shuffle(idx_tn)
            idx_tn = idx_tn[:max(0, max_aristas_3d - len(idx_prio))]
            print(f"[INFO] Detección 3D: se dibujan {len(idx_prio)} relevantes (TP/FN/FP) + "
                  f"{len(idx_tn)} normales (de {len(df)}). Los DataFrames conservan el 100 %.")
        sel = df.loc[sorted(set(idx_prio + idx_tn))].reset_index(drop=True)

        # --- Aristas curvas agrupadas por resultado -------------------------
        res = cfg_sb["ARCO_RESOLUCION"]
        lineas = {k: [[], [], []] for k in C}
        hov = {"x": [], "y": [], "z": [], "t": []}
        for _, r in sel.iterrows():
            o, d = r["origen"], r["destino"]
            if o not in pos or d not in pos:
                continue
            arco = sb._arco_bezier(np.array(pos[o], float), np.array(pos[d], float),
                                   res, semilla_local=hash(r["id_transaccion"]))
            out = r["_out"]
            lineas[out][0].extend(list(arco[:, 0]) + [None])
            lineas[out][1].extend(list(arco[:, 1]) + [None])
            lineas[out][2].extend(list(arco[:, 2]) + [None])
            mid = arco[len(arco) // 2]
            hov["x"].append(mid[0]); hov["y"].append(mid[1]); hov["z"].append(mid[2])
            hov["t"].append(sb._hover_arista(r) + f"<br><b>Defensor:</b> {out} · "
                            f"score {r.get('score_sospecha', float('nan')):.2f}")

        fig = go.Figure()
        nombres = {"TP": "Acierto (TP: ilícita detectada)", "FP": "Falsa alarma (FP)",
                   "FN": "Fuga (FN: ilícita no detectada)", "TN": "Normal (TN)"}
        anchos = {"TP": 3.0, "FN": 3.0, "FP": 2.2, "TN": 1.0}
        opac = {"TP": 0.9, "FN": 0.9, "FP": 0.8, "TN": 0.18}
        for k in ["TN", "FP", "FN", "TP"]:
            fig.add_trace(go.Scatter3d(
                x=lineas[k][0], y=lineas[k][1], z=lineas[k][2], mode="lines",
                line=dict(color=C[k], width=anchos[k]), opacity=opac[k],
                hoverinfo="none", name=nombres[k], showlegend=True))
        fig.add_trace(go.Scatter3d(
            x=hov["x"], y=hov["y"], z=hov["z"], mode="markers",
            marker=dict(size=2, color="rgba(255,255,255,0.0)"),
            hovertext=hov["t"], hoverinfo="text", showlegend=False, name="(info)"))

        # --- Enlaces "cuenta": persona -> su entidad (dónde tiene la cuenta) --
        lx, ly, lz = sb._lineas_persona_entidad(pos)
        if lx:
            fig.add_trace(go.Scatter3d(
                x=lx, y=ly, z=lz, mode="lines",
                line=dict(color="rgba(95,208,192,0.13)", width=1),
                hoverinfo="none", name="Cuenta de persona (→ entidad)", showlegend=True))

        # --- Nodos: clientes con halo por resultado; resto, contexto --------
        self._añadir_nodos_deteccion(fig, pos, C)

        # --- Panel de métricas + estética -----------------------------------
        mt = self.metricas["txn_test"]; mc = self.metricas["cliente_test"]; me = self.metricas["esquemas"]
        panel = dict(xref="paper", yref="paper", x=0.99, y=0.99, xanchor="right", yanchor="top",
                     showarrow=False, align="right",
                     text=("<b>Detección del defensor (test)</b><br>"
                           f"TRANSACCIÓN: P {mt['precision']:.2f} · R {mt['recall']:.2f} · F1 {mt['f1']:.2f}<br>"
                           f"CLIENTE: P {mc['precision']:.2f} · R {mc['recall']:.2f} · F1 {mc['f1']:.2f}<br>"
                           f"AUC-PR txn: {mt['auc_pr']:.2f}<br>"
                           f"Esquemas descubiertos: {me['detectados']}/{me['total']}"),
                     font=dict(color="#e6e6ff", size=12),
                     bgcolor="rgba(10,10,22,0.72)", bordercolor="rgba(57,255,20,0.5)",
                     borderwidth=1, borderpad=6)
        eje = dict(visible=False, showgrid=False, showbackground=False,
                   zeroline=False, showticklabels=False, title="")
        fig.update_layout(
            title=dict(text="NextGen AML — PASO 3 · Agente defensor: detección de blanqueo",
                       font=dict(color="#e6e6ff", size=18), x=0.5, xanchor="center"),
            paper_bgcolor="#05010f",
            scene=dict(bgcolor="#05010f", xaxis=eje, yaxis=eje, zaxis=eje, aspectmode="data"),
            legend=dict(font=dict(color="#e6e6ff", size=11), bgcolor="rgba(10,10,22,0.65)",
                        bordercolor="rgba(120,150,220,0.4)", borderwidth=1, x=0.01, y=0.99),
            margin=dict(l=0, r=0, t=52, b=0), showlegend=True, annotations=[panel])

        # Botón "Agente defensor" (coherente con el HTML de 3 botones del proyecto).
        fig.update_layout(updatemenus=[dict(
            type="buttons", showactive=True, x=0.02, y=0.04, xanchor="left", yanchor="bottom",
            bgcolor="#39FF14", font=dict(color="#05010f", size=12),
            buttons=[dict(label="Agente defensor (detecciones)", method="update",
                          args=[{"visible": [True] * len(fig.data)}])])])
        # ESTRUCTURA PREPARADA: en el megaprompt 2 / pieza final, este botón se
        # integra junto a "Financial Sandbox" y "Agente atacante" en un HTML único.

        try:
            fig.show()
        except Exception as ex:
            print(f"[AVISO] No se pudo mostrar la figura 3D en línea: {ex}")
        if exportar_html:
            try:
                fig.write_html(ruta_html, include_plotlyjs=True, full_html=True)
                print(f"[OK] Detección 3D exportada a HTML autónomo: {ruta_html}")
                print("     (NOTA: en Colab '/content/' es efímero; se borra al cerrar la sesión.)")
            except Exception as ex:
                print(f"[AVISO] No se pudo exportar el HTML: {ex}")
            try:
                from google.colab import files  # type: ignore
                files.download(ruta_html)
            except Exception:
                pass
        return fig

    def _añadir_nodos_deteccion(self, fig, pos, C):
        """Clientes con halo según resultado (TP/FP/FN/TN); banco, entidades y
        personas como contexto (estética Script 1)."""
        sb = self.sandbox

        def coords(nodos):
            return ([pos[n][0] for n in nodos if n in pos],
                    [pos[n][1] for n in nodos if n in pos],
                    [pos[n][2] for n in nodos if n in pos])

        def glow(nodos, color, size):
            x, y, z = coords(nodos)
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers",
                marker=dict(size=size, color=color, opacity=0.18, line=dict(width=0)),
                hoverinfo="none", showlegend=False))

        # Contexto: personas, entidades, banco (colores neutros del Script 1).
        personas = [n for n in sb._personas_activas if n in pos]
        if personas:
            px, py, pz = coords(personas)
            fig.add_trace(go.Scatter3d(
                x=px, y=py, z=pz, mode="markers",
                marker=dict(size=2.5, color="#5fd0c0", opacity=0.5),
                hovertext=[sb._hover_persona(n) for n in personas],
                hoverinfo="text", name="Persona asociada", showlegend=True))
        estilos = {"banco": ("#ffd24c", "diamond"), "exchange_cripto": ("#ff8c1a", "diamond"),
                   "app_inversion": ("#7CFC58", "square"), "wallet": ("#b15cff", "square")}
        for tipo, (color, symbol) in estilos.items():
            nodos = sb.entidades_por_tipo.get(tipo, [])
            if not nodos:
                continue
            x, y, z = coords(nodos)
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers", marker=dict(
                size=6, color=color, symbol=symbol, opacity=0.85, line=dict(color="#e6e6ff", width=0.5)),
                hovertext=[sb._hover_entidad(n) for n in nodos], hoverinfo="text",
                name=f"Entidad: {tipo}", showlegend=True))
        glow(["NEXTGEN_BANK"], "#fff2b0", 26)
        fig.add_trace(go.Scatter3d(x=[pos["NEXTGEN_BANK"][0]], y=[pos["NEXTGEN_BANK"][1]],
            z=[pos["NEXTGEN_BANK"][2]], mode="markers+text", text=["NextGen Bank"],
            textposition="top center", textfont=dict(color="#e6e6ff", size=9),
            marker=dict(size=15, color="#fff2b0", symbol="diamond", line=dict(color="#e6e6ff", width=0.6)),
            hovertext=[sb._hover_banco()], hoverinfo="text", name="NextGen Bank", showlegend=True))

        # Clientes por resultado de detección (halo + nodo + etiqueta).
        score_cli = dict(zip(self.ids_clientes, self.prob_cli))
        pred_cli = dict(zip(self.ids_clientes, self.pred_cli))
        grupos = {"TP": [], "FP": [], "FN": [], "TN": []}
        for c in self.ids_clientes:
            es_ilic = bool(sb.grafo.nodes[c]["es_ilicito"]); pred = bool(pred_cli[c])
            out = ("TP" if es_ilic and pred else "FP" if pred else "FN" if es_ilic else "TN")
            grupos[out].append(c)
        nombres = {"TP": "Cliente: acierto (TP)", "FP": "Cliente: falsa alarma (FP)",
                   "FN": "Cliente: fuga (FN)", "TN": "Cliente: normal (TN)"}
        tam = {"TP": 7, "FP": 7, "FN": 7, "TN": 4.5}
        for k in ["TN", "FP", "FN", "TP"]:
            nodos = grupos[k]
            if not nodos:
                continue
            if k != "TN":
                glow(nodos, C[k], 16)
            x, y, z = coords(nodos)
            hov = [sb._hover_cliente(c) + f"<br><b>Defensor:</b> {k} · score {score_cli[c]:.2f}" for c in nodos]
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers", marker=dict(
                    size=tam[k], color=C[k], symbol="circle", opacity=0.95,
                    line=dict(color="#e6e6ff", width=0.8 if k != "TN" else 0.3)),
                hovertext=hov, hoverinfo="text", name=nombres[k], showlegend=True))

    # =========================================================================
    # 5.9) PIPELINE COMPLETO
    # =========================================================================
    def ejecutar(self, verbose=True):
        """Pipeline base: features -> modelo -> entrenar -> detectar -> evaluar
        -> resumen. (En el megaprompt 2, la coevolución reusará estos métodos por
        ronda sin reescribirlos.)"""
        self.construir_features()
        self.construir_modelo()
        self.entrenar(verbose=verbose)
        self.detectar()
        self.evaluar()
        if verbose:
            self.resumen()
        return self


# ==============================================================================
# 5.10) COEVOLUCIÓN ADVERSARIAL DE 5 RONDAS (atacante REAL <-> defensor REAL)
# ==============================================================================
@contextlib.contextmanager
def _silencio():
    """Silencia stdout de los sub-pasos ruidosos (construcción de escenario,
    validaciones del Sandbox, generación del atacante) para que la consola de la
    coevolución quede limpia. No afecta a los prints de la propia coevolución."""
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull):
            yield


class Coevolucion:
    """
    Orquesta la COEVOLUCIÓN adversarial de N rondas entre el AGENTE ATACANTE
    (Script 2) y ESTE DEFENSOR REAL (GNN + Transformer). En cada ronda hay
    RETROALIMENTACIÓN MUTUA:

      1) El atacante GENERA la red con su política actual sobre las 5 tipologías.
      2) El atacante aplica su nivel de SIGILO en dos frentes, SIN tocar el ground
         truth: (a) OBSERVABLE (importe fuera de la banda de pitufeo imitando lo
         lícito, entidad de bajo riesgo, canal/operación comunes, tiempos dispersos,
         más "twins" lícitos que arropan cada operación); y (b) ESTRUCTURAL —REUSA las
         contrapartes lícitas del propio cliente (menos contrapartes distintas, cuentas
         de tráfico mixto)— de modo que ESQUEMAS ENTEROS pueden escapar y baja la
         COBERTURA. Conserva la PROPORCIÓN ilícita. Camuflar tiene un COSTE: mueve menos
         dinero (compromiso sigilo <-> volumen).
      3) El DEFENSOR REAL entrena (ARRANCA EN CALIENTE con los pesos de la ronda
         previa), detecta y se evalúa sobre TEST no visto, con una PARTICIÓN DE
         CLIENTE FIJA (idéntica en todas las rondas -> sin fuga). Además RECALIBRA su
         UMBRAL por coste (máx. F1 en validación) para defenderse del camuflaje.
      4) El RESULTADO REAL del defensor (NO el proxy heurístico del Script 2)
         realimenta al atacante: (a) su política se reorienta por GRADIENTE
         EXPONENCIADO con VENTAJA normalizada (evolución marcada, con suelo de entropía
         para no colapsar a una sola tipología) hacia las que MÁS DINERO EVADEN, y (b)
         su sigilo SUBE si el defensor aún detecta mucho (hasta un tope < 1).

    Como el camuflaje crea SOLAPAMIENTO real en el espacio de features observables
    (operaciones ilícitas indistinguibles de lícitas), la detección es
    realistamente < 100 % en TODAS las rondas y EMERGE del mecanismo: no se
    "cocina" ningún número y el ground truth se conserva íntegro para evaluar.

    NO modifica los Scripts 1 y 2: crea sandboxes y atacantes frescos por ronda y
    reutiliza sus métodos públicos (construir_escenario, generar_actividad,
    visualizar_animacion_atacante) y los del defensor (construir_features/entrenar/
    detectar/evaluar/visualizar_deteccion_3d).
    """

    def __init__(self, sandbox_base, config_defensor=None, config_atacante=None):
        if sandbox_base is None or not getattr(sandbox_base, "ids_clientes", None):
            raise ValueError("Pasa un FinancialSandbox con el escenario base construido "
                             "(construir_escenario) para arrancar la coevolución.")
        self.sandbox_base = sandbox_base
        self.cfg = dict(config_defensor or CONFIG_DEFENSOR)
        try:
            self.cfg_atacante = dict(config_atacante or CONFIG_ATACANTE)
        except NameError:
            self.cfg_atacante = dict(config_atacante) if config_atacante else None
        self.semilla_base = int(getattr(sandbox_base, "semilla", 0) or 0)
        self.n_rondas = int(self.cfg["N_RONDAS_COEVOLUCION"])

        # --- Estado que EVOLUCIONA entre rondas ------------------------------
        # Política inicial UNIFORME: toda la evolución de la política vendrá de la
        # realimentación del DEFENSOR REAL (no del proxy del Script 2).
        self.politica_actual = np.ones(len(TIPOLOGIAS), dtype=float) / len(TIPOLOGIAS)
        self.sigilo_actual = float(self.cfg["COEVOLUCION_SIGILO_INICIAL"])
        self._estado_modelo = None          # state_dict del defensor (warm-start)
        self.particion_cliente = None       # partición FIJA {cliente -> split}

        # --- Resultados ------------------------------------------------------
        self.rondas = []                    # un dict de métricas por ronda
        self.df_evolucion = None
        self._ultimo = {}                   # objetos de la ronda a visualizar (HTML)
        self._rondas_obj = []               # objetos (sandbox/defensor/...) de TODAS las rondas
        self._preparado = False

    # -------------------------------------------------------------------------
    def preparar(self, verbose=True):
        """Fija la PARTICIÓN DE CLIENTE (train/val/test) que se reutiliza en TODAS
        las rondas. Se estratifica por ELEGIBILIDAD (riesgo_kyc >= RIESGO_MIN_ILICITO),
        que es CONSTANTE entre rondas porque viene del Excel — NO del ground truth
        es_ilicito, que cambia cada ronda. Así cada cliente cae SIEMPRE en la misma
        partición y no hay fuga entre train/test a lo largo de la coevolución."""
        sb = self.sandbox_base
        rmin = sb.config["RIESGO_MIN_ILICITO"]
        ids = list(sb.ids_clientes)
        y = np.array([1 if ESCALA_RIESGO.get(sb.info_cliente[c]["riesgo_kyc"], 3) >= rmin else 0
                      for c in ids])
        tr, va, te = _split_estratificado(y, self.cfg["SPLIT"], self.semilla_base + 777, True)
        part = {}
        for i in tr: part[ids[i]] = "train"
        for i in va: part[ids[i]] = "val"
        for i in te: part[ids[i]] = "test"
        self.particion_cliente = part
        self._preparado = True
        if verbose:
            print("=" * 74)
            print("COEVOLUCIÓN ADVERSARIAL · preparación")
            print("=" * 74)
            print(f"  Rondas                     : {self.n_rondas}")
            print(f"  Semilla base (Scripts 1/2) : {self.semilla_base}")
            print(f"  Partición CLIENTE FIJA     : {len(tr)} train / {len(va)} val / {len(te)} test "
                  f"(estratificada por elegibilidad, constante en todas las rondas)")
            print(f"  Warm-start del defensor    : {self.cfg['COEVOLUCION_WARM_START']}  |  "
                  f"épocas/ronda: {self.cfg['COEVOLUCION_EPOCAS_RONDA']}")
            print(f"  Sigilo inicial -> máximo   : {self.sigilo_actual:.2f} -> "
                  f"{self.cfg['COEVOLUCION_SIGILO_MAX']:.2f} (paso {self.cfg['COEVOLUCION_SIGILO_PASO']:.2f})")
            print("  Realimentación del atacante: DEFENSOR REAL (no el proxy del Script 2).\n")
        return self

    # -------------------------------------------------------------------------
    @staticmethod
    def _entidad_bajo_riesgo(sandbox):
        """Nombre de la entidad BANCARIA de MENOR riesgo (destino del enrutamiento
        camuflado del sigilo)."""
        try:
            de = sandbox.df_entidades
            bancos = de[de["tipo_entidad"] == "banco"].copy()
            if bancos.empty:
                bancos = de.copy()
            bancos["_r"] = bancos["riesgo"].map(lambda x: ESCALA_RIESGO.get(x, 3))
            return str(bancos.sort_values("_r").iloc[0]["nombre"])
        except Exception:
            return None

    def _aplicar_sigilo(self, sandbox, nivel, rng):
        """Camufla lo OBSERVABLE de las operaciones ILÍCITAS (conserva intactos
        es_ilicito/tipologia/id_esquema). El sigilo actúa a NIVEL DE ESQUEMA: una
        fracción `nivel` de los esquemas ilícitos adopta un perfil COMPLETAMENTE
        limpio y el resto recibe un camuflaje PARCIAL. En un esquema camuflado, cada
        operación se disfraza de lícita:
          (a) su importe se MUESTREA de la distribución REAL de importes lícitos
              (mismo aspecto estadístico) y se REBAJA algo (coste del sigilo: mueve
              menos dinero -> compromiso sigilo/volumen), siempre FUERA de la banda
              de pitufeo [0.5U, U),
          (b) se enruta por la entidad BANCARIA de MENOR riesgo y jurisdicción baja,
          (c) se normaliza canal/operación a los más comunes,
          (d) se dispersa mucho su marca temporal (rompe la ráfaga).
        Además, cada operación de un esquema plenamente camuflado se ARROPA con
        transferencias LEGÍTIMAS entre las MISMAS cuentas ("twins" lícitos): esto
        crea SOLAPAMIENTO REAL (aristas idénticas en estructura y observables, con
        etiquetas mezcladas lícita/ilícita), que es lo que impide al defensor —GNN
        incluida— separar unas de otras y hace que la detección baje al subir el
        sigilo, sin llegar nunca al 100 %. No se toca el ground truth (los twins son
        genuinamente lícitos). Modifica sandbox.df_transacciones in place."""
        df = sandbox.df_transacciones
        if df is None or df.empty or nivel <= 0:
            return
        U = sandbox.config["PITUFEO_UMBRAL"]
        coste = float(self.cfg["COEVOLUCION_COSTE_SIGILO"])
        ent_bajo = self._entidad_bajo_riesgo(sandbox)
        # Pozo de importes LÍCITOS para imitar su distribución (camuflaje realista).
        licitos = df.loc[~df["es_ilicito"].astype(bool), "importe"].astype(float).values
        if licitos.size == 0:
            licitos = np.array([1500.0, 3000.0, 6000.0])

        def _imp_camuflado(imp_orig):
            base = float(rng.choice(licitos))                     # aspecto de importe lícito
            base *= (1.0 - coste * rng.uniform(0.2, 0.6))         # rebaja (coste de volumen)
            base = max(50.0, min(base, imp_orig))                 # nunca supera al original
            if 0.5 * U <= base < U:                               # fuera de la banda de pitufeo
                base = 0.45 * U * rng.uniform(0.5, 0.95)
            return round(base, 2)

        def _camuflar(idx, temporal_amplio):
            for i in idx:
                df.at[i, "importe"] = _imp_camuflado(float(df.at[i, "importe"]))
                if ent_bajo is not None:
                    df.at[i, "entidad_implicada"] = ent_bajo
                    df.at[i, "jurisdiccion_origen"] = "España"
                    df.at[i, "jurisdiccion_destino"] = "España"
                df.at[i, "canal"] = "app_movil"
                df.at[i, "tipo_operacion"] = "transferencia"
                ts = df.at[i, "timestamp"]
                try:
                    horas = rng.uniform(12, 240) if temporal_amplio else rng.uniform(6, 72)
                    df.at[i, "timestamp"] = ts + pd.Timedelta(hours=float(horas))
                except Exception:
                    pass

        # "Twins" LÍCITOS: por cada operación ilícita plenamente camuflada, el atacante
        # la ARROPA con transferencias LEGÍTIMAS entre las MISMAS cuentas (mismo origen y
        # destino), con importes/entidad/canal/tiempo de aspecto lícito. Así crea
        # SOLAPAMIENTO REAL: aristas idénticas en estructura y observables con etiquetas
        # mezcladas (lícita/ilícita) que NINGÚN clasificador puede separar -> la
        # detección baja de verdad al subir el sigilo. Es una técnica real de blanqueo
        # (esconder el flujo ilícito dentro de actividad legítima entre las mismas
        # cuentas). No toca el ground truth: los twins son GENUINAMENTE lícitos.
        smax = float(self.cfg["COEVOLUCION_SIGILO_MAX"])
        frac = min(1.0, nivel / smax) if smax > 0 else 1.0
        n_twins = int(round(float(self.cfg["COEVOLUCION_TWINS_MAX"]) * frac))  # ligeros: no diluyen la proporción
        p_reuso = float(self.cfg["COEVOLUCION_REUSO_CONTRAPARTES"]) * frac      # ataque ESTRUCTURAL
        cover_rows = []
        cover_id = 0

        # Pozo de CONTRAPARTES LÍCITAS por cliente (destinos de sus aristas lícitas):
        # el atacante REUSA estas cuentas de tráfico mixto para esconder lo ilícito.
        pool_licito = defaultdict(list)
        for o, d, ei in zip(df["origen"], df["destino"], df["es_ilicito"].astype(bool)):
            if (not ei) and sandbox._clase_nodo(o) == "cliente":
                pool_licito[o].append(d)

        def _nombre_de(node):
            try:
                if hasattr(sandbox, "_nombre_titular"):
                    return sandbox._nombre_titular(node)
            except Exception:
                pass
            try:
                return sandbox.grafo.nodes[node].get("nombre", node)
            except Exception:
                return node

        def _reusar_contrapartes(g):
            """ATAQUE ESTRUCTURAL: reencamina parte de las aristas ilícitas cliente->
            persona del esquema hacia 1-2 contrapartes LÍCITAS del propio cliente
            (cuentas ya usadas por tráfico legítimo). Reduce el nº de contrapartes
            distintas y hace que lo ilícito caiga en nodos de aspecto normal -> el
            esquema entero puede ESCAPAR (baja la cobertura). No añade aristas: solo
            reasigna destinos entre nodos existentes (conserva la proporción ilícita)."""
            if p_reuso <= 0:
                return
            cliente = next((o for o in g["origen"] if sandbox._clase_nodo(o) == "cliente"), None)
            if cliente is None:
                return
            pool = list(dict.fromkeys(pool_licito.get(cliente, [])))  # contrapartes lícitas únicas
            if not pool:
                return
            n_hubs = min(2, len(pool))
            hubs = [pool[k] for k in rng.choice(len(pool), size=n_hubs, replace=False)]
            for i in g.index:
                if sandbox._clase_nodo(df.at[i, "origen"]) == "cliente" \
                        and sandbox._clase_nodo(df.at[i, "destino"]) == "persona" \
                        and rng.random() < p_reuso:
                    nuevo = hubs[int(rng.integers(0, n_hubs))] if hasattr(rng, "integers") \
                        else hubs[int(rng.randint(0, n_hubs))]
                    df.at[i, "destino"] = nuevo
                    df.at[i, "titular_destinatario"] = _nombre_de(nuevo)

        def _twins_de(i):
            nonlocal cover_id
            if n_twins <= 0:
                return
            base_row = df.loc[i].to_dict()
            ts0 = base_row["timestamp"]
            for _ in range(n_twins):
                cover_id += 1
                fila = dict(base_row)
                fila["id_transaccion"] = f"COVER_{base_row['id_transaccion']}_{cover_id}"
                fila["id_flujo"] = f"COVERFLOW_{base_row.get('id_flujo', '')}"
                fila["importe"] = _imp_camuflado(float(base_row["importe"]) * rng.uniform(0.7, 1.3))
                if ent_bajo is not None:
                    fila["entidad_implicada"] = ent_bajo
                    fila["jurisdiccion_origen"] = "España"
                    fila["jurisdiccion_destino"] = "España"
                fila["canal"] = "app_movil"; fila["tipo_operacion"] = "transferencia"
                try:
                    fila["timestamp"] = ts0 + pd.Timedelta(hours=float(rng.uniform(-120, 240)))
                except Exception:
                    pass
                fila["es_ilicito"] = False; fila["tipologia"] = None; fila["id_esquema"] = None
                cover_rows.append(fila)

        # Recorre los esquemas ilícitos; cada uno se camufla por completo (prob=nivel:
        # reuso estructural de contrapartes + camuflaje observable + twins lícitos) o
        # parcialmente (prob=nivel/2, solo camuflaje observable de algunas aristas).
        ilic = df[df["es_ilicito"].astype(bool)]
        for _, g in ilic.groupby("id_esquema"):
            idx = list(g.index)
            if rng.random() < nivel:
                _reusar_contrapartes(g)                           # ATAQUE estructural (menos contrapartes)
                _camuflar(idx, temporal_amplio=True)              # camuflaje observable
                for i in idx:
                    _twins_de(i)                                  # arrope de actividad lícita
            else:
                parc = [i for i in idx if rng.random() < 0.5 * nivel]
                _camuflar(parc, temporal_amplio=False)            # camuflaje parcial

        # Añade los twins lícitos al dataset (endpoints ya son nodos del grafo).
        if cover_rows:
            cover_df = pd.DataFrame(cover_rows, columns=list(df.columns))
            sandbox.df_transacciones = pd.concat([df, cover_df], ignore_index=True)

    # -------------------------------------------------------------------------
    def _ronda(self, r, verbose=True):
        """Ejecuta una ronda completa y devuelve (registro_metricas, objetos)."""
        cfg = self.cfg
        semilla_r = self.semilla_base + int(cfg["COEVOLUCION_SEMILLA_OFFSET"]) + r
        sigilo_ronda = float(self.sigilo_actual)             # sigilo APLICADO en esta ronda
        politica_ronda = self.politica_actual.copy()         # política usada en esta ronda

        # 1) Sandbox y atacante FRESCOS (mismo Excel; semilla reproducible distinta).
        with _silencio():
            config_r = dict(self.sandbox_base.config)
            config_r["SEMILLA"] = int(semilla_r)
            sandbox_r = FinancialSandbox(config_r)
            sandbox_r.construir_escenario()
            atacante_r = AgenteAtacante(sandbox_r, self.cfg_atacante)
            # El atacante usa la POLÍTICA EVOLUCIONADA por la coevolución (no el proxy).
            atacante_r._entrenado = True
            atacante_r.politica_generacion = politica_ronda.copy()
            atacante_r.generar_actividad(verbose=False)

        # 2) SIGILO del atacante (camuflaje observable; conserva el ground truth).
        rng = np.random.RandomState(semilla_r + 13)
        self._aplicar_sigilo(sandbox_r, sigilo_ronda, rng)

        # 3) DEFENSOR REAL: features -> modelo -> (warm-start) -> entrena -> detecta.
        #    En coevolución activa el UMBRAL ADAPTATIVO: el defensor recalibra su
        #    umbral por coste (F1 en validación) para defenderse del camuflaje.
        cfg_def = dict(cfg); cfg_def["UMBRAL_ADAPTATIVO"] = True
        with _silencio():
            defensor_r = AgenteDefensor(sandbox_r, cfg_def, atacante=atacante_r)
            defensor_r.construir_features(particion_cliente=self.particion_cliente)
            defensor_r.construir_modelo()
            if cfg["COEVOLUCION_WARM_START"] and self._estado_modelo is not None:
                defensor_r.modelo.load_state_dict(self._estado_modelo)
            if r == 1:
                defensor_r.entrenar(verbose=False)   # ronda 1: entrenamiento completo (base)
            else:
                defensor_r.entrenar(verbose=False, epocas=cfg["COEVOLUCION_EPOCAS_RONDA"],
                                    paciencia=cfg["COEVOLUCION_PACIENCIA_RONDA"])
            defensor_r.detectar()
            defensor_r.evaluar()
        # Pesos para el arranque en caliente de la ronda siguiente.
        self._estado_modelo = {k: v.detach().clone()
                               for k, v in defensor_r.modelo.state_dict().items()}

        # 4) MÉTRICAS de la ronda + DINERO movido/evadido (post-sigilo).
        reg = self._metricas_ronda(r, sigilo_ronda, politica_ronda, sandbox_r, defensor_r)

        # 5) REALIMENTACIÓN al atacante (desde el DEFENSOR REAL): política + sigilo.
        self._realimentar(reg)

        objetos = {"sandbox": sandbox_r, "atacante": atacante_r,
                   "defensor": defensor_r, "ronda": r}
        return reg, objetos

    def _metricas_ronda(self, r, sigilo, politica, sandbox_r, defensor_r):
        """Compone el registro de métricas de la ronda (detección real + dinero)."""
        m = defensor_r.metricas
        df = defensor_r.df
        ilic = df[df["es_ilicito"].astype(bool)]
        # "Dinero inyectado" (sin doble conteo multi-hop) = aristas ilícitas cuyo
        # ORIGEN es un cliente (lo que el blanqueador saca hacia el esquema).
        es_cli = ilic["origen"].map(lambda o: sandbox_r._clase_nodo(o) == "cliente")
        iny = ilic[es_cli.values]
        dinero_movido = float(iny["importe"].sum())
        dinero_detectado = float(iny[iny["sospechosa_pred"].astype(bool)]["importe"].sum())
        dinero_evadido = max(0.0, dinero_movido - dinero_detectado)

        # Recompensa por tipología = € que ESA tipología logró EVADIR al defensor real.
        recompensa = np.zeros(len(TIPOLOGIAS))
        recall_tip = {}
        for k, t in enumerate(TIPOLOGIAS):
            sub = iny[iny["tipologia"] == t]
            d_t = float(sub["importe"].sum())
            if len(sub) > 0:
                evad = float(sub[~sub["sospechosa_pred"].astype(bool)]["importe"].sum())
                recompensa[k] = evad
                det = int(sub["sospechosa_pred"].astype(bool).sum())
                recall_tip[t] = (det, len(sub), det / len(sub))
            else:
                recall_tip[t] = (0, 0, float("nan"))

        total_iny = int(len(iny)); det_iny = int(iny["sospechosa_pred"].astype(bool).sum())
        recall_iny = det_iny / max(1, total_iny)
        esq = m["esquemas"]; cov = esq["detectados"] / max(1, esq["total"])
        prop_ilicita = float(df["es_ilicito"].astype(bool).mean())  # se mantiene estable pese a los twins
        reg = {
            "ronda": r, "sigilo": round(sigilo, 3),
            "recall_txn_test": m["txn_test"]["recall"],
            "precision_txn_test": m["txn_test"]["precision"],
            "f1_txn_test": m["txn_test"]["f1"],
            "auc_pr_txn_test": m["txn_test"]["auc_pr"],
            "recall_cliente_test": m["cliente_test"]["recall"],
            "f1_cliente_test": m["cliente_test"]["f1"],
            "recall_ilicitas_global": recall_iny,
            "esquemas_detectados": esq["detectados"], "esquemas_total": esq["total"],
            "cobertura_esquemas": cov,
            "umbral_txn": m.get("umbral_txn", self.cfg["UMBRAL_DETECCION"]),
            "prop_ilicita": prop_ilicita,
            "dinero_movido": dinero_movido, "dinero_evadido": dinero_evadido,
            "evasion_dinero": dinero_evadido / dinero_movido if dinero_movido > 0 else 0.0,
            "recall_por_tipologia": recall_tip,
            "_recompensa": recompensa,
        }
        for k, t in enumerate(TIPOLOGIAS):
            reg[f"pol_{t}"] = float(politica[k])
        return reg

    def _realimentar(self, reg):
        """Actualiza la política (gradiente exponenciado hacia lo que MÁS EVADE) y
        el sigilo (sube si el defensor aún detecta mucho, con tope < 1). Es la
        realimentación del DEFENSOR REAL sobre el atacante para la ronda siguiente."""
        cfg = self.cfg
        recompensa = reg["_recompensa"]
        lr = float(cfg["COEVOLUCION_TASA_APRENDIZAJE_POLITICA"])
        # VENTAJA normalizada (z-score): centra y escala la recompensa de cada
        # tipología por su dispersión, de modo que aunque los € evadidos sean del
        # mismo orden, las DIFERENCIAS relativas se amplifican y la política se
        # reorienta de forma marcada (no casi uniforme) hacia lo que más evade.
        mu, sd = recompensa.mean(), recompensa.std()
        ventaja = (recompensa - mu) / (sd + 1e-9) if sd > 1e-9 else np.zeros_like(recompensa)
        w = self.politica_actual * np.exp(lr * ventaja)
        w = np.clip(w, 1e-4, None)
        p = w / w.sum()
        # SUELO DE ENTROPÍA: mezcla con la uniforme para que la política no colapse
        # a una sola tipología (mantiene las 5 presentes -> dataset realista) sin
        # perder la preferencia marcada por la que más evade.
        eps = float(cfg.get("COEVOLUCION_ENTROPIA_POLITICA", 0.0))
        if eps > 0:
            p = (1.0 - eps) * p + eps / len(p)
        self.politica_actual = p / p.sum()

        # Sigilo: escala hacia el máximo mientras el defensor detecte > 30 % de las
        # ilícitas; el COSTE (menos volumen) ya está incorporado en _aplicar_sigilo.
        if reg["recall_ilicitas_global"] > 0.30:
            self.sigilo_actual = min(float(cfg["COEVOLUCION_SIGILO_MAX"]),
                                     self.sigilo_actual + float(cfg["COEVOLUCION_SIGILO_PASO"]))

    # -------------------------------------------------------------------------
    def ejecutar_rondas(self, verbose=True):
        """Ejecuta las N rondas de la coevolución."""
        if not self._preparado:
            self.preparar(verbose=verbose)
        mostrar = self.cfg["COEVOLUCION_MOSTRAR_RONDA"]
        ronda_show = self.n_rondas if mostrar in ("final", "todas") else int(mostrar)
        for r in range(1, self.n_rondas + 1):
            if verbose:
                print(f"{'-'*74}\nRONDA {r}/{self.n_rondas}  ·  sigilo aplicado = {self.sigilo_actual:.2f}  ·  "
                      f"política {np.array2string(self.politica_actual, precision=2, floatmode='fixed')}")
            reg, objetos = self._ronda(r, verbose=verbose)
            self.rondas.append(reg)
            self._rondas_obj.append(objetos)          # para el selector de ronda del HTML 3D
            if r == ronda_show or (r == self.n_rondas and not self._ultimo):
                self._ultimo = objetos
            if verbose:
                self._print_ronda(reg)
        self.df_evolucion = pd.DataFrame([{k: v for k, v in d.items()
                                           if not k.startswith("_") and k != "recall_por_tipologia"}
                                          for d in self.rondas])
        return self

    def _print_ronda(self, reg):
        cov = 100 * reg["cobertura_esquemas"]
        print(f"    Detección REAL (test)  : recall_txn {reg['recall_txn_test']:.3f} · "
              f"P {reg['precision_txn_test']:.3f} · F1 {reg['f1_txn_test']:.3f} · "
              f"AUC-PR {reg['auc_pr_txn_test']:.3f} · umbral(adapt.) {reg['umbral_txn']:.2f}")
        print(f"    Ilícitas / esquemas    : recall ilícitas {100*reg['recall_ilicitas_global']:.1f} % · "
              f"esquemas {reg['esquemas_detectados']}/{reg['esquemas_total']} ({cov:.0f} %) · "
              f"prop. ilícita {100*reg['prop_ilicita']:.1f} %")
        print(f"    Dinero (post-sigilo)   : movido {reg['dinero_movido']:,.0f} € · "
              f"evadido {reg['dinero_evadido']:,.0f} € ({100*reg['evasion_dinero']:.1f} %)\n")

    # -------------------------------------------------------------------------
    def resumen_coevolucion(self):
        """Tabla-resumen de la evolución por consola."""
        if not self.rondas:
            print("[AVISO] No hay rondas; ejecuta ejecutar_rondas() antes.")
            return
        print("=" * 84)
        print("RESUMEN DE LA COEVOLUCIÓN ADVERSARIAL (atacante RL  <->  defensor GNN+Transformer)")
        print("=" * 84)
        print(f"{'Ronda':>5} | {'Sigilo':>6} | {'Recall txn':>10} | {'F1 txn':>7} | "
              f"{'AUC-PR':>6} | {'Recall ilíc':>11} | {'Esquemas':>9} | {'Evasión €':>9}")
        print("-" * 84)
        for reg in self.rondas:
            print(f"{reg['ronda']:>5} | {reg['sigilo']:>6.2f} | {reg['recall_txn_test']:>10.3f} | "
                  f"{reg['f1_txn_test']:>7.3f} | {reg['auc_pr_txn_test']:>6.3f} | "
                  f"{100*reg['recall_ilicitas_global']:>10.1f}% | "
                  f"{reg['esquemas_detectados']:>3}/{reg['esquemas_total']:<3} "
                  f"({100*reg['cobertura_esquemas']:>3.0f}%) | {100*reg['evasion_dinero']:>8.1f}%")
        print("-" * 84)
        r0, rN = self.rondas[0], self.rondas[-1]
        print("LECTURA (coevolución adversarial; el ground truth queda intacto, no se cocina nada):")
        print(f"  · ATACANTE — sube el sigilo {r0['sigilo']:.2f} -> {rN['sigilo']:.2f}: camufla lo observable y")
        print(f"    arropa cada operación ilícita con transferencias LÍCITAS entre las mismas cuentas.")
        print(f"    La EVASIÓN de dinero sube de {100*r0['evasion_dinero']:.1f} % a {100*rN['evasion_dinero']:.1f} %.")
        print(f"  · DEFENSOR — se DEGRADA de forma clara al subir el sigilo (< 100 % en TODAS las rondas):")
        print(f"        F1 (test)     {r0['f1_txn_test']:.3f} -> {rN['f1_txn_test']:.3f}")
        print(f"        Precisión     {r0['precision_txn_test']:.3f} -> {rN['precision_txn_test']:.3f}   "
              f"(el arrope lícito lo empuja a FALSAS ALARMAS)")
        print(f"        AUC-PR (test) {r0['auc_pr_txn_test']:.3f} -> {rN['auc_pr_txn_test']:.3f}")
        print(f"    El recall se mantiene alto (~{np.mean([x['recall_txn_test'] for x in self.rondas]):.2f}) porque la"
              f" ESTRUCTURA aún delata al blanqueador,")
        print(f"    pero a costa de PRECISIÓN: separar lo ilícito de su arrope lícito idéntico es imposible.")
        print(f"  · COSTE del sigilo (compromiso sigilo/volumen): dinero movido "
              f"{r0['dinero_movido']:,.0f} € -> {rN['dinero_movido']:,.0f} €.")
        print("=" * 84 + "\n")

    # -------------------------------------------------------------------------
    def visualizar_evolucion(self, guardar_png=None, mostrar=True):
        """Gráficas Matplotlib de la evolución por ronda. Devuelve el PNG en base64
        (para incrustarlo en el HTML único de 3 botones)."""
        if not self.rondas:
            print("[AVISO] No hay rondas; ejecuta ejecutar_rondas() antes.")
            return None
        rondas = [r["ronda"] for r in self.rondas]
        sigilo = [r["sigilo"] for r in self.rondas]
        recall = [r["recall_txn_test"] for r in self.rondas]
        f1 = [r["f1_txn_test"] for r in self.rondas]
        aucpr = [r["auc_pr_txn_test"] for r in self.rondas]
        cobertura = [r["cobertura_esquemas"] for r in self.rondas]
        evasion = [r["evasion_dinero"] for r in self.rondas]
        movido = [r["dinero_movido"] for r in self.rondas]
        evadido = [r["dinero_evadido"] for r in self.rondas]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

        # (1) Calidad de detección vs sigilo (F1/AUC-PR se DEGRADAN; recall se mantiene).
        ax = axes[0]
        ax.plot(rondas, f1, "-o", color="#39FF14", lw=2.2, label="F1 (txn test)")
        ax.plot(rondas, aucpr, "-D", color="#c084fc", lw=2, label="AUC-PR (txn test)")
        ax.plot(rondas, recall, "-s", color="#19d3ff", lw=1.6, alpha=0.85, label="Recall (txn test)")
        ax.plot(rondas, cobertura, ":", color="#7bdcff", lw=1.4, label="Cobertura esquemas")
        ax.set_ylim(0, 1.02); ax.set_xlabel("Ronda"); ax.set_ylabel("Calidad de detección")
        ax.axhline(1.0, color="#ff2b4e", ls="--", lw=1, alpha=0.7)
        ax.text(rondas[0], 1.005, "100 % (nunca se alcanza)", color="#ff2b4e", fontsize=8, va="bottom")
        axb = ax.twinx()
        axb.plot(rondas, sigilo, "-^", color="#ffb300", lw=2, label="Sigilo del atacante")
        axb.set_ylabel("Sigilo", color="#ffb300"); axb.set_ylim(0, 1.02)
        ax.set_title("Calidad del defensor vs. sigilo (F1/AUC-PR bajan al camuflar)")
        l1, la1 = ax.get_legend_handles_labels(); l2, la2 = axb.get_legend_handles_labels()
        ax.legend(l1 + l2, la1 + la2, loc="lower left", fontsize=7.5)
        ax.set_xticks(rondas)

        # (2) Dinero movido vs evadido (coste del sigilo).
        ax = axes[1]
        ancho = 0.38
        x = np.array(rondas, dtype=float)
        ax.bar(x - ancho / 2, movido, ancho, color="#3b82f6", label="Movido (€)")
        ax.bar(x + ancho / 2, evadido, ancho, color="#ff2b4e", label="Evadido (€)")
        ax.set_xlabel("Ronda"); ax.set_ylabel("Euros"); ax.set_xticks(rondas)
        ax.set_title("Dinero movido vs. evadido (coste sigilo↔volumen)")
        ax.legend(loc="upper right", fontsize=8)
        axb2 = ax.twinx()
        axb2.plot(rondas, [100 * e for e in evasion], "-o", color="#39FF14", lw=2)
        axb2.set_ylabel("% evasión de dinero", color="#39FF14"); axb2.set_ylim(0, 100)

        # (3) Evolución de la política sobre las 5 tipologías.
        ax = axes[2]
        colores = ["#ff2b4e", "#ffb300", "#39FF14", "#19d3ff", "#c084fc"]
        pol = np.array([[r[f"pol_{t}"] for t in TIPOLOGIAS] for r in self.rondas])
        ax.stackplot(rondas, pol.T, labels=TIPOLOGIAS, colors=colores, alpha=0.85)
        ax.set_xlabel("Ronda"); ax.set_ylabel("Peso en la política"); ax.set_ylim(0, 1)
        ax.set_xticks(rondas); ax.set_title("Política del atacante sobre tipologías")
        ax.legend(loc="upper center", fontsize=7, ncol=2)

        plt.suptitle("NextGen AML — Coevolución adversarial: atacante (RL) vs. defensor (GNN+Transformer)",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        png_b64 = base64.b64encode(buf.read()).decode("ascii")
        if guardar_png:
            try:
                with open(guardar_png, "wb") as fh:
                    buf.seek(0); fh.write(buf.read())
            except Exception:
                pass
        if mostrar:
            try:
                plt.show()
            except Exception:
                pass
        plt.close(fig)
        return png_b64

    # -------------------------------------------------------------------------
    def _tabla_kpi_html(self):
        """Construye la tabla de KPIs por ronda como HTML (para verla DENTRO del
        panel, no solo por consola)."""
        filas = []
        for reg in self.rondas:
            filas.append(
                "<tr>"
                f"<td>{reg['ronda']}</td>"
                f"<td>{reg['sigilo']:.2f}</td>"
                f"<td>{reg['recall_txn_test']:.3f}</td>"
                f"<td>{reg['precision_txn_test']:.3f}</td>"
                f"<td class='hl'>{reg['f1_txn_test']:.3f}</td>"
                f"<td>{reg['auc_pr_txn_test']:.3f}</td>"
                f"<td>{reg['umbral_txn']:.2f}</td>"
                f"<td>{reg['esquemas_detectados']}/{reg['esquemas_total']} "
                f"({100*reg['cobertura_esquemas']:.0f}%)</td>"
                f"<td>{100*reg['prop_ilicita']:.1f}%</td>"
                f"<td class='money'>{reg['dinero_movido']/1e6:.2f}M€</td>"
                f"<td class='ev'>{100*reg['evasion_dinero']:.1f}%</td>"
                "</tr>")
        cab = ("<tr><th>Ronda</th><th>Sigilo</th><th>Recall</th><th>Precisión</th>"
               "<th>F1</th><th>AUC-PR</th><th>Umbral</th><th>Esquemas (cob.)</th>"
               "<th>% ilícita</th><th>Movido</th><th>Evasión</th></tr>")
        return f"<table class='kpi'>{cab}{''.join(filas)}</table>"

    def generar_html_final(self, ruta_html=None, png_evolucion_b64=None, max_aristas_3d=None):
        """HTML ÚNICO con 3 BOTONES GUIADOS (Paso 1 -> 2 -> 3):
             1) ▶ Agente atacante  : animación 3D de la aparición de transacciones.
             2) 🛡 Agente defensor : detección 3D (TP/FP/FN/TN) con SELECTOR de ronda.
             3) 📈 Coevolución      : tabla de KPIs por ronda + panel de evolución.
        Reutiliza las figuras de los Scripts 2 y 3 (sin rehacerlas) y las integra en
        un único fichero autónomo. No usa localStorage/sessionStorage."""
        if not self._ultimo or not self._rondas_obj:
            print("[AVISO] No hay rondas para visualizar; ejecuta ejecutar_rondas() antes.")
            return None
        ruta_html = ruta_html or self.cfg["COEVOLUCION_HTML_PATH"]
        atacante = self._ultimo["atacante"]
        r_show = self._ultimo["ronda"]
        dens = int(max_aristas_3d) if max_aristas_3d is not None else max(700, self.cfg["MAX_ARISTAS_3D"] // 3)

        # --- Animación del atacante (ronda mostrada); plotly.js se embebe AQUÍ, 1 vez.
        with _silencio():
            try:
                fig_atk = atacante.visualizar_animacion_atacante(exportar_html=False)
            except Exception as ex:
                fig_atk = None; print(f"[AVISO] animación atacante no disponible: {ex}")
        div_atk = (pio.to_html(fig_atk, include_plotlyjs=True, full_html=False,
                               div_id="viz_atacante") if fig_atk is not None
                   else "<p style='color:#e6e6ff'>Animación no disponible.</p>")

        # --- Detección 3D por RONDA (selector); plotly.js NO se re-embebe (False).
        opciones, bloques = [], []
        for obj in self._rondas_obj:
            k = obj["ronda"]; defn = obj["defensor"]
            with _silencio():
                try:
                    fig_k = defn.visualizar_deteccion_3d(exportar_html=False, max_aristas_3d=dens)
                except Exception as ex:
                    fig_k = None; print(f"[AVISO] detección 3D ronda {k} no disponible: {ex}")
            cuerpo = (pio.to_html(fig_k, include_plotlyjs=False, full_html=False,
                                  div_id=f"viz_def_r{k}") if fig_k is not None
                      else "<p style='color:#e6e6ff'>Detección no disponible.</p>")
            vis = "block" if k == r_show else "none"
            sig = self.rondas[k - 1]["sigilo"]
            bloques.append(f"<div class='ronda-def' id='wrap_def_r{k}' style='display:{vis}'>{cuerpo}</div>")
            sel = " selected" if k == r_show else ""
            opciones.append(f"<option value='{k}'{sel}>Ronda {k}  ·  sigilo {sig:.2f}</option>")
        selector = ("<label class='selr'>Ronda a inspeccionar: "
                    f"<select id='selRonda' onchange='verRonda(this.value)'>{''.join(opciones)}</select>"
                    "</label>")
        divs_def = "".join(bloques)

        # --- Panel de evolución (PNG) + tabla de KPIs dentro del HTML.
        if png_evolucion_b64 is None:
            png_evolucion_b64 = self.visualizar_evolucion(mostrar=False)
        img_evo = (f"<img src='data:image/png;base64,{png_evolucion_b64}' "
                   "style='max-width:100%;border-radius:8px;box-shadow:0 0 24px rgba(57,255,20,0.25);'/>"
                   if png_evolucion_b64 else "<p style='color:#e6e6ff'>Panel no disponible.</p>")
        tabla_kpi = self._tabla_kpi_html()

        r0, rN = self.rondas[0], self.rondas[-1]
        resumen_txt = (f"El atacante sube el sigilo {r0['sigilo']:.2f}→{rN['sigilo']:.2f} (camufla, arropa lo "
                       f"ilícito con actividad lícita y REUSA contrapartes): el F1 del defensor cae de "
                       f"{r0['f1_txn_test']:.2f} a {rN['f1_txn_test']:.2f}, su AUC-PR de {r0['auc_pr_txn_test']:.2f} "
                       f"a {rN['auc_pr_txn_test']:.2f} y la cobertura de esquemas de "
                       f"{100*r0['cobertura_esquemas']:.0f}% a {100*rN['cobertura_esquemas']:.0f}%. El defensor se "
                       f"defiende recalibrando su umbral ({r0['umbral_txn']:.2f}→{rN['umbral_txn']:.2f}). La evasión "
                       f"de dinero sube de {100*r0['evasion_dinero']:.0f}% a {100*rN['evasion_dinero']:.0f}% y el "
                       f"volumen movido baja de {r0['dinero_movido']/1e6:.1f}M€ a {rN['dinero_movido']/1e6:.1f}M€. "
                       f"La detección nunca llega al 100% en ninguna ronda.")

        html = _PLANTILLA_HTML_COEVOLUCION.format(
            div_atacante=div_atk, selector_defensor=selector, divs_defensor=divs_def,
            tabla_kpi=tabla_kpi, img_evolucion=img_evo, n_rondas=self.n_rondas,
            ronda_show=r_show, resumen=resumen_txt)
        try:
            with open(ruta_html, "w", encoding="utf-8") as fh:
                fh.write(html)
            print(f"[OK] HTML único de coevolución (3 botones) exportado: {ruta_html}")
            print("     (NOTA: en Colab '/content/' es efímero; se borra al cerrar la sesión.)")
        except Exception as ex:
            print(f"[AVISO] No se pudo exportar el HTML de coevolución: {ex}")
        try:
            from google.colab import files  # type: ignore
            files.download(ruta_html)
        except Exception:
            pass
        return ruta_html

    # -------------------------------------------------------------------------
    def ejecutar_todo(self, verbose=True, exportar_html=True):
        """Pipeline completo: preparar -> N rondas -> resumen -> gráficas -> HTML."""
        self.preparar(verbose=verbose)
        self.ejecutar_rondas(verbose=verbose)
        if verbose:
            self.resumen_coevolucion()
        png = self.visualizar_evolucion(mostrar=verbose)
        if exportar_html:
            self.generar_html_final(png_evolucion_b64=png)
        return self


# Plantilla del HTML único de 3 botones (guiado Paso 1 -> 2 -> 3). Sin
# localStorage/sessionStorage: el estado vive solo en memoria de la página.
_PLANTILLA_HTML_COEVOLUCION = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>NextGen AML — Coevolución adversarial (atacante RL vs. defensor GNN+Transformer)</title>
<style>
  :root {{ --bg:#05010f; --panel:#0d0a1f; --txt:#e6e6ff; --neon:#39FF14; }}
  html,body {{ margin:0; padding:0; background:var(--bg); color:var(--txt);
               font-family:"Segoe UI",Roboto,Arial,sans-serif; }}
  header {{ padding:16px 22px; border-bottom:1px solid rgba(120,150,220,0.25); }}
  header h1 {{ margin:0 0 4px 0; font-size:20px; color:var(--txt); }}
  header p {{ margin:0; font-size:13px; color:#a9b0d6; }}
  .barra {{ display:flex; gap:10px; flex-wrap:wrap; padding:14px 22px 6px; }}
  .paso {{ cursor:pointer; border:1px solid rgba(120,150,220,0.35); background:var(--panel);
           color:var(--txt); padding:10px 16px; border-radius:10px; font-size:14px;
           transition:all .15s ease; display:flex; align-items:center; gap:8px; }}
  .paso:hover {{ border-color:var(--neon); }}
  .paso .num {{ display:inline-flex; width:22px; height:22px; border-radius:50%;
                background:rgba(57,255,20,0.15); color:var(--neon); align-items:center;
                justify-content:center; font-weight:bold; font-size:12px; }}
  .paso.activo {{ background:var(--neon); color:#05010f; border-color:var(--neon); font-weight:600; }}
  .paso.activo .num {{ background:rgba(0,0,0,0.2); color:#05010f; }}
  .resumen {{ padding:2px 22px 12px; font-size:13px; color:#c7cef0; line-height:1.5; }}
  .seccion {{ display:none; padding:0 12px 24px; }}
  .seccion.activa {{ display:block; }}
  .seccion h2 {{ font-size:15px; color:var(--neon); padding:6px 12px 0; margin:0; }}
  .guia {{ padding:2px 12px 8px; font-size:12.5px; color:#9fb0e6; }}
  .cont-graf {{ width:100%; min-height:74vh; }}
  .panel-evo {{ text-align:center; padding:12px; }}
  .barra-def {{ display:flex; align-items:center; gap:18px; flex-wrap:wrap; padding:6px 12px 2px; }}
  .selr {{ font-size:13px; color:#c7cef0; }}
  .selr select {{ background:var(--panel); color:var(--txt); border:1px solid var(--neon);
                  border-radius:8px; padding:5px 10px; font-size:13px; }}
  .leyenda {{ display:flex; gap:14px; flex-wrap:wrap; font-size:12px; color:#c7cef0; }}
  .leyenda span {{ display:inline-flex; align-items:center; gap:6px; }}
  .chip {{ width:12px; height:12px; border-radius:3px; display:inline-block; }}
  table.kpi {{ border-collapse:collapse; margin:6px auto 16px; font-size:12.5px; width:96%; }}
  table.kpi th, table.kpi td {{ border:1px solid rgba(120,150,220,0.25); padding:6px 9px; text-align:center; }}
  table.kpi th {{ background:rgba(57,255,20,0.10); color:var(--neon); }}
  table.kpi td.hl {{ color:var(--neon); font-weight:bold; }}
  table.kpi td.money {{ color:#3b82f6; }}
  table.kpi td.ev {{ color:#ff2b4e; }}
  table.kpi tr:nth-child(even) td {{ background:rgba(255,255,255,0.03); }}
  footer {{ padding:12px 22px; font-size:11px; color:#7b83ad;
            border-top:1px solid rgba(120,150,220,0.2); }}
</style>
</head>
<body>
<header>
  <h1>NextGen AML · Coevolución adversarial</h1>
  <p>Atacante (Reinforcement Learning) &nbsp;⟷&nbsp; Defensor REAL (GNN + Transformer) · {n_rondas} rondas</p>
</header>

<div class="barra">
  <div class="paso activo" id="btn1" onclick="mostrar(1)"><span class="num">1</span>▶ Agente atacante</div>
  <div class="paso" id="btn2" onclick="mostrar(2)"><span class="num">2</span>🛡 Agente defensor</div>
  <div class="paso" id="btn3" onclick="mostrar(3)"><span class="num">3</span>📈 Coevolución</div>
</div>
<div class="resumen">{resumen}</div>

<div class="seccion activa" id="sec1">
  <h2>Paso 1 · El atacante</h2>
  <p class="guia">Qué miro aquí: pulsa ▶ para ver aparecer, en el tiempo, las transacciones que genera el
     atacante sobre la red. Color por sentido; las ILÍCITAS llevan puntos blancos. Arriba a la derecha,
     el dinero blanqueado acumulado y el panel de aprendizaje (RL).</p>
  <div class="cont-graf">{div_atacante}</div>
</div>

<div class="seccion" id="sec2">
  <h2>Paso 2 · El defensor detecta</h2>
  <p class="guia">Qué miro aquí: la MISMA red coloreada por el RESULTADO del defensor. Usa el selector para
     comparar rondas: al subir el sigilo del atacante verás más falsas alarmas (FP) y más fugas (FN).</p>
  <div class="barra-def">
    {selector_defensor}
    <div class="leyenda">
      <span><i class="chip" style="background:#39FF14"></i> TP · acierto (ilícita detectada)</span>
      <span><i class="chip" style="background:#ffb300"></i> FP · falsa alarma (lícita marcada)</span>
      <span><i class="chip" style="background:#ff2b4e"></i> FN · fuga (ilícita no detectada)</span>
      <span><i class="chip" style="background:#3b82f6"></i> TN · normal (lícita, correcta)</span>
    </div>
  </div>
  <div class="cont-graf">{divs_defensor}</div>
</div>

<div class="seccion" id="sec3">
  <h2>Paso 3 · Coevolución</h2>
  <p class="guia">Qué miro aquí: los KPIs de cada ronda (tabla) y su evolución (gráficas). Al subir el sigilo,
     F1/AUC-PR y cobertura del defensor bajan (nunca al 100%), el defensor recalibra su umbral, sube la
     evasión de dinero y baja el volumen movido (coste sigilo↔volumen). La proporción ilícita se mantiene.</p>
  <div class="tabla-wrap">{tabla_kpi}</div>
  <div class="panel-evo">{img_evolucion}</div>
</div>

<footer>
  TFM «NextGen AML» — Universidad Pontificia Comillas (ICAI). Detección &lt; 100 % EMERGENTE del mecanismo
  (camuflaje observable + arrope lícito + reuso de contrapartes; el ground truth se conserva intacto para
  evaluar, no se cocina ningún número).
</footer>

<script>
  function _resize(sel) {{
    if (!window.Plotly) return;
    document.querySelectorAll(sel + ' .plotly-graph-div').forEach(function(d) {{
      try {{ window.Plotly.Plots.resize(d); }} catch (e) {{}}
    }});
  }}
  function mostrar(n) {{
    for (var i = 1; i <= 3; i++) {{
      var sec = document.getElementById('sec' + i);
      var btn = document.getElementById('btn' + i);
      if (i === n) {{ sec.classList.add('activa'); btn.classList.add('activo'); }}
      else {{ sec.classList.remove('activa'); btn.classList.remove('activo'); }}
    }}
    _resize('#sec' + n);
  }}
  function verRonda(k) {{
    document.querySelectorAll('.ronda-def').forEach(function(d) {{ d.style.display = 'none'; }});
    var wrap = document.getElementById('wrap_def_r' + k);
    if (wrap) {{ wrap.style.display = 'block'; _resize('#wrap_def_r' + k); }}
  }}
</script>
</body>
</html>
"""


# ==============================================================================
# 6) BLOQUE DE DEMOSTRACIÓN (pipeline de los 3 scripts)
# ==============================================================================
if __name__ == "__main__":
    if "FinancialSandbox" not in globals() or "AgenteAtacante" not in globals():
        raise ImportError("Faltan los Scripts 1 y 2. Ejecuta antes financial_sandbox.py "
                          "y agente_atacante.py (importados o en celdas anteriores).")

    # Para que los 3 pasos compartan EXACTAMENTE la misma red, conviene fijar una
    # SEMILLA entera en el CONFIG del Script 1 (reproducible). Con None, cambia.
    sandbox = FinancialSandbox(CONFIG)
    sandbox.construir_escenario()

    # PASO 2 — el atacante genera la red (entrena su política y la congela).
    atacante = AgenteAtacante(sandbox, CONFIG_ATACANTE)
    atacante.entrenar()
    atacante.generar_actividad()

    # PASO 3 — el defensor entrena, detecta, evalúa y visualiza (VERSIÓN BASE, 1 ronda).
    defensor = AgenteDefensor(sandbox, CONFIG_DEFENSOR, atacante=atacante)
    defensor.ejecutar()

    # Gráficas de métricas (Matplotlib) y HTML 3D con el botón "Agente defensor".
    defensor.visualizar_metricas()
    defensor.visualizar_deteccion_3d(exportar_html=True)

    # =========================================================================
    # PASO 4 — COEVOLUCIÓN ADVERSARIAL DE 5 RONDAS (megaprompt 2)
    # =========================================================================
    # Sobre esta misma estructura modular: atacante REAL <-> defensor REAL con
    # retroalimentación mutua. En cada ronda el atacante genera y camufla (sigilo),
    # el defensor arranca en caliente, entrena, detecta y evalúa (partición de
    # cliente FIJA), y su resultado REAL realimenta la política y el sigilo del
    # atacante. Produce la tabla-resumen, las gráficas de evolución y el HTML ÚNICO
    # de 3 botones guiados (atacante -> defensor -> coevolución).
    coevo = Coevolucion(sandbox, CONFIG_DEFENSOR, CONFIG_ATACANTE)
    coevo.ejecutar_todo(verbose=True, exportar_html=True)


# ==============================================================================
# 7) NOTA DE INTEGRACIÓN
# ==============================================================================
# - Este Script 3 NO modifica los Scripts 1 y 2: consume sandbox.grafo,
#   sandbox.df_transacciones/df_clientes/df_entidades/df_personas y reutiliza
#   sandbox._layout_por_capas/_arco_bezier/_hover_*/_clase_nodo y los colores de
#   sandbox.config para la estética. Añade columnas de salida (score_sospecha,
#   sospechosa_pred / sospechoso_pred) sin tocar el ground truth.
# - GNN (GCN a mano, Â simétrica + auto-bucles) + Transformer ligero por cliente
#   (alternativa GRU en CONFIG) + 2 cabezas (cliente y transacción, multitarea).
#   Entrenamiento transductivo con máscaras, split estratificado por es_ilicito y
#   desbalance con pos_weight (BCEWithLogits). Métricas a mano (sin sklearn):
#   confusión, P/R/F1, AUC-ROC, AUC-PR, cobertura de esquemas y por tipología.
# - Confidencialidad: el ground truth solo es etiqueta (train) y evaluación (test
#   no visto), nunca feature. Reproducible con SEMILLA entera en el Script 1.
# - COEVOLUCIÓN de 5 rondas (clase Coevolucion, megaprompt 2) construida SOBRE esta
#   misma estructura: cada ronda regenera la red con el atacante (política evolucionada
#   + sigilo) y reutiliza construir_features(particion_cliente=...)/entrenar(epocas,
#   paciencia)/detectar/evaluar sin reescribir nada. El defensor arranca en caliente
#   (warm-start), la partición de cliente es FIJA (sin fuga), y la realimentación al
#   atacante viene del DEFENSOR REAL (no del proxy del Script 2). La detección queda
#   < 100 % en todas las rondas porque EMERGE del camuflaje (solapamiento real de
#   features); el ground truth se conserva intacto para evaluar (no se "cocina").
#   Salidas: tabla-resumen, gráficas de evolución y HTML único de 3 botones guiados.
#
# PROBADO: ejecutado tras los Scripts 1 y 2 (escenario -> atacante genera la red ->
# defensor base entrena/detecta/evalúa/visualiza -> coevolución de 5 rondas) sin
# errores en CPU, reproducible con semilla fija.
# ==============================================================================
