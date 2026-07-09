# Script-TFM-NextGen-AML
NextGen AML propone un Financial Sandbox donde dos agentes de IA coevolucionan: un atacante aprende mediante aprendizaje por refuerzo a generar nuevas tipologías de blanqueo y un defensor las detecta combinando GNNs y Transformers. Al enfrentarse continuamente, ambos mejoran y permiten anticiparse a amenazas aún desconocidas.

## ▶ Cómo ejecutar en Google Colab (IMPORTANTE — leer antes)

El proyecto necesita **dos ficheros Excel** (datos sintéticos, sin información
personal real) que **están incluidos en este repositorio**:

- [`Clientes_NextGen_Bank_y_asociados.xlsx`](Clientes_NextGen_Bank_y_asociados.xlsx) — 150 clientes + 1500 personas asociadas.
- [`Paises_Bancos_Riesgo.xlsx`](Paises_Bancos_Riesgo.xlsx) — 50 países con su banco y su nivel de riesgo.

**Pasos:**
1. **Descarga los dos Excel** de este repositorio (botón *Download* en cada
   fichero, o descargando el repo completo).
2. En Google Colab, **súbelos a la carpeta `/content/`** (panel izquierdo →
   *Archivos* → *Subir*). Es **imprescindible**: sin estos dos Excel en
   `/content/`, el código **no se ejecuta** (falla al cargar los datos).
3. Pega y ejecuta **en orden** los 3 scripts (Script 1 → Script 2 → Script 3) en
   celdas sucesivas del mismo cuaderno. El Script 3 lanza también la coevolución de
   5 rondas y genera el HTML final de 3 botones.

> Los nombres de los ficheros deben conservarse **exactamente** (con guiones bajos,
> sin espacios): `Clientes_NextGen_Bank_y_asociados.xlsx` y `Paises_Bancos_Riesgo.xlsx`.

## Script 1 — Financial Sandbox (`financial_sandbox.py`)

Primer componente del ecosistema: genera un sistema financiero **sintético**
centrado en un banco interno único, **NextGen Bank**, y lo representa como un
grafo dirigido multi-arista (`networkx.MultiDiGraph`) sobre el que después
operarán el atacante (Script 2) y el defensor (Script 3).

**Datos de entrada (dos Excel que se suben a Colab `/content/`):**
- `Clientes_NextGen_Bank_y_asociados.xlsx` — 150 personas principales (clientes)
  y sus 1500 personas asociadas (10 contactos fijos por cliente).
- `Paises_Bancos_Riesgo.xlsx` — 50 países con su banco y su nivel de riesgo.

**Qué hace:**
- Carga los Excel (con validación) y construye 4 clases de nodo: **NextGen Bank**
  (1, central), **150 clientes**, **personas asociadas** (titulares de cuentas
  externas, solo las activas) y **64 entidades externas** (14 con nombre +
  50 bancos del Excel): bancos, exchanges, apps de inversión y wallets.
- Escala de **riesgo de 6 niveles** (Muy bajo … Muy alto) en KYC, países y entidades.
- Genera **flujos** por cliente (1–5 interacciones): ~80 % **sencillos/lícitos** y
  una minoría **complejos/ilícitos** (las 5 tipologías: pitufeo, flujo circular,
  abanico, concentración y capas), solo en clientes de riesgo medio-bajo o mayor.
- Cada transacción lleva **titular_remitente/titular_destinatario**, **sentido**
  (enviada/recibida), entidad implicada y **ground truth** (`es_ilicito`,
  `tipologia`, `id_esquema`, `rol_red`). Reglas estrictas: un cliente nunca
  interactúa con otro cliente; todo el dinero entra/sale por NextGen Bank.
- Expone `grafo`, `df_clientes`, `df_personas`, `df_entidades`,
  `df_transacciones` y `metadatos_esquemas`.
- **Semilla configurable** (`CONFIG["SEMILLA"]`): con `None`, escenario aleatorio
  nuevo en cada ejecución (imprime la semilla para reproducirlo); con un entero,
  100 % reproducible.
- **Dos visualizaciones**: `visualizar()` 2D (Matplotlib) y `visualizar_3d()` 3D
  interactiva (Plotly) con NextGen Bank central por capas, **aristas curvas**,
  color por sentido, ilícitas con puntos blancos, *hover* por arista/nodo,
  estética futurista y exportación a **HTML autónomo**.

**Cómo ejecutarlo (Google Colab):** sube los dos Excel a `/content/` y ejecuta
```bash
python financial_sandbox.py
```
Solo depende de numpy, pandas, networkx, matplotlib, plotly y openpyxl (todas
preinstaladas en Colab). Probado de principio a fin sin errores, reproducible con
semilla entera y con escenarios distintos cuando `SEMILLA = None`.

## Script 2 — Agente atacante / RL (`agente_atacante.py`)

Genera TODAS las transacciones sobre el escenario base con una capa de
**Reinforcement Learning** ligero (numpy): aprende una política sobre las 5
tipologías (recompensa con magnitud del importe blanqueado, vía un *defensor
proxy* heurístico interno), **entrena** en un sandbox temporal hasta converger y
luego **genera** la red con la política congelada (diversificada con Boltzmann).
Reutiliza los métodos del Script 1 sin tocarlo. Incluye animación 3D (Plotly) con
el botón "Agente atacante", curva de aprendizaje y desglose de volumen blanqueado.

## Script 3 — Agente defensor / GNN + Transformer (`agente_defensor.py`)

Detecta el blanqueo sobre la red del atacante combinando una **GNN** (estructura,
GCN implementada a mano con PyTorch) y un **Transformer ligero** (ritmo temporal
por cliente), con cabezas de clasificación de **transacción** y de **cliente**.
Entrena de forma supervisada y transductiva (split estratificado, `pos_weight`
para el desbalance) **sin usar nunca el ground truth como feature** (solo como
etiqueta y para evaluar en test no visto). Reporta matriz de confusión, precision,
recall, F1, AUC-ROC, AUC-PR, cobertura de esquemas y desglose por tipología, y un
HTML 3D con el botón "Agente defensor" (TP/FP/FN/TN). Solo usa `torch`
(preinstalado en Colab), sin librerías de GNN externas. Ejecútalo tras los
Scripts 1 y 2.

**Coevolución adversarial de 5 rondas (clase `Coevolucion`, mismo fichero).**
Sobre la estructura modular del defensor, el atacante (Script 2) y este defensor
REAL se enfrentan en rondas con **retroalimentación mutua**:
- El atacante **genera** la red con su política sobre las 5 tipologías y aplica su
  **sigilo** en dos frentes: (a) **observable** —importes fuera de la banda de
  pitufeo e imitando la distribución lícita, entidad de bajo riesgo, canal/operación
  comunes, tiempos dispersos, más un *arrope* de transferencias lícitas entre las
  mismas cuentas—; y (b) **estructural** —**reusa las contrapartes lícitas** del
  propio cliente (menos contrapartes distintas, cuentas de tráfico mixto), de modo
  que **esquemas enteros pueden escapar** y baja la **cobertura**—. Todo **sin tocar
  el ground truth** y **conservando la proporción ilícita** (~8 %). Camuflar tiene un
  **coste**: mueve menos dinero (compromiso **sigilo ⟷ volumen**).
- El **defensor real** arranca **en caliente** (warm-start), reentrena y se evalúa
  con una **partición de cliente FIJA** (sin fuga), y **recalibra su umbral por
  coste** (máx. F1 en validación) para defenderse cuando los scores se comprimen —en
  vez de hundir su precisión con un 0.5 fijo.
- El **resultado real** del defensor (no el *proxy* del Script 2) realimenta al
  atacante: su política se reorienta por **gradiente exponenciado con ventaja
  normalizada** (evolución marcada, con suelo de entropía para no colapsar a una sola
  tipología) hacia las que más **evaden**, y su sigilo **sube** mientras se le detecte
  mucho (con tope < 1).
Como el camuflaje crea **solapamiento real** en el espacio de *features*, la
detección es realistamente **< 100 % en TODAS las rondas** y *emerge* del mecanismo
(no se «cocina»: el ground truth se conserva íntegro para evaluar). Produce una
tabla-resumen por consola, gráficas de evolución (F1/AUC-PR/cobertura, sigilo, dinero
y política por ronda) y un **HTML único con 3 botones guiados** (atacante → defensor
→ coevolución) que incluye **selector de ronda** en el 3D del defensor, **leyenda
TP/FP/FN/TN** con su explicación, frases-guía «qué miro aquí» y una **tabla de KPIs
por ronda** dentro del propio HTML. No modifica los Scripts 1 y 2: crea
sandboxes/atacantes frescos por ronda y reutiliza sus métodos públicos.
