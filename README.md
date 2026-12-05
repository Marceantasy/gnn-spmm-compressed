# gnn-spmm-compressed

Agregación de GNN (**SpMM**, Y = Â·X) en CUDA sobre grafos con **adyacencia comprimida**, en una
GPU de laptop (RTX 3050 6 GB). Kernels propios de CSR de 32 bits y de **índices bit-packed**,
comparados con cuSPARSE y `torch.sparse`, integrados en PyTorch con autograd y usados para entrenar
una GCN de 2 capas en ogbn-arxiv y en Reddit full-batch. Además se mide cuánto aportan los
**reordenamientos de vértices** frente a la compresión.

Todos los números de este README salen de los CSV de [`results/`](results/) y todos los gráficos
se regeneran con `python scripts/plot_results.py --all`. Las decisiones y su justificación están en
[`docs/DECISIONS.md`](docs/DECISIONS.md) (ADR-001 a ADR-021) y la bitácora en
[`docs/SESSION_LOG.md`](docs/SESSION_LOG.md).

## Resultados en una línea cada uno

- **Kernel CSR32 propio a la par o por delante de cuSPARSE** con F ≥ 32: 0.90–1.05× en arxiv y
  0.94–1.00× en Reddit. Casi toda la ganancia viene del paralelismo de memoria: 8 cargas en vuelo
  por lane (ADR-017).
- **Bit-packing (18 bits): −44 % de bytes de índices, pero solo −0.3 a −2 % de tiempo**, porque
  el tráfico lo domina la relectura de filas de X. Decodificar es prácticamente gratis (ADR-019).
- **Reordenar los vértices ahorra 25–51 % del tiempo**, un orden de magnitud más que comprimir, y
  hace que la compresión rinda más (Reddit, F = 32: −2.0 % → −3.5 %) (ADR-021).
- **GCN:** la misma accuracy que las referencias (arxiv 69.10 % contra 69.16 % de `torch.sparse`
  y 69.01 % de PyG; Reddit 95.05 % en todos los backends), con épocas **1.32× más rápidas** en
  arxiv. En Reddit, el formato bit-packed usa **2.25 GB de VRAM contra 2.91 GB** de la referencia
  con cuSPARSE (ADR-020).
- **Todo es memory-bound:** ~0.45 FLOP/byte, sobre el techo de 131.7 GB/s y lejos del pico de
  cómputo (roofline).

## Qué hay implementado

| Pieza | Dónde | Notas |
|---|---|---|
| Carga y canonicalización (A ∪ Aᵀ, sin duplicados ni self-loops, columnas ordenadas) | `src/gnnspmm/data.py` | arxiv (OGB) y Reddit (PyG), con caché `.npz` (ADR-005, ADR-012) |
| Normalización Â = D^-1/2 (A+I) D^-1/2 como patrón + escalado de filas | `src/gnnspmm/norm.py` | sin valores por arista en los kernels propios (ADR-006) |
| Kernel SpMM compartido, templado en la "fuente de índice" | `csrc/spmm_kernel.cuh` | warp por fila con loop uniforme en el warp, ILP de 8 (ADR-017, ADR-019) |
| CSR32 (patrón y con valores) | `csrc/spmm_csr.cu` | `CsrIndex` |
| Bit-packed: ⌈log₂ n⌉ bits por índice, flujo LSB-first | `csrc/spmm_bitpacked.cu`, `src/gnnspmm/formats/bitpacked.py` | `BitIndex`: 2 cargas de 32 bits + shift + máscara (ADR-007) |
| Baselines: cuSPARSE (4 algoritmos) y `torch.sparse.mm` | `csrc/spmm_cusparse.cu`, `src/gnnspmm/reference.py` | ADR-014 |
| Autograd: backward = mismo kernel (Âᵀ = Â) | `src/gnnspmm/autograd.py` | |
| GCN de 2 capas con backend seleccionable y referencia PyG | `src/gnnspmm/models.py`, `scripts/train_gcn.py` | |
| Reordenamientos (grado, BFS, RCM, CM) y métrica de localidad | `src/gnnspmm/reorder.py` | ADR-018, ADR-021 |
| Harness de benchmarks (CUDA events, warmup ≥ 300 ms, mediana de 50, avisos de ruido) | `bench/` | ADR-009, ADR-015 |

Más de 1 500 tests (`pytest`) comparan cada kernel contra `torch.sparse` / float64, con casos
borde (filas vacías, una fila de 10⁵ vecinos, b = 1…32 bits, último warp parcial). La salida
bit-packed es **idéntica bit a bit** a la de CSR32.

## Hardware y datasets

RTX 3050 6 GB Laptop (GA107, sm_86, 20 SMs, L2 de 1.5 MB, **131.7 GB/s** teóricos, 50 W), en WSL2,
PyTorch 2.15 + CUDA 13.2. Detalle en [`AGENTS.md`](AGENTS.md).

| | n | nnz(A+I) | grado medio | F de entrada |
|---|---|---|---|---|
| ogbn-arxiv (simetrizado) | 169 343 | 2 484 941 | 13.7 | 128 |
| Reddit | 232 965 | 114 848 857 | 492 | 602 |

## Resultados

### 1. Kernel propio frente a cuSPARSE

Tiempo relativo al mejor de los algoritmos de cuSPARSE (menor que 1 = más rápido que cuSPARSE).
Fuentes: `results/spmm_arxiv_20261204-1942.csv` y `results/spmm_reddit_20261204-1956.csv`.

| F | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| arxiv, CSR32 propio | 1.05 | **0.96** | **0.90** | **0.94** |
| arxiv, `torch.sparse.mm` | 1.07 | 1.06 | 1.06 | 1.06 |
| Reddit, CSR32 propio | **0.94** | **0.98** | **0.99** | 1.00 |
| Reddit, `torch.sparse.mm` | 1.00 | 1.01 | 1.00 | 1.00 |

El kernel de la primera versión estaba 2.0× detrás con F = 32 en arxiv. La ablación (CSV
`results/ablation_csr_*`) muestra que el factor decisivo fue tener varias cargas de X en vuelo por
lane (U = 8); repartir un warp entre varias filas nunca ayudó.

![slowdown Reddit](results/plots/spmm_reddit_20261204-1956_slowdown.png)

### 2. Compresión de índices (bit-packed)

Tiempo bit-packed / CSR32 con el mismo kernel (solo cambia cómo se obtiene el índice). Fuentes:
`results/spmm_arxiv_20261204-2031.csv` y `results/spmm_reddit_20261204-2054.csv`.

| F | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| arxiv, b = 18 | 0.994 | 0.994 | 0.987 | 0.991 | 0.997 | 0.997 |
| Reddit, b = 18 | **0.982** | **0.983** | **0.980** | 0.990 | 0.995 | 0.995 |
| Reddit, b = 24 (alineado a byte) | 0.993 | 0.990 | 0.988 | 0.994 | 0.997 | 0.996 |
| Reddit, b = 32 (mismos bytes que CSR32) | 1.002 | 1.000 | 0.998 | 0.998 | 0.999 | 0.998 |

- Bytes por arista del formato en Reddit: CSR32 4.02, **bit-packed 2.27**, cuSPARSE (int32 +
  valores) 8.01.
- **Decodificar no cuesta nada medible:** b = 32 empata con CSR32, y el kernel de solo
  decodificación va a ~95 % del pico de memoria (`results/decode_reddit_20261204-2056.csv`).
- La ganancia es chica porque cada arista vuelve a leer una fila de X desde DRAM: con F = 32, los
  índices son ~3 % del tráfico.

![compresión Reddit](results/plots/spmm_reddit_20261204-2054_compression.png)

### 3. Localidad frente a compresión (reordenamientos)

Tiempo relativo a CSR32 con el orden original. Fuentes: `results/reorder_arxiv_20261204-2306.csv`
y `results/reorder_reddit_20261204-2322.csv`. La localidad es la distancia media |i − j| entre
vecinos, en % de n (al azar ≈ 33 %).

| | localidad (arxiv / Reddit) | arxiv F=16 / 32 / 64 / 128 | Reddit F=16 / 32 / 64 / 128 |
|---|---|---|---|
| original | 33.2 / 33.3 % | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| grado | 18.5 / 15.9 % | 0.83 / 0.88 / 0.91 / 0.94 | 0.72 / 0.83 / 0.87 / 0.91 |
| BFS | 10.4 / 14.4 % | 0.75 / 0.72 / 0.74 / 0.77 | 0.53 / 0.58 / 0.65 / 0.75 |
| RCM | 13.3 / 16.6 % | 1.08 / 0.99 / 0.85 / 0.81 | **0.49 / 0.57 / 0.64 / 0.73** |
| CM (RCM invertido) | 13.3 / 16.6 % | **0.73 / 0.70 / 0.72 / 0.75** | 0.50 / 0.60 / 0.67 / 0.76 |
| + bit-packed (Reddit, RCM) | | | 0.49 / 0.55 / 0.63 / 0.73 |

- **Reordenar ahorra 25–51 %; comprimir, 0.3–3.5 %.** Las dos cosas se suman, y la compresión
  rinde más con buena localidad.
- **RCM frente a CM en arxiv:** con localidad idéntica, nuestro kernel tarda 2.24 ms con RCM y
  1.51 ms con CM (F = 16). RCM deja las filas más pesadas al final del índice y esos bloques se
  despachan últimos (efecto de cola). cuSPARSE, que reparte el trabajo de forma balanceada, no
  cambia. En Reddit los hubs son mucho menos extremos y el efecto no aparece.

![reordenamientos Reddit](results/plots/reorder_reddit_20261204-2322_reorder.png)

### 4. GCN de 2 capas

Fuentes: `results/train_arxiv_20261204-2117.csv` (3 semillas, 500 épocas) y
`results/train_reddit_20261204-2235.csv` (1 semilla, 200 épocas; hidden 256 en los dos).

| | test (media) | ms/época | VRAM máxima |
|---|---|---|---|
| arxiv, `torch.sparse` | 69.16 % | 124.0 | 0.87 GB |
| arxiv, PyG `GCNConv` | 69.01 % | 129.2 | 0.90 GB |
| arxiv, **CSR32 propio** | **69.10 %** | **93.8** | 0.88 GB |
| arxiv, **bit-packed** | **69.10 %** | **93.7** | 0.89 GB |
| Reddit, cuSPARSE vía `torch.sparse` (backward simétrico) | 95.05 % | 2357 | 2.91 GB |
| Reddit, **CSR32 propio** | 95.05 % | 2355 | 2.45 GB |
| Reddit, **bit-packed** | 95.05 % | 2343 | **2.25 GB** |

El backward nativo de `torch.sparse.mm` **no entra en 6 GB con Reddit**: transpone Â en cada paso
(+6.5 GB y 31–59× más lento que el forward; el backward simétrico tarda lo mismo que un forward,
`results/backward_reddit_20261204-2334.csv`). Nuestro backward reutiliza el mismo kernel porque
Âᵀ = Â, y eso es lo que permite entrenar Reddit full-batch en esta GPU (ADR-020).

### 5. Roofline

![roofline](results/plots/roofline.png)

Todos los métodos quedan en ~0.45 FLOP/byte (modelo gather), sobre el techo de memoria. Con reuso
perfecto de X la intensidad subiría a ~4 FLOP/byte en arxiv y a ~63 en Reddit, casi en el punto de
quiebre (≈ 67): ese es el margen que explotan los reordenamientos.

## Conclusiones

1. En esta GPU, la SpMM de GNN está limitada por el ancho de banda de DRAM, y el tráfico dominante
   es releer filas de X, no leer la estructura del grafo.
2. Por eso, comprimir los índices a ⌈log₂ n⌉ bits reduce mucho la memoria (útil para que quepa el
   grafo y para entrenar) pero poco el tiempo, y decodificar no cuesta nada medible.
3. La palanca principal es la **localidad**: un reordenamiento barato (BFS o CM) da 25–50 %, y
   encima hace que la compresión rinda más.
4. Un kernel simple de un warp por fila puede igualar a cuSPARSE si mantiene suficientes cargas en
   vuelo, pero es sensible al orden en que aparecen las filas pesadas.

## Limitaciones

- Una sola GPU (laptop de 50 W bajo WSL2/WDDM) y dos datasets; solo float32.
- **Sin perfiles de hardware (Nsight Compute):** las explicaciones sobre reuso en L2 son
  inferencias, consistentes con el modelo de tráfico y con experimentos de control (como RCM
  contra CM), pero no se midieron con contadores.
- cuSPARSE sigue adelante en arxiv con F chico (bit-packed: 1.10× con F = 8 y 1.08× con F = 16) y
  en Reddit reordenado con F ≥ 64 (4–8 %).
- El kernel es sensible a dónde quedan las filas de mayor grado (efecto de cola); falta despachar
  las filas por grado descendente.
- La accuracy absoluta en arxiv (~69 %) es la de una GCN de 2 capas sin BatchNorm (la referencia
  de OGB de ~71.7 % usa 3 capas con BN); la comparación entre backends es relativa.
- No se implementó el gap encoding por bloques (compresión adaptativa); quedó en "Ideas futuras"
  (ADR-008, ADR-018).
- Los kernels de menos de 1 ms sufren interferencia intermitente de otros clientes de la GPU en
  Windows; se miden como el mejor de 5 rondas y todos los benchmarks avisan si hay ruido.

## Cómo reproducir

```bash
# Instalación (una vez) y entorno: ver AGENTS.md (venv con uv, PyTorch cu132, nvcc 13.2 de pip)
source scripts/env.sh
python -m pytest -q -m "not slow"                      # ~40 s; sin -m: incluye los datasets completos

python scripts/inspect_dataset.py reddit               # descarga, canonicaliza y cachea
python bench/bench_spmm.py --dataset reddit --feat 8 16 32 64 128 256
python bench/bench_ablation_csr.py --dataset arxiv
python bench/bench_decode.py --dataset reddit
python bench/bench_reorder.py --dataset reddit
python scripts/train_gcn.py --dataset arxiv --seeds 0 1 2
python scripts/train_gcn.py --dataset reddit --backends csr32 bitpacked torch_sparse_sym --seeds 0 --epochs 200
python scripts/plot_results.py --all                   # todos los PNG de results/plots/ desde los CSV
```

Cada CSV guarda la GPU, las versiones y el commit con el que se generó.
