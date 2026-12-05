# ROADMAP

Cada tarea es pequeña (≤ ~1–2 h) y tiene un criterio de **Hecho** verificable.
Marca `- [x]` al completar y anota la fecha y la sesión. Las decisiones van en `docs/DECISIONS.md`.

---

## Fase 0 — Entorno y scaffolding ✅ (sesión 1, 2026-12-04)

- [x] 0.1 Detectar hardware/entorno y registrarlo (hoy en docs/SETUP.md). **Hecho:** tabla de hardware completa; `python scripts/env_report.py` lo reproduce.
- [x] 0.2 Elegir `-arch` y versiones (ADR-002, ADR-003). **Hecho:** ADRs escritos.
- [x] 0.3 Estructura de carpetas, `pyproject.toml`, `.gitignore`, venv fuera de OneDrive. **Hecho:** árbol como en docs/SETUP.md.
- [x] 0.4 Documentación del proyecto: ROADMAP.md y docs/DECISIONS.md (ADRs).
- [x] 0.5 Extensión trivial JIT (`csrc/trivial_kernel.cu`) + `tests/test_env.py`. **Hecho:** `pytest tests/test_env.py` pasa y `compiled_arch()==860`.
- [x] 0.6 `git init` + primer commit.
- [x] 0.7 Repo de trabajo movido a `~/proyectos/gnn-spmm-compressed` + script local (fuera del repo público) que lo copia a un espejo en OneDrive (ADR-011). **Hecho:** el sync imprime HEAD igual en ambos.

## Fase 1 — Datos, simetrización, normalización, CSR y referencia ✅ (sesión 2, 2026-12-04)

- [x] 1.1 `src/gnnspmm/data.py::load_arxiv()` → `Graph` (n, rowptr int64, col int32, X float32, y, splits). Simetrizar (A ∪ Aᵀ), quitar duplicados y self-loops originales, columnas ordenadas por fila. **Hecho:** test que verifica simetría (`A == A.T` en scipy), sin duplicados, columnas ordenadas, n=169 343, y que los splits de OGB tienen el tamaño oficial. ✔ nnz(A) = 2 315 598 (= `ToUndirected` de PyG).
- [x] 1.2 Caché en disco de los CSR procesados (`$GNNSPMM_DATA/processed/*.npz`). **Hecho:** la segunda carga de arxiv es < 2 s y da arrays idénticos (hash). ✔ 0.16 s arxiv, 2.1 s Reddit (`<name>_v1.npz`, `CACHE_VERSION`).
- [x] 1.3 `load_reddit()` con verificación explícita (no asumir): ¿simétrico? ¿self-loops? ¿duplicados? Registrar el resultado en DECISIONS (ADR-005) y la normalización aplicada. Pico de RAM medido. **Hecho:** script `scripts/inspect_dataset.py reddit` imprime n, nnz, simetría, #self-loops, #duplicados, histograma de grado; resultado anotado en ADR-005. ✔ simétrico, 0 self-loops, 0 duplicados; pico 4.32 GiB.
- [x] 1.4 Normalización `Â = D^{-1/2}(A+I)D^{-1/2}`: `add_self_loops()` y `dinv` (float32). **Hecho:** test con grafo de juguete hecho a mano (4–5 nodos) cuyo Â se calcula a mano. ✔ `src/gnnspmm/norm.py`.
- [x] 1.5 Referencia `torch.sparse`: `ref_spmm(graph, X)` con CSR (`torch.sparse_csr_tensor`, valores explícitos) y una versión densa para grafos pequeños. **Hecho:** test de juguete donde `ref_spmm == Â_dense @ X` (tol 1e-6); en arxiv corre en GPU. ✔ `src/gnnspmm/reference.py` (índices int32 por defecto).
- [x] 1.6 Generadores de grafos de prueba (`tests/graphs.py`): filas vacías, grado 1, una fila con ≥ 10⁵ vecinos, estrella, camino, aleatorio (power-law). **Hecho:** fixtures de pytest reutilizables para todas las fases. ✔ `tests/graphs.py` + `tests/conftest.py`.

## Fase 2 — Kernel CSR de 32 bits propio + harness de benchmark ✅ (sesión 2, 2026-12-04)

- [x] 2.1 `csrc/spmm_csr.cu`: kernel warp-por-fila, valores implícitos (patrón binario de A+I, normalización como escalado de filas; ADR-006). Cada lane procesa columnas de features (F en múltiplos de 32 con `float`/`float4`). **Hecho:** tests vs. `ref_spmm` (rtol=1e-5, atol=1e-5) en juguete + casos borde + arxiv con F ∈ {1, 31, 32, 64, 128, 602}. ✔ sesión 2: `csrc/spmm_csr.cu` + `src/gnnspmm/spmm.py`; también Reddit F=64 (test lento).
- [x] 2.2 Variante con valores explícitos (float32 por arista) para comparar 1:1 con cuSPARSE. **Hecho:** tests pasan; el mismo harness corre ambas. ✔ sesión 2: `spmm_csr_values` (mismo kernel, flag de template). El harness de la 2.4 las corre por igual con la firma `f(DeviceCSR, X)`.
- [x] 2.3 Wrapper de cuSPARSE SpMM (`cusparseSpMM`, CSR, `CUSPARSE_SPMM_CSR_ALG2` y default). **Hecho:** test de correctitud + aparece en el benchmark. ✔ sesión 2: `csrc/spmm_cusparse.cu` + `gcn_aggregate_cusparse(A, X, alg)`, con los 4 algoritmos testeados (default, CSR_ALG1–3). Aparece en el benchmark cuando exista el harness (2.4).
- [x] 2.4 `bench/harness.py`: CUDA events, warmup (≥10), mediana de N (≥50), semilla fija, flush opcional de L2 entre repeticiones, CSV con metadatos (`envinfo.env_metadata()`: GPU, commit, versiones). **Hecho:** `python bench/bench_spmm.py --dataset arxiv` escribe `results/spmm_arxiv_<fecha>.csv`. ✔ sesión 2: `results/spmm_arxiv_20261204-1827.csv`.
- [x] 2.5 Métricas: bytes/arista (índices, valores, rowptr), GB/s efectivo con un modelo de tráfico documentado (bytes mínimos: rowptr + índices + X leído una vez + Y escrito), % del pico teórico. **Hecho:** columnas en el CSV + fórmula documentada en docs/SETUP.md. ✔ sesión 2: `bench/metrics.py` (modelos min y gather), `results/spmm_arxiv_20261204-1837.csv`.
  - **Nota (sesión 2):** reportar **dos** modelos de tráfico. (a) Mínimo (X leído una vez, ADR-009). (b) **Gather**: nnz·F·4 por las filas de X + índices + Y. En arxiv/Reddit X ≫ L2 (1.5 MB), así que el régimen real se parece a (b); con (b), cuSPARSE ya da ~120–131 GB/s en arxiv.
- [x] 2.6 `scripts/plot_results.py` que genere gráficos desde los CSV. **Hecho:** PNG en `results/plots/` generado solo a partir del CSV. ✔ sesión 2: `results/plots/spmm_<dataset>_<fecha>_{time,slowdown,gbs}.png`; `--all` regenera todo.
- [x] 2.7 Benchmark base en Reddit (F = 32, 64, 128, 256): propio vs. cuSPARSE vs. `torch.sparse.mm`. **Hecho:** CSV + gráfico + entrada en las notas de sesión con los números. ✔ sesión 2: `results/spmm_reddit_20261204-1908.csv` + `results/plots/spmm_reddit_20261204-1908_*.png`.
- [x] 2.8 Optimizar el kernel CSR32 para F < 128 (ADR-013): hoy, con F = 32 en la ruta float4, trabajan 8 de 32 lanes y quedamos 2× más lentos que cuSPARSE en arxiv. Opciones: varias filas por warp (F/4 lanes por fila), sub-warps con `__shfl_sync` de máscara parcial, o la ruta escalar cuando F ≤ 64. **Hecho:** csr32_binary ≤ 1.1× el mejor cuSPARSE en arxiv **y** en Reddit para F ∈ {32, 64, 128, 256} (CSV), sin romper los tests ni empeorar Reddit con F ≥ 64 (hoy 0.98–1.00×). *Contexto (sesión 2):* en Reddit (grado mediano 230) estamos a la par o adelante con F ≥ 64 y 1.16× con F = 32. En arxiv (grado mediano 6) estamos 2.0× con F = 32. Hay dos causas que se suman: lanes ociosos en la ruta float4 cuando F < 128, y filas cortas, donde un warp por fila desperdicia la mayoría de los 32 lanes que cargan `col`. *Agregada en la sesión 2; debe ir antes de la Fase 3 para que la comparación bit-packed vs. CSR32 sea justa.* ✔ sesión 2 (ADR-017): relativo al mejor cuSPARSE, arxiv 1.05/0.96/0.90/0.94 y Reddit 0.95/0.98/0.99/1.00 (`spmm_{arxiv,reddit}_20261204-{1942,1956}.csv`).

## Fase 3 — A: CSR con índices bit-packed ✅ (sesión 2, 2026-12-04)

- [x] 3.1 Empaquetador en CPU (numpy vectorizado): `pack_bits(col, b)` / `unpack_bits` (formato ADR-007). **Hecho:** round-trip exacto en tests (b = 1…32, incluyendo índices que cruzan el límite entre palabras). ✔ sesión 2: `src/gnnspmm/formats/bitpacked.py`; Reddit A+I 438.1 → 246.4 MiB, empaquetado en 15 s.
- [x] 3.2 Kernel `spmm_bitpacked.cu`: warp por fila; cada lane decodifica un índice con lectura de 64 bits (2 palabras) + shift + máscara, luego `__shfl_sync` para difundirlo. **Hecho:** tests vs. referencia (juguete, bordes, arxiv) con la misma tolerancia que 2.1. ✔ sesión 2: el kernel compartido `csrc/spmm_kernel.cuh` con `BitIndex` (ADR-019); salida idéntica bit a bit a CSR32.
- [x] 3.3 Decodificador device-only (kernel que solo desempaqueta a int32) para aislar el costo del decode. **Hecho:** igualdad exacta con `col`. ✔ sesión 2: `bitunpack`; decode exacto en arxiv/Reddit; `results/decode_*`.
- [x] 3.4 Benchmark A en arxiv y Reddit vs. CSR32 propio, cuSPARSE y torch.sparse. **Hecho:** CSV + gráficos (tiempo, GB/s, bytes/arista) y conclusión de 3–5 líneas en las notas de sesión. ✔ sesión 2: `results/spmm_{arxiv_20261204-2031,reddit_20261204-2054}.csv` + plots `_compression`/`_bytes`; conclusión en las notas de sesión y ADR-019.
- [x] 3.5 (Opcional) Variante con anchos alineados (b ∈ {16, 24, 32}) para medir el costo de las lecturas desalineadas. **Hecho:** fila extra en el CSV. ✔ sesión 2: b = 24 y b = 32 (b = 16 no aplica: n > 2¹⁶ necesita ≥ 18 bits).

## Fase 4 — D: extensión de PyTorch + autograd + GCN

- [x] 4.1 `torch.autograd.Function` `CompressedSpMM` (forward = kernel; backward = mismo kernel porque Âᵀ = Â). **Hecho:** `torch.autograd.gradcheck` en float64 sobre un grafo de juguete (requiere instanciación double del kernel o comparación del grad contra la referencia en float32). ✔ sesión 2: `src/gnnspmm/autograd.py` (SymmetricAggregate). gradcheck float64 del wiring + grads de csr32/bitpacked = autograd nativo de torch.sparse en float32 (grafos chicos y arxiv).
- [x] 4.2 Clase `GCN` de 2 capas (orden XW→ÂXW, dropout, ReLU) con backend seleccionable: `torch_sparse` | `csr32` | `bitpacked`. **Hecho:** un forward con cada backend da las mismas logits (tol 1e-4). ✔ sesión 2: `src/gnnspmm/models.py` (GCN con init glorot igual a GCNConv, Aggregator, PyGGCN). Logits y grads iguales entre backends (tol 1e-4).
- [x] 4.3 `scripts/train_gcn.py` para arxiv (splits OGB, semilla fija, 3 semillas). **Hecho:** accuracy de test de cada backend dentro de ±0.5 pp de la referencia (`torch.sparse` y PyG `GCNConv` con `adj_t`), ~71 % esperado. ✔ sesión 2: `results/train_arxiv_20261204-2117.csv`. Test (3 semillas): csr32 = bitpacked 69.10 %, torch_sparse 69.16 %, PyG 69.01 % → Δ −0.06 / +0.10 pp. ~69 % y no ~71 %: 2 capas sin BatchNorm (el 71.7 % de OGB es de 3 capas con BN) y 500 épocas casi sin converger. 1.32× más rápido por época (93.8 frente a 124.0 ms).
- [x] 4.4 Entrenar en Reddit full-batch. **Hecho:** accuracy de test registrada (~93–95 % esperado), tiempo por epoch, `max_memory_allocated`; cabe en 6 GB (ver ADR-004). ✔ sesión 2: `results/train_reddit_20261204-2235.csv`, 200 épocas: test **95.05 %** en csr32, bitpacked y torch_sparse_sym (misma trayectoria); 2.34–2.36 s/época; pico 2.25 (bitpacked) / 2.45 (csr32) / 2.91 GB (torch_sparse_sym). El autograd nativo de torch.sparse no entra en 6 GB (ADR-020).
- [ ] 4.5 (Opcional) `setup.py` / build AOT. **Hecho:** `pip install -e .` compila las extensiones.

## Fase 5 — B (reducida): reordenamientos y localidad vs. compresión ✅ (sesión 2, 2026-12-04)

*Reducida en la sesión 2 a pedido del usuario (ADR-018): el gap encoding por bloques pasó a "Ideas futuras". Se mantiene el experimento que separa el efecto de la localidad del de la compresión, con dos formatos en lugar de tres.*

- [x] 5.1 Reordenamientos `original | degree | bfs | rcm` (`scipy.sparse.csgraph.reverse_cuthill_mckee`) como permutaciones aplicadas a A, X, y, splits. **Hecho:** test de que la SpMM y la GCN son equivariantes a la permutación (resultado permutado == resultado del grafo permutado). ✔ sesión 2: `src/gnnspmm/reorder.py`; equivarianza de SpMM (CPU) y de GCN (csr32/bitpacked, GPU).
- [x] 5.2 Métrica de localidad independiente del kernel: distancia media |i−j| por arista, ancho de banda de la matriz y, opcionalmente, reuso de X estimado con una ventana del tamaño de L2. **Hecho:** columnas en el CSV del experimento, calculadas en CPU. ✔ sesión 2: `reorder.locality` → columnas `mean_dist`, `median_dist`, `p90_dist`, `bandwidth`, `mean_dist_frac` en `results/reorder_*.csv` (sin la estimación de reuso en L2, que era opcional).
- [x] 5.3 Experimento 4 órdenes × 2 formatos: (a) CSR32 (solo localidad) y (b) bit-packed (localidad + compresión fija), en arxiv y Reddit, con F ∈ {8 o 16, 32, 64, 128}. **Hecho:** CSV + tabla en las notas de sesión + gráfico. El efecto de la localidad = Δ en CSR32 entre órdenes; el de la compresión = Δ entre formatos con orden fijo. ✔ sesión 2 (ADR-021): `results/reorder_{arxiv_20261204-2306,reddit_20261204-2322}.csv` + plots `_reorder`/`_locality`. Se agregó el orden `cm` (RCM invertido) para separar localidad de orden de planificación.

## Fase 6 — Análisis, Nsight Compute y README ✅ (sesión 2, 2026-12-04; 6.1 omitida)

- [ ] ~~6.1~~ *(omitida por decisión del usuario, ADR-022; queda como trabajo futuro)* Perfiles `ncu` de los 4–5 kernels en Reddit (F=128): DRAM throughput, L2 hit rate, ocupación, warp stall reasons. **Hecho:** resumen en `results/ncu_summary.csv` + notas en DECISIONS/LOG.
- [x] 6.2 Modelo roofline simple (intensidad aritmética vs. pico de BW). **Hecho:** gráfico en `results/plots/`. ✔ sesión 2: `results/plots/roofline.png` (`plot_roofline`; intensidad con el modelo gather, pico FP32 calculado, línea de reuso perfecto de X).
- [x] 6.3 Gráficos finales reproducibles (`scripts/plot_results.py --all`). **Hecho:** todos los PNG se regeneran desde los CSV. ✔ sesión 2: `--all` regenera los 30 PNG (verificado: sin huérfanos).
- [x] 6.4 `README.md` con motivación, formatos, resultados, conclusiones y limitaciones. **Hecho:** README revisado; todos los números citados existen en `results/`. ✔ sesión 2: `README.md`; cada número cita su CSV (se agregó `bench_torch_backward.py` para el que faltaba).

---

## Ideas futuras

- **Despachar las filas en orden de grado descendente** (arreglo de indirección `row_order` en el kernel, "el trabajo más largo primero"): elimina la sensibilidad del kernel al lugar donde el grafo pone sus hubs (arxiv: RCM 2.24 ms contra CM 1.51 ms con la misma localidad, ADR-021). Alternativa: particionar las filas muy largas entre varios warps.
- **Con buena localidad y F ≥ 64, cuSPARSE nos pasa por 4–8 % en Reddit** (ADR-021): investigar con Nsight qué reuso aprovecha (¿tiling de filas?).
- **Gap encoding por bloques de 32 (estilo PForDelta) con prefix sum intra-warp** (antes tareas 5.2, 5.3 y 5.6; diseño en ADR-008). Ver ADR-018: se pospuso para acortar el proyecto. Con un reordenamiento que agrupe vecinos (RCM/BFS), los gaps se achican y la compresión adaptativa debería superar a los 18 bits fijos.
- Elias-Fano por fila (acceso aleatorio + compresión cercana al óptimo para listas ordenadas).
- Features en INT8/FP16 con escalado por fila (reduce el tráfico de X, que domina cuando F es grande).
- Grafos más grandes que la VRAM: ogbn-products (2.4M nodos), ogbn-papers100M con streaming por particiones; ahí la compresión decide si cabe o no.
- Fusión SpMM + GEMM (ÂXW en un kernel) y SpMM con múltiples vectores en bloques de filas (row-tiling en shared memory).
- Reordenamientos más agresivos: Rabbit order, METIS/particionamiento, Gorder.
- Comparar con formatos de la literatura (CSR5, Merge-path SpMM, GE-SpMM, Sputnik).
