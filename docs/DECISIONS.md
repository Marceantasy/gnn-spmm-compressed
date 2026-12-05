# DECISIONS (registro tipo ADR)

Formato: **ADR-NNN — Título** · Fecha · Estado (Aceptada / Propuesta / Reemplazada por ADR-XXX).
Contexto → Decisión → Alternativas → Consecuencias. No borrar entradas: si cambian, se marcan como reemplazadas.

---

## ADR-001 — Ubicación del repo y de los artefactos pesados
**Fecha:** 2026-12-04 · **Estado:** Reemplazada por ADR-011 (la ubicación del repo; lo demás sigue vigente)

**Contexto.** El directorio de trabajo está en `C:\Users\<usuario>\OneDrive\Desktop\proyectos` (montado en WSL2 como `/mnt/c/...`). El acceso de WSL a `/mnt/c` pasa por 9P (es lento con miles de archivos), y OneDrive sincroniza todo lo que hay dentro, incluidos los GB de torch y de los datasets.

**Decisión.** El repo (código + docs + `results/`) vive en `proyectos/gnn-spmm-compressed/`. Todo lo pesado va al filesystem ext4 de WSL, fuera de OneDrive:
- venv: `~/.venvs/gnn-spmm`
- datasets: `$GNNSPMM_DATA` (por defecto `~/data/gnnspmm`)
- caché de compilación JIT: `~/.cache/torch_extensions/py312_cu132/`
- CUDA_HOME shim: `~/.local/cuda-13.2-pip` (ADR-003)

**Alternativas.** (a) Todo dentro del repo en OneDrive: sincronizaría GB y sería lento. (b) Mover el repo a `~/`: más rápido y sin riesgo de que OneDrive toque `.git`, pero el usuario eligió este directorio.

**Consecuencias.** `git status` y los imports en `/mnt/c` son algo lentos. Hay riesgo de que OneDrive bloquee archivos de `.git` (ver Gotchas). Si molesta, mover el repo a `~/proyectos/` y dejar ahí un clon.

---

## ADR-002 — Arquitectura objetivo `sm_86` y flags de nvcc
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Contexto.** La GPU es una NVIDIA GeForce RTX 3050 6GB Laptop GPU (GA107, Ampere), con compute capability **8.6**.

**Decisión.** Compilar solo para `-gencode=arch=compute_86,code=sm_86` (`TORCH_CUDA_ARCH_LIST=8.6`, `GNNSPMM_ARCH=86`). Los flags comunes son `-O3 -lineinfo`. **Sin `--use_fast_math`**, porque activa FTZ y división/sqrt aproximadas. Eso ensuciaría la comparación contra la referencia y no aporta nada en kernels limitados por memoria.

**Alternativas.** Fat binary (sm_80, sm_86, sm_89, PTX): compila más lento y aquí no hace falta. Para otra GPU basta con cambiar `GNNSPMM_ARCH`.

**Consecuencias.** `tests/test_env.py` verifica que `__CUDA_ARCH__ == 860` y que la capability del dispositivo coincide con `GNNSPMM_ARCH`. En otra GPU ese test falla a propósito.

---

## ADR-003 — Toolchain: PyTorch 2.15.0+cu132 y CUDA 13.2 desde wheels de pip (sin sudo)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Contexto.** El driver de Windows es 610.91 y soporta hasta CUDA 13.3. En WSL no había `nvcc` ni PyTorch, y el usuario no tiene sudo sin contraseña. Wheels disponibles: `torch 2.15.0+cu132` y `+cu134` (cu134 exige un driver con CUDA ≥ 13.4).

**Decisión.**
- `torch==2.15.0` desde `https://download.pytorch.org/whl/cu132`.
- nvcc desde pip, con **las tres piezas fijadas a 13.2**: `nvidia-cuda-nvcc==13.2.*`, `nvidia-nvvm==13.2.*`, `nvidia-cuda-crt==13.2.*`.
- `scripts/setup_cuda_home.sh` arma un `CUDA_HOME` shim en `~/.local/cuda-13.2-pip`: symlinks a `site-packages/nvidia/cu13/{bin,include,nvvm}`, un `lib64/` y nombres `.so` sin versión.
- Python 3.12.3 (sistema), venv administrado con `uv`.

**Alternativas.** (a) `sudo apt install cuda-toolkit-13-2` desde el repo `wsl-ubuntu` de NVIDIA: es lo canónico y trae `ncu`/`nsys`, pero requiere sudo. Queda como plan B y para la Fase 6. (b) torch cu134: no corre con este driver. (c) conda: un gestor más sin ventajas claras.

**Consecuencias.** El nvcc coincide exactamente con el CUDA de torch (13.2), así que no aparecen avisos de versión. Hay que hacer `source scripts/env.sh` en cada sesión. **Nsight Compute no viene en pip**: hará falta instalarlo aparte para la Fase 6 (ver Gotchas).

---

## ADR-004 — Reddit full-batch cabe en 6 GB de VRAM, con condiciones
**Fecha:** 2026-12-04 · **Estado:** Aceptada (verificada en la tarea 4.4, con la salvedad de ADR-020 sobre la referencia)

**Contexto.** Reddit (PyG) tiene n = 232 965, E ≈ 114.6 M aristas dirigidas, F = 602 y 41 clases. La VRAM es de 6 GB, de los cuales ~5.3 GB quedan utilizables con Windows/WDDM. La RAM de WSL es de 7.7 GB (el host tiene 15.6 GB).

**Estimación (float32, nnz ≈ 114.85 M con self-loops):**

| Tensor | Tamaño |
|---|---|
| `col` int32 | 459 MB |
| valores float32 (solo baselines) | 459 MB |
| `col` bit-packed (18 bits) | 258 MB |
| X (n × 602) | 561 MB |
| una activación n × 256 | 239 MB |
| mensajes de `GCNConv` con `edge_index` (E × 256) | **117 GB ❌** |

**Decisión.** Entrenar Reddit full-batch en la GPU con hidden = 256 (bajar a 128 si hay OOM), en orden XW → Â(XW) para que la SpMM opere en 256 dimensiones y no en 602. **La referencia debe usar SpMM disperso** (`torch.sparse` CSR, o PyG `GCNConv` con `adj_t` disperso y `normalize=False`), **nunca la ruta scatter con `edge_index`**. Total estimado: ~2.5 GB con nuestros kernels y ~3.5 GB con la referencia `torch.sparse` (índices + valores).

**Alternativas, si no cabe:** hidden 128; `col` de la referencia en int32; mini-batch con muestreo de vecinos (cambia el problema, solo como último recurso).

**Consecuencias.** **El cuello de botella real es la RAM del host durante el preprocesamiento** (edge_index int64 = 1.8 GB más copias). Mitigación: `.wslconfig` con `memory=12GB` y `swap=16GB` (creado el 2026-12-04) y un preprocesamiento cuidadoso con int32 y scipy CSR, en caché (tarea 1.2). **Medido (sesión 2):** pico de 4.32 GiB de RSS al procesar Reddit (ADR-005).

---

## ADR-005 — Carga, simetrización y canonicalización de datasets
**Fecha:** 2026-12-04 · **Estado:** Aceptada (verificada en la tarea 1.3; las fuentes concretas, en ADR-012)

**Decisión.** Un único pipeline idempotente para todo grafo:
1. Construir A binaria (sin pesos).
2. **Simetrizar**: A ← A ∪ Aᵀ. arxiv es dirigido; en Reddit **se verifica y se registra** si ya venía simétrico, pero el paso se aplica igual.
3. Quitar duplicados y los self-loops originales, y después **añadir I exactamente una vez** (self-loops explícitos en el CSR).
4. Columnas ordenadas de forma ascendente dentro de cada fila (requisito para el gap encoding).
5. Guardar `rowptr` int64, `col` int32, X float32 contiguo, y e índices de split (caché `processed/<name>_v<CACHE_VERSION>.npz`). `dinv` = (deg(A+I))^{-1/2} float32 se deriva al usarlo (`norm.gcn_dinv`).

Fuentes: arxiv con `ogb.nodeproppred.NodePropPredDataset` (split oficial por año); Reddit con `torch_geometric.datasets.Reddit` (máscaras train/val/test incluidas). Raíz: `$GNNSPMM_DATA`.

**Hallazgos (tarea 1.3, sesión 2, 2026-12-04; `python scripts/inspect_dataset.py <name> --rebuild`):**

| | arxiv | Reddit |
|---|---|---|
| n | 169 343 | 232 965 |
| aristas dirigidas de entrada | 1 166 243 | 114 615 892 |
| ¿simétrico de entrada? | **no** | **sí** (A == Aᵀ exacto) |
| self-loops / duplicados | 0 / 0 | 0 / 0 |
| pesos ≠ 1 en el npz | — | 0 |
| nnz(A) canónico | 2 315 598 | 114 615 892 (= `edge_index` de PyG) |
| nnz(A+I) | 2 484 941 | 114 848 857 |
| grado min / mediana / media / max | 1 / 6 / 13.7 / 13 161 | 1 / 230 / 492.0 / 21 657 |
| nodos aislados | 0 | 0 |
| splits train/valid/test | 90 941 / 29 799 / 48 603 | 153 431 / 23 831 / 55 703 |
| pico de RSS del preprocesamiento | 0.27 GiB | **4.32 GiB** (72 s) |

En Reddit la simetrización y la deduplicación no cambian nada (se aplican igual, por idempotencia). **Normalización aplicada en ambos:** Â = D^{-1/2}(A+I)D^{-1/2}, con I agregada una vez (`norm.add_self_loops`) y `dinv` = deg(A+I)^{-1/2} en float32 (calculado en float64). Ningún nodo queda con grado 0 en A+I.

**Implementación:** `data.canonicalize_edges` codifica cada arista como una clave int64 `u·n+v`, la ordena in-place y deduplica; devuelve además las estadísticas de la entrada (`Graph.stats`). Self-loops y `dinv` **no** se guardan en la caché: se derivan en la tarea 1.4 (`norm.py`).

**Consecuencias.** Como Â es simétrica, el backward usa el mismo kernel. Los tests comprueban simetría, que no haya duplicados, el orden de las columnas y la diagonal completa.

---

## ADR-006 — Normalización como escalado de filas, con valores implícitos
**Fecha:** 2026-12-04 · **Estado:** Aceptada (la variante concreta se decide midiendo en la Fase 2)

**Contexto.** Â = D^{-1/2}(A+I)D^{-1/2}. Guardar un float32 por arista (4 B) anularía la ganancia de comprimir los índices (32 → 18 bits).

**Decisión.** Los kernels propios guardan **solo el patrón** de A+I y calculan Y = D^{-1/2} · (A+I) · (D^{-1/2} X):
- Variante P (por defecto): pre-escalar X' = dinv ⊙ X, hacer una SpMM binaria y escalar la salida al final con `dinv[i]`.
- Variante G: leer `dinv[j]` por arista dentro del kernel. Son 932 KB, que caben en los 1.5 MB de L2, pero compiten con X por la caché.

Los baselines (cuSPARSE, `torch.sparse`) reciben valores explícitos. Además se mide nuestro CSR32 con valores explícitos (tarea 2.2) para comparar 1:1.

**Consecuencias.** Bytes por arista: se reportan **con y sin valores**. La función autograd es la misma en forward y backward.

---

## ADR-007 — Formato de bit-packing (Parte A)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Decisión.**
- `b = max(1, ⌈log₂ n⌉)` = `(n-1).bit_length()`. arxiv (n = 169 343) → **18 bits**; Reddit (n = 232 965) → **18 bits**, es decir 2.25 B/arista frente a 4 B (−43.75 % en índices).
- Un único flujo de bits global, **LSB-first**, en palabras `uint32` little-endian. El índice k ocupa los bits `[k·b, k·b + b)`.
- `rowptr` no cambia: son offsets en *aristas* (int64), y el offset en bits de la fila i es `rowptr[i]·b`.
- El arreglo de palabras se rellena con **2 palabras extra a cero**, así que leer `w[q]` y `w[q+1]` nunca se sale de rango.
- Decodificación: `q = (k·b) >> 5`, `s = (k·b) & 31`, `v = ((u64(w[q+1]) << 32 | w[q]) >> s) & ((1u << b) - 1)`. Son dos cargas de 32 bits, porque no hay alineación de 64 bits garantizada.
- Kernel: un warp por fila. Cada lane decodifica un índice de un bloque de 32 y lo difunde con `__shfl_sync` mientras se acumulan las columnas de features.

**Alternativas.** (a) Alinear cada fila a una palabra: desperdicia ≤ 31 bits por fila y simplifica el direccionamiento. (b) Chunks de 32 índices = exactamente `b` palabras (alineado por warp): es el layout natural de la Parte B. (c) 24 bits alineados a byte (3 B): más simple y peor compresión. (c) se puede medir en la tarea 3.5.

**Consecuencias.** La compresión es exacta en ⌈log₂ n⌉ bits. Los índices que cruzan el límite de palabra son el caso que más hay que testear.

**Implementación en CPU (tarea 3.1, `src/gnnspmm/formats/bitpacked.py`).** Como 32 índices consecutivos ocupan exactamente `b` palabras, y dentro del bloque la palabra y el shift de la posición j son fijos, `pack_bits`/`unpack_bits` hacen 32 operaciones enteras vectorizadas sobre todos los bloques (sin `np.add.at` ni sumas en float). Se verifican contra una referencia que usa un entero de Python como flujo de bits, para b = 1…32, y con la fórmula de decodificación de arriba índice por índice. Reddit (A+I, 114.8 M índices): 438.1 → 246.4 MiB, en 15 s.
**Para el kernel (3.2):** con b = 32, `(1u << b) - 1` es comportamiento indefinido en C++/CUDA (shift ≥ ancho del tipo). La máscara se calcula en 64 bits (`(1ull << b) - 1`) o se especializa b = 32. Con nuestros datos b = 18, pero los tests cubren b = 1…32.

---

## ADR-008 — Gap encoding por bloques (Parte B)
**Fecha:** 2026-12-04 · **Estado:** Pospuesta por ADR-018 (el borrador queda como referencia para "Ideas futuras")

**Borrador.** Por fila, sobre las columnas ordenadas, bloques de 32 vecinos:
- El primer valor del bloque es un gap respecto del último valor del bloque anterior. En el primer bloque de la fila es el valor absoluto, o el gap desde `i` con zigzag (a decidir midiendo bits/arista).
- Ancho por bloque `w = bits(max gap)`, guardado en `uint8`. Un bloque ocupa exactamente `w` palabras `uint32` (32 × w bits). Offset de palabra por bloque (o por fila más un prefijo de anchos).
- Decodificación: cada lane extrae su gap, aplica un prefix sum intra-warp con `__shfl_up_sync` (5 pasos) y suma la base del bloque.
- El último bloque, incompleto, se rellena con gaps 0, que se ignoran por longitud.
- Excepciones/patching de PForDelta: fuera de alcance al principio; los bloques con un outlier pagan el ancho completo.

---

## ADR-009 — Metodología de benchmarks y tolerancias
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Decisión.**
- Tiempos con `torch.cuda.Event`: **warmup ≥ 10 iteraciones y ≥ 300 ms** (desde la sesión 2, ver ADR-015), **mediana de 50** (configurables), semilla 0, misma entrada para todos los métodos y reporte de p10/p90 además de la mediana.
- Flush opcional de L2 (escribir un buffer de 2× L2 = 3 MB) entre repeticiones; se registra si se usó.
- Cada CSV de `results/` incluye `gnnspmm.envinfo.env_metadata()`: GPU, CC, SMs, L2, BW pico, versiones de torch/CUDA y `git_commit` (marcado `-dirty` si hay cambios sin commit).
- GB/s efectivo = bytes mínimos / tiempo, con bytes mínimos = `rowptr` + índices (formato) + valores (si los hay) + n·F·4 (X leído una vez) + n·F·4 (Y escrito). El % se calcula sobre **131.7 GB/s** (ver la tabla de hardware de docs/SETUP.md). **Ampliado en la sesión 2 (tarea 2.5):** también se reporta el modelo *gather* (nnz·F·4 por X), que es el régimen real cuando X ≫ L2. Ver la sección de metodología en docs/SETUP.md y ADR-015.
- Tolerancias frente a `torch.sparse.mm` en float32: grafos de juguete `rtol=1e-5, atol=1e-6`; datasets reales `rtol=1e-4, atol=1e-5` (el orden de suma difiere y los grados de Reddit llegan a miles). Decodificadores: igualdad exacta.

---

## ADR-010 — Convenciones de tipos y layout
**Fecha:** 2026-12-04 · **Estado:** Aceptada

- `rowptr`: int64 (n + 1 entradas, costo despreciable). `col`: int32 (n < 2³¹). Features: float32 row-major contiguo `[n, F]`.
- Los kernels reciben punteros crudos y dimensiones; las validaciones (`TORCH_CHECK`) van en el wrapper C++.
- Se lanza siempre en `c10::cuda::getCurrentCUDAStream()`, seguido de `C10_CUDA_KERNEL_LAUNCH_CHECK()`.

---

## ADR-011 — Repo de trabajo en `~/`, espejo en OneDrive al cierre de cada sesión
**Fecha:** 2026-12-04 · **Estado:** Aceptada (pedido del usuario)

**Contexto.** Trabajar sobre `/mnt/c` (9P + OneDrive) hace lentos git, los imports y la compilación JIT, y OneDrive puede bloquear archivos de `.git`. Aun así, el usuario quiere tener el proyecto en su carpeta de OneDrive.

**Decisión.**
- **Repo de trabajo (fuente de verdad):** `~/proyectos/gnn-spmm-compressed` (ext4). Todo se edita, compila, testea y commitea ahí.
- **Espejo:** `/mnt/c/Users/<usuario>/OneDrive/Desktop/proyectos/gnn-spmm-compressed`, que se actualiza **al final de cada sesión** con un script local de sincronización (no incluido en el repo público). Es un `rsync -a --delete` que incluye `.git`.
- Protecciones del script: (1) se niega a correr si hay cambios sin commit, para que el espejo siempre corresponda a un commit; (2) aborta si en el espejo hay archivos modificados después del último sync (`.sync_stamp`), para no pisar ediciones hechas en OneDrive; (3) al final verifica que el `HEAD` de ambos coincida.

**Alternativas.** (a) Seguir en OneDrive: lento y con riesgo para `.git`. (b) Un remoto git bare en OneDrive con `git push`: más "git-correcto", pero el usuario pidió tener la carpeta con todo. (c) Symlink: OneDrive no sigue symlinks de WSL.

**Consecuencias.** **El espejo es de solo lectura en la práctica**: no editar ahí, porque se sobrescribe (salvo que la protección 2 lo detecte). Los artefactos pesados siguen fuera de ambos (ADR-001). Para restaurar en otra máquina basta con copiar la carpeta de OneDrive a `~/proyectos/`.

---

## ADR-012 — Leer los archivos crudos de OGB y PyG (sin sus clases `Dataset`)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Contexto.** (1) `ogb 1.3.6` vuelve a abrir su propio `processed/data_processed` con `torch.load`, que en torch ≥ 2.6 usa `weights_only=True` y falla (`UnpicklingError`) desde la segunda carga. (2) `torch_geometric.datasets.Reddit.process` arma un `edge_index` int64 y hace `coalesce` en torch, lo que cuesta varios GB de RAM extra. (3) `https://data.dgl.ai` (la URL de PyG para Reddit) rechaza la conexión TLS desde esta red (`SSL_ERROR_SYSCALL`, 2026-12-04).

**Decisión.**
- arxiv: `NodePropPredDataset` se usa **solo para descargar** (la primera instancia descarga y procesa sin el `torch.load` problemático). Después se leen con pandas los CSV crudos: `raw/{num-node-list,edge,node-feat,node-label}.csv.gz` y `split/time/{train,valid,test}.csv.gz`. `edge.csv` es (fuente, destino).
- Reddit: se descarga `reddit.zip` (el mismo archivo que usa PyG) de `data.dgl.ai`, con el bucket de origen `https://dgl-data.s3.amazonaws.com/dataset/reddit.zip` como respaldo (sha256 `9a16353c…b372bf`, 1 397 962 821 B). Se leen `reddit_graph.npz` (scipy COO) y `reddit_data.npz` (`feature`, `label`, `node_types` 1/2/3 = train/valid/test), con las mismas semánticas que `Reddit.process`. Las aristas se canonicalizan y se liberan **antes** de cargar X.
- No se usa `torch.load(weights_only=False)`.

**Alternativas.** (a) `torch.serialization.add_safe_globals` para los tipos de numpy: frágil entre versiones. (b) `weights_only=False`: desactiva una protección para nada. (c) Usar `Reddit` de PyG tal cual: más RAM y depende de la URL caída.

**Consecuencias.** Los tests lentos verifican que los conteos coinciden con PyG/OGB (nnz, splits). La caché (`CACHE_VERSION`) hace que este parseo se pague una sola vez: 4.2 s en arxiv y 72 s en Reddit.

---

## ADR-013 — Diseño del kernel CSR32 de valores implícitos (tarea 2.1)
**Fecha:** 2026-12-04 · **Estado:** Aceptada (se revisa con los benchmarks de la Fase 2)

**Decisión.**
- `spmm_csr_binary(rowptr, col, X, row_scale)`: Y = diag(s) · patrón(A) · X. Un warp por fila y 8 warps por bloque. Para cada fila se recorren las features en **tiles de 128 columnas**: los lanes cargan 32 índices de `col` coalescidos y los difunden con `__shfl_sync`.
- Dos rutas de features: **float4** (cada lane tiene 4 features consecutivas; requiere `F % 4 == 0` y X/Y alineados a 16 B) y **escalar** (features `lane + 32k`, k < 4; cualquier F). La elección es automática; `force_scalar=True` fuerza la ruta escalar en los tests.
- Â X (variante P): `gcn_aggregate_csr` hace `Xs = dinv ⊙ X` en torch (una pasada extra sobre X) y llama al kernel con `row_scale = dinv`. En la GCN se podrá fusionar ese escalado con la operación anterior.
- El kernel **confía** en que `col ∈ [0, n)`. Eso se valida en el host (`DeviceCSR.from_arrays`); el wrapper C++ valida dtype, device, contigüidad y shapes.

- **Variante con valores (2.2):** es el mismo kernel con el flag de template `VALUES`. Cada lane carga `val[e]` junto con `col[e]` (coalescido), los dos se difunden con `__shfl_sync` y se acumula con `fmaf`. Así, la diferencia con la versión binaria es **solo** el tráfico de valores (+4 B/arista) y una FMA en lugar de una suma, que es lo que queremos aislar al comparar contra cuSPARSE. Los valores son opcionales en `DeviceCSR` (`from_graph(values=True)`) para no gastar 459 MB en Reddit cuando no se usan.
- **Interfaz común:** toda agregación tiene la firma `f(A: DeviceCSR, X) -> Â X` (`gcn_aggregate_csr`, `gcn_aggregate_csr_values`; después bit-packed y gap), para que el harness (2.4) las trate igual.

**Nota (tarea 2.8):** el reparto de trabajo y el loop interno de este ADR fueron reemplazados por ADR-017 (loop uniforme en el warp, G lanes por fila, ILP de 8). La interfaz, las validaciones y la variante con valores siguen vigentes.

**Limitaciones conocidas (a medir en 2.4–2.7):** con F < 128 en la ruta float4 quedan lanes ociosos (con F = 32 trabajan 8 de 32). Para F > 128, `col` se relee una vez por tile. Las alternativas son varias filas por warp con F chico y mantener más tiles en registros; se decide con números.

---

## ADR-014 — Cómo se llama a cuSPARSE (baseline, tarea 2.3)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Decisión.**
- API genérica `cusparseSpMM` con CSR (`CUSPARSE_INDEX_32I` en offsets **y** columnas) y X/Y **row-major** (`CUSPARSE_ORDER_ROW`, ld = F), el mismo layout que nuestros kernels. `alpha = 1`, `beta = 0`, valores explícitos de Â en float32.
- cuSPARSE exige el mismo tipo en offsets y columnas, así que `DeviceCSR.rowptr32` guarda una copia int32 de `rowptr`, creada **una vez** (perezosa) y no en cada llamada. Así no se penaliza a cuSPARSE en los tiempos. Su costo es (n+1)·4 B.
- Handle de torch (`at::cuda::getCurrentCUDASparseHandle()`, ya atado al stream actual). Se linkea con `-lcusparse` desde el shim de CUDA_HOME (`libcusparse.so.12` del wheel `nvidia/cu13`).
- Por llamada: descriptores, `bufferSize`, workspace del caching allocator de torch y `SpMM`. **Sin** `cusparseSpMM_preprocess`. Es overhead de host del orden de µs, que no entra en los tiempos medidos con CUDA events salvo que serialice.
- Algoritmos: `alg` 0 = `CUSPARSE_SPMM_ALG_DEFAULT`, 1–3 = `CUSPARSE_SPMM_CSR_ALG1..3`. Los cuatro se testean y se reportan en el benchmark; el baseline citado es **el mejor de los cuatro** por configuración.
- Caso nnz = 0: se devuelve `zeros` sin llamar a cuSPARSE.

**Alternativas.** (a) `torch.sparse.mm` como único baseline: por dentro también usa cuSPARSE, pero sin control del algoritmo (se mide aparte igual). (b) Un "plan" que guarde descriptores y workspace entre llamadas: más justo si el overhead de host resulta visible en arxiv; se revisa con los números de la 2.4.

---

## ADR-015 — Implementación del harness y primeras observaciones (tarea 2.4)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Decisión.**
- `bench/harness.py::time_cuda`: **un par de CUDA events por repetición** (no uno global), así salen mediana, p10, p90, media y mínimo. El flush de L2 (`fill_` sobre un buffer de 2× L2 = 3 MB) se encola **antes** del evento de inicio, así que no se mide.
- `write_csv`: `results/<exp>_<dataset>_<YYYYMMDD-HHMM>.csv` con `env_metadata()` repetido en cada fila y `timestamp`. Si ya existe un archivo con ese nombre (dos corridas en el mismo minuto), agrega los segundos en lugar de sobrescribir.
- `bench/bench_spmm.py`: antes de medir, **verifica** cada método contra `torch.sparse.mm` (tolerancias de ADR-009) y guarda `max_abs_err_vs_torch`. Todos los métodos usan el mismo Â residente en GPU; `torch_sparse` comparte los arrays de `DeviceCSR` (`rowptr32`, `col`, `values`) y no duplica memoria.
- Se reportan dos variantes de nuestro kernel binario: `csr32_binary` (X ya pre-escalado; en una GCN el escalado se fusiona con la operación previa) y `csr32_binary_prescale` (incluye la pasada `X ⊙ dinv`).
- Se commitea el código **antes** de correr, para que `git_commit` no quede `-dirty`.

**Observaciones de la primera corrida** (`results/spmm_arxiv_20261204-1827.csv`, sin flush de L2):
- cuSPARSE: `default` y `csr_alg2` son idénticos (el default elige ALG2 con X row-major). `csr_alg1` es 3–3.4× más lento (está pensado para column-major). `torch.sparse.mm` queda ~6 % detrás de cuSPARSE ALG2.
- Nuestro `csr32_binary` está 2.0× detrás de cuSPARSE con F = 32, 1.39× con F = 64, 1.12× con F = 128 y 1.16× con F = 256. Confirma la limitación de lanes ociosos de ADR-013 → tarea 2.8.
- `csr32_values` ≈ `csr32_binary` (+0.5–1 %): en arxiv los 4 B/arista de valores son despreciables frente al gather de filas de X.
- El pre-escalado cuesta +7–10 %.
- **El modelo de "bytes mínimos" de ADR-009 subestima el tráfico real:** X (≥ 21 MB) no cabe en L2, así que cada arista vuelve a traer su fila desde DRAM. La 2.5 reporta también el modelo gather (ver docs/SETUP.md).

**Agregado en la tarea 2.5 (sesión 2) — warmup por tiempo y modelos de tráfico:**
- **Artefacto encontrado:** la primera config medida después de una pausa ociosa de la GPU (el `assert_close` previo, o un `sleep`) salía con mediana +25 % y dispersión p10–p90 del 21 %. La GPU de la laptop baja los relojes en reposo (P8, 210 MHz) y 10 iteraciones de warmup (~50 ms) no alcanzan. Un spin-up global de 1 s antes de toda la corrida **no** lo arregla, porque la pausa ocurre antes de cada config. Medido después de 2 s de reposo: con 50–100 ms de warmup la mediana va de 5.6 a 6.6 ms; con ≥ 200 ms, 5.25–5.30 ms.
- **Decisión:** `time_cuda(..., min_warmup_ms=300)` corre `max(warmup, las iteraciones necesarias para llegar a 300 ms)`. El CSV registra `warmup` (iteraciones reales) y `warmup_ms`. Se borraron sin commitear dos CSV con el artefacto (18:31 y 18:32). En `spmm_arxiv_20261204-1827.csv` (commiteado) solo está afectado el p90 de `csr32_binary` con F = 32; la mediana coincide con la nueva corrida.
- **Modelos de tráfico** (`bench/metrics.py`, fórmulas en docs/SETUP.md): *min* (X una vez) y *gather* (una fila de X por arista). En arxiv, cuSPARSE da 16–25 GB/s con *min* (no informativo) y 121–139 GB/s con *gather*, es decir **hasta 105 % del pico**: hay reuso real en L2, así que *gather* no es una cota superior estricta. Para comparar formatos se usa el **tiempo**; los GB/s son para interpretar.

---

## ADR-016 — Gráficos de resultados (tarea 2.6)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Decisión.**
- `scripts/plot_results.py` lee **solo** CSV de `results/`. Si al CSV le faltan las columnas de métricas, las recalcula con `bench/metrics.add_metrics`. Por defecto grafica el CSV más reciente de cada dataset; con `--all`, todos. Salida: `results/plots/<csv stem>_{time,slowdown,gbs}.png`. La nota al pie de cada figura dice de qué CSV, GPU y commit viene, y qué algoritmo de cuSPARSE ganó para cada F.
- Tres figuras, **un solo eje Y cada una** (nada de doble eje): tiempo vs. F (log–log, banda p10–p90); **tiempo relativo al mejor cuSPARSE** (1.0 = paridad; es el gráfico principal para comparar formatos); GB/s con el modelo gather y una línea en el pico teórico.
- Series: los métodos del proyecto más `cuSPARSE (mejor alg.)`, que es el mínimo por F entre los 4 algoritmos. `csr32_binary_prescale` y los algoritmos individuales de cuSPARSE quedan solo en el CSV.
- **Color fijo por entidad** (nunca por rango), tomado de la paleta de referencia validada con `validate_palette.js` (CVD ΔE ≥ 11.8, normal ≥ 23.8 entre adyacentes): CSR32 binario azul `#257de0`, CSR32 + valores naranja `#f47230`, cuSPARSE aqua `#00b894`, torch.sparse amarillo `#f2a600`, y ya **reservados** bit-packed magenta `#ee7fac` y gap verde `#008a17`, para que los colores no cambien cuando aparezcan en las Fases 3 y 5.
- Tres de esos colores están por debajo de 3:1 de contraste sobre blanco. Para compensarlo, cada línea tiene **un marcador distinto** y **una etiqueta directa** en su extremo (con anti-colisión), además de la leyenda en una fila arriba del gráfico. La vista de tabla es el CSV.
- Solo modo claro (PNG estáticos para el README y los informes).

**Agregado en la tarea 2.7 (sesión 2) — Reddit y cambios en la corrida por defecto:**
- `results/spmm_reddit_20261204-1908.csv` (commit `450f259`, ~20 min). Throttling monitoreado con `nvidia-smi -l 5`: reloj SM estable en 1725 MHz y memoria en 5486 MHz durante toda la corrida, 77–81 °C, y 235 de 240 muestras sin razón de throttling activa (las 5 restantes, SW power cap breve). Dispersión p10–p90 ≤ 0.6 %.
- **`cusparse_csr_alg1` queda excluido por defecto** (`DEFAULT_METHODS`, pedido del usuario): es 3–4.5× más lento en ambos datasets, nunca gana y en Reddit consumió ~1/3 de la corrida. Se puede incluir con `--methods`.
- **Los metadatos se capturan al inicio de la corrida** (`write_csv(..., meta=...)`). Antes se leían al escribir el CSV, así que un commit hecho durante una corrida larga se habría registrado como si fuera el que se midió.

---

## ADR-017 — Rediseño del kernel CSR32: ILP, loop uniforme en el warp y G lanes por fila (tarea 2.8)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Contexto.** Después de la 2.7 estábamos detrás del mejor cuSPARSE en arxiv (2.02/1.38/1.12/1.16× para F = 32/64/128/256) y con F = 32 en Reddit (1.16×). Las hipótesis eran (1) lanes ociosos con F < 128 en la ruta float4, (2) filas cortas en arxiv (grado mediano 6) y (3) poco paralelismo de memoria: el loop hacía shuffle → load → suma vecino por vecino.

**Decisión** (`csrc/spmm_csr.cu`):
- **ILP:** U vecinos por paso (**default U = 8**), con sus U cargas de X emitidas antes de acumular.
- **Loop uniforme en el warp:** se itera hasta el largo máximo de las filas del warp (`__reduce_max_sync`) y las filas más cortas quedan predicadas. Así los grupos siguen convergentes. Con divergencia por grupo, las cargas se serializaban: con F = 32, G = 8 y U = 4 daba 1.66×, contra 1.45× con el loop uniforme (tuning en el scratchpad).
- **G lanes por fila** (G ∈ {8, 16, 32}, 32/G filas por warp, tile de 4·G features): implementado y testeado, pero el **default es G = 32 para todo F**, porque fue el más rápido en todas las mediciones, incluso con F = 32, donde en la ruta float4 trabajan 8 de 32 lanes. G y U quedan como parámetros (`group=`, `unroll=`) para la ablación.

**Ablación** (`results/ablation_csr_{arxiv_20261204-1943,reddit_20261204-2001}.csv`, csr32_binary / cuSPARSE default):

| G, U | arxiv F=32 | 64 | 128 | 256 | Reddit F=32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|
| 32, 1 (≈ kernel anterior) | 2.02 | 1.38 | 1.12 | 1.15 | 1.17 | 0.98 | 0.98 | 1.00 |
| 32, 4 | 1.23 | 1.05 | 0.94 | 0.97 | 0.95 | 0.97 | 0.98 | 1.00 |
| **32, 8 (default)** | **1.05** | **0.96** | **0.90** | **0.92** | **0.94** | **0.97** | **0.98** | **1.00** |
| 16, 8 | 1.21 | 1.00 | — | — | 0.95 | 0.98 | — | — |
| 8, 8 | 1.37 | 1.37 | — | — | 0.97 | 1.02 | — | — |

**Lectura.** Casi toda la ganancia viene del **ILP**: la hipótesis (3) era la principal. La (1) no se confirmó, porque los grupos chicos nunca ganaron, y la (2) la resuelve el ILP, que con 8 cargas en vuelo amortiza las filas cortas. En Reddit con F ≥ 128 nada cambia: ahí manda el ancho de banda de DRAM (~130 GB/s gather, ≈ pico).

**Resultado oficial** (`spmm_arxiv_20261204-1942.csv`, `spmm_reddit_20261204-1956.csv`, commit `4b79f65`), csr32_binary relativo al mejor cuSPARSE: arxiv **1.05 / 0.96 / 0.90 / 0.94**, Reddit **0.95 / 0.98 / 0.99 / 1.00**. Cumple el criterio de ≤ 1.1×. Ahora el pre-escalado de X pesa más en proporción (arxiv 1.19× con F = 32), porque la pasada extra no se aceleró; en la GCN se fusiona.

**Alternativas no exploradas:** U = 16 (más registros y menos ocupación), tiles de filas en shared memory y merge-path para desbalance extremo. Quedan en "Ideas futuras" si la Fase 3 lo necesita.

---

## ADR-018 — Fase 5 reducida: sin gap encoding, con el experimento de localidad vs. compresión
**Fecha:** 2026-12-04 · **Estado:** Aceptada (decisión del usuario)

**Contexto.** Quedaban ~8–12 h de trabajo y la Fase 5 completa era la más larga (~3–4 h): un codificador y un kernel de decodificación nuevos (prefix sum intra-warp), su integración en la GCN y una tabla 4 × 3 en Reddit. Por otro lado, la 2.7 mostró que en Reddit el tráfico lo domina el gather de X (con F = 32, los índices son ~3 % y el bit-packing ahorra como mucho ~1.4 %). Los reordenamientos atacan justamente ese tráfico dominante, a través del reuso de X en L2.

**Decisión.** Se quitan del plan el codificador gap (ex-5.2), su kernel (ex-5.3) y la integración en la GCN (ex-5.6); pasan a "Ideas futuras" con el diseño de ADR-008. Se mantienen: 5.1 reordenamientos (con test de equivarianza), 5.2 métrica de localidad independiente del kernel y 5.3 tabla **4 órdenes × 2 formatos** (CSR32 y bit-packed) en arxiv y Reddit, incluyendo un F chico (8 o 16) para que el efecto de la compresión sea visible.

**Alternativas.** (a) Fase 5 completa: la pregunta más rica (compresión adaptativa), pero ~2–3 h más. (b) Quitarla entera: el proyecto quedaría en A + D, sin separar localidad de compresión, y la conclusión probable sería solo "comprimir índices casi no mueve la aguja".

**Consecuencias.** La Fase 5 pasa a ~1–1.5 h. El proyecto queda en A + B reducida + D. El color reservado para `gap` en `plot_results.py` (ADR-016) no se usa, pero se deja para no mover los demás. La conclusión sobre compresión adaptativa queda como trabajo futuro, explícito en el README (6.4).

---

## ADR-019 — Kernel bit-packed como política de índice del kernel compartido, y resultados de la Parte A (Fase 3)
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Decisión.**
- El cuerpo del kernel de ADR-017 pasó a `csrc/spmm_kernel.cuh`, templado en una **política de índice** `Idx` (funtor e → columna): `CsrIndex` lee `col[e]` y `BitIndex` decodifica ADR-007 (dos cargas de 32 bits, shift y máscara de 64 bits, válida para b = 32). `spmm_csr.cu` y `spmm_bitpacked.cu` son wrappers finos. **Los dos formatos difieren solo en cómo se obtiene el índice**, así que las diferencias de tiempo se deben al formato. El refactor no cambió los tiempos del CSR32 (arxiv 2.733/5.238/10.179/21.094 ms frente a 2.725/5.239/10.187/21.125 antes). Con cualquier b, la salida bit-packed es **idéntica bit a bit** a la del CSR32 (`torch.equal` en los tests).
- Bit-packed **solo patrón** (sin valores por arista, ADR-006). Las palabras viajan en un tensor int32 (los mismos bits; el soporte de `uint32` en torch es limitado).
- Decode solo (3.3): `bitunpack`, un hilo por índice. Se mide como **el mejor de 5 rondas de 50 repeticiones** (`bench_decode.py`), porque en kernels de ~0.1 ms la interferencia intermitente de otros clientes de la GPU en Windows/WDDM inflaba medianas enteras hasta 2.5×. Las medianas de todas las rondas quedan en el CSV. Es una excepción a ADR-009 solo para kernels de menos de 1 ms. Además, todos los benchmarks avisan cuando la dispersión p10–p90 supera el 10 % (`harness.warn_if_noisy`).
- 3.5: b = 24 y b = 32 forzados. b = 16 no aplica (n > 65 536).

**Resultados** (tiempo bit-packed / CSR32 binario; `spmm_arxiv_20261204-2031.csv`, `spmm_reddit_20261204-2054.csv`):

| F | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| arxiv b = 18 | 0.994 | 0.994 | 0.987 | 0.991 | 0.997 | 0.997 |
| arxiv b = 32 | 1.003 | 1.003 | 1.004 | 1.000 | 1.001 | 1.001 |
| Reddit b = 18 | **0.982** | **0.983** | **0.980** | 0.990 | 0.995 | 0.995 |
| Reddit b = 24 | 0.993 | 0.990 | 0.988 | 0.994 | 0.997 | 0.996 |
| Reddit b = 32 | 1.002 | 1.000 | 0.998 | 0.998 | 0.999 | 0.998 |
| Reddit, modelo gather (b = 18) | 0.952 | 0.974 | 0.987 | 0.993 | 0.997 | 0.998 |

Bytes/arista del formato en Reddit: CSR32 binario 4.02, **bit-packed 2.27**, b = 24 3.02, cuSPARSE 8.01. Decode solo en Reddit (`decode_reddit_20261204-2056.csv`): b = 18 en 5.76 ms frente a 7.48 ms para copiar `col` int32; todas las variantes van a ~95 % del pico (≈ 125 GB/s), así que **el decode está limitado por ancho de banda y su costo aritmético no se ve**.

**Lectura.**
1. **La compresión ahorra, pero poco: 0.5–2 %**, porque el gather de X domina el tráfico (ADR-015). Es lo que anticipaba el tope de la 2.7.
2. **El costo de decodificar es ≈ 0:** b = 32 (mismos bytes que CSR32, más shift y máscara) queda en 0.998–1.004. Las lecturas desalineadas (b = 18, que cruza palabras) no se notan frente a b = 24 alineado a byte: el orden es b18 < b24 < b32, igual que los bytes.
3. **Frente al modelo gather:** con F ≥ 32 el ahorro medido **supera** al predicho (Reddit F = 32: −2.0 % frente a −1.3 %), coherente con el reuso de X en L2 (el tráfico real de X es menor que nnz·F·4, así que los índices pesan más). Con F ≤ 16 queda por debajo (−1.8 % frente a −4.9 %): ahí el kernel no está tan limitado por ancho de banda (latencia, rowptr, dinv).
4. **Frente a cuSPARSE en Reddit,** bit-packed es 0.80× con F = 8, 0.88× con F = 16 y 0.93× con F = 32. La mayor parte viene del kernel de la 2.8 y la compresión suma 1–2 puntos. Ver el notas de sesión para la comparación completa.
5. La pregunta de cuánto puede ganar la compresión si se mejora el reuso de X pasa a la Fase 5 (reordenamientos, ADR-018).

---

## ADR-020 — Entrenamiento en Reddit (tarea 4.4): referencia con backward simétrico, fuga de memoria y guardado incremental
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Contexto.** Al entrenar Reddit full-batch (hidden 256, 200 épocas), la corrida con `torch_sparse` (autograd nativo) se quedó sin progreso. Medido aparte (después reproducido con `bench/bench_torch_backward.py` → `results/backward_reddit_20261204-2334.csv`: backward 5.1–5.6 s frente a 87–180 ms del forward, +6.46 GB; simétrico ≈ forward) (Â int32 + valores = 0.92 GB en GPU): el forward de `torch.sparse.mm` tarda 181 ms con +0.13 GB (F = 41), pero **el backward tarda 5.7 s con +6.54 GB** (F = 8: 13.3 s, +6.48 GB). Para calcular Âᵀ·dY, torch transpone el CSR en cada paso: copia las 115 M aristas con índices int64 y suma buffers de ordenamiento. Eso supera los 6 GB, y **WDDM no da OOM**: desborda a memoria del sistema y el proceso sigue a 30–50× menos velocidad. En arxiv (2.5 M aristas) esa copia ocupa ~50 MB y no se notaba. Además apareció una **fuga entre corridas**: `Aggregator` guardaba un lambda que capturaba `self` (ciclo de referencias), así que el Â de cada backend anterior seguía en la GPU hasta que corría el GC. Eso inflaba el pico de `bitpacked` (2.71 GB en vez de 2.25) y aceleraba el llenado.

**Decisión.**
- Referencia en Reddit: **`torch_sparse_sym`**, que usa `torch.sparse.mm` (cuSPARSE) en forward y backward con la regla simétrica (Âᵀ = Â, `SymmetricAggregate`). Es una implementación independiente de nuestros kernels; tests: mismo gradiente que el autograd nativo en grafos chicos. `torch_sparse` (nativo) sigue siendo la referencia en arxiv, donde entra.
- `Aggregator` usa `functools.partial` sobre el tensor (sin ciclo). Test de regresión: la memoria vuelve exactamente al valor previo al soltar el `Aggregator` con el GC desactivado; se verificó que falla con el código anterior. `train_gcn.py` registra `mem_before_gb` (tiene que ser constante; en Reddit fue 0.56 GB = X + y + splits) y `max_mem_run_gb`, y llama a `gc.collect()` entre corridas.
- `train_gcn.py` **escribe el CSV después de cada corrida** (`write_csv(..., path=...)`), así una falla posterior no hace perder corridas ya terminadas. Se perdieron dos corridas de `csr32`/`bitpacked` antes de este cambio.

**Resultados** (`results/train_reddit_20261204-2235.csv`, semilla 0, 200 épocas, mejor época 199 con validación en meseta desde ~150):

| Backend | Test | ms/época | Pico GPU |
|---|---|---|---|
| csr32 | 95.05 % | 2355 | 2.45 GB |
| bitpacked | 95.05 % | 2343 | **2.25 GB** |
| torch_sparse_sym (cuSPARSE) | 95.05 % | 2357 | 2.91 GB |

Los tres siguen la misma trayectoria de loss y validación (época por época, a 4 decimales). El tiempo por época es igual entre backends: en Reddit la SpMM ya estaba a la par de cuSPARSE con F = 256 y 41 (ADR-017), y el bit-packing ahorra ~0.5 % ahí. **La diferencia está en la memoria:** bit-packed usa 0.66 GB menos que cuSPARSE (sin valores, índices de 18 bits) y 0.20 GB menos que CSR32. Y **el backward simétrico es lo que permite entrenar en 6 GB**: el nativo necesitaría ~7.4 GB.

---

## ADR-021 — Resultados de la Fase 5: la localidad pesa mucho más que la compresión, y el efecto de cola de un warp por fila
**Fecha:** 2026-12-04 · **Estado:** Aceptada

**Diseño** (`bench/bench_reorder.py`). Para cada orden se reetiqueta el grafo (P A Pᵀ; permutaciones cacheadas en `$GNNSPMM_DATA/processed/`), se calcula la localidad independiente del kernel (5.2) y se mide `csr32_binary` (solo localidad), `bitpacked` (localidad + compresión fija; mismo kernel y salida idéntica bit a bit) y `cusparse_default` (contexto, verificado contra el nuestro en cada orden). **Chequeo de consistencia:** como csr32 y bitpacked son el mismo kernel, si sus tiempos difieren más de 10 % se vuelven a medir (columna `retries`). Atrapó dos veces la misma interferencia de tanda completa (BFS, F = 16, la primera medición después del cálculo en CPU del orden: 2.0 ms contra 1.5 ms). Se agregó el orden **`cm`** (RCM invertido = Cuthill–McKee): **la misma localidad |i−j| que RCM**, pero con las filas de mayor grado al principio en vez de al final.

**Localidad** (distancia media |i−j| como % de n; al azar ≈ 33.3 %):

| | original | grado | BFS | RCM/CM |
|---|---|---|---|---|
| arxiv | 33.2 | 18.5 | **10.4** | 13.3 |
| Reddit | 33.3 | 15.9 | **14.4** | 16.6 |

Los dos datasets vienen en un orden prácticamente aleatorio. Calcular el orden en Reddit: BFS 21 s, RCM 4.7 s.

**Tiempo** (csr32_binary relativo al mismo kernel con el orden original; F = 16 / 32 / 64 / 128):

| | grado | BFS | RCM | CM |
|---|---|---|---|---|
| arxiv | 0.83 / 0.88 / 0.91 / 0.94 | 0.75 / 0.72 / 0.74 / 0.77 | 1.08 / 0.99 / 0.85 / 0.81 | **0.73 / 0.70 / 0.72 / 0.75** |
| Reddit | 0.72 / 0.83 / 0.87 / 0.91 | 0.53 / 0.58 / 0.66 / 0.75 | **0.49 / 0.57 / 0.64 / 0.73** | 0.50 / 0.60 / 0.67 / 0.76 |

**Compresión con orden fijo** (bitpacked / csr32): arxiv 0.99–1.00 en todos los órdenes; Reddit original 0.980–0.995 y **reordenado 0.965–0.997** (F = 32: 0.980 → 0.965–0.969).

**Conclusiones.**
1. **El efecto de la localidad supera ampliamente al de la compresión:** reordenar ahorra 25–51 % del tiempo y comprimir 0.3–3.5 %. La variable que domina es el reuso de las filas de X en L2 (1.5 MB), no los bytes de índices.
2. **La compresión rinde más cuando hay localidad** (Reddit F = 32: −2.0 % → −3.5 %): al bajar el tráfico de X, los índices pasan a ser una fracción mayor. Confirma la hipótesis de la Fase 3.
3. **Efecto de cola de un warp por fila:** en arxiv, RCM y CM tienen localidad idéntica, pero nuestro kernel tarda 2.24 ms con RCM y 1.51 ms con CM (F = 16). RCM deja la fila más pesada al 99.6 % del índice y esos bloques se despachan al final. cuSPARSE (balanceado) no cambia (1.505 contra 1.507). En Reddit no pasa, porque la fila más pesada tiene ~44× el grado medio, contra ~960× en arxiv. Mitigación posible: "Ideas futuras".
4. **Frente a cuSPARSE:** el reordenamiento nos ayuda más con F chico (Reddit RCM F = 16: 0.62× de cuSPARSE). Con F ≥ 64 y buena localidad, cuSPARSE queda 4–8 % adelante (Reddit CM/RCM), lo que sugiere que aprovecha un reuso que nuestro kernel no (a investigar en la Fase 6 con Nsight).
5. **Recomendación práctica:** para GNN en GPUs con L2 chica, aplicar un reordenamiento de localidad (BFS o CM, baratos) antes que comprimir; las dos cosas se suman.

---

## ADR-022 — Sin perfiles de Nsight Compute (tarea 6.1 omitida); cierre del proyecto
**Fecha:** 2026-12-04 · **Estado:** Aceptada (decisión del usuario)

**Contexto.** La 6.1 (perfiles `ncu`: DRAM, aciertos en L2, ocupación, stalls) requería instalar Nsight Compute con sudo y habilitar los contadores de GPU en Windows. Los resultados (tiempos, memoria, accuracy) ya estaban completos y respaldados por CSV; Nsight solo aportaría evidencia directa para las *explicaciones* (reuso en L2 al reordenar, por qué cuSPARSE gana con F ≥ 64 y buena localidad).

**Decisión.** Es un proyecto personal donde importan los resultados y el código: se omite la 6.1. El README presenta las explicaciones sobre L2 como inferencias, consistentes con el modelo de tráfico y con experimentos de control (RCM frente a CM, b = 32 frente a CSR32, backward simétrico frente a nativo), y deja Nsight como trabajo futuro. El roofline (6.2) usa el modelo gather para la intensidad y un pico FP32 calculado (20 SMs × 128 × 2 × 1.725 GHz sostenidos = 8.8 TFLOP/s).

**Consecuencias.** Fases 0–6 cerradas salvo las opcionales 4.5 (build AOT) y 6.1. Todo número del README tiene su CSV en `results/` (se agregó `bench/bench_torch_backward.py` para respaldar la cifra del backward nativo, que antes venía de una medición ad hoc).

