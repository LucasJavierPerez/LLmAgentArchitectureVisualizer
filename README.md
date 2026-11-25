# Arquitectura de Sistemas de IA · Las 5 Capas Deterministas + MCP

Visualizador técnico e interactivo para comprender cómo funciona un sistema de Inteligencia Artificial moderno en producción: desde un **LLM puro** hasta **RAG** y **Agentes conectados a software real mediante MCP (Model Context Protocol)**.

## Demos en Vivo

- **Cloudflare Workers:** [https://llm-agent-architecture-visualizer.l-perez.workers.dev](https://llm-agent-architecture-visualizer.l-perez.workers.dev)
- **GitHub Pages:** [https://lucasjavierperez.github.io/LLmAgentArchitectureVisualizer/](https://lucasjavierperez.github.io/LLmAgentArchitectureVisualizer/)

---

## Tesis Arquitectónica

Un modelo de lenguaje (**LLM**) en inferencia es una **función matemática pasiva con pesos congelados ($\theta$)** alojada en VRAM: solo recibe secuencias de enteros (*token IDs*) y devuelve un vector de *logits* (probabilidades del próximo token). No recuerda sesiones por sí mismo, no ejecuta SQL ni accede a internet.

La memoria, el control iterativo, el acceso a datos reales y la seguridad provienen de **5 capas de ingeniería determinista** que envuelven al núcleo neuronal:

1. **Capa 1 · Runtime de Inferencia (GPU & KV Cache):** Motores como vLLM / TensorRT-LLM / llama.cpp, *Prefix Caching*, cuantización y gestión de VRAM.
2. **Capa 2 · Interfaz de Datos (BPE, Sampler & FSM):** Tokenización/detokenización BPE, *Chat Templates* y *Constrained Decoding* para garantizar salidas JSON válidas.
3. **Capa 3 · Memoria Externa y RAG:** Búsqueda híbrida (BM25 + HNSW), *Reranking* y persistencia del estado de sesión entre vueltas.
4. **Capa 4 · Orquestación Agéntica y Cliente MCP:** El bucle `while` determinista que intercepta `tool_calls` y se comunica vía **JSON-RPC 2.0** con servidores **MCP** externos.
5. **Capa 5 · Seguridad, Guardrails y Observabilidad:** Filtrado de *Prompt Injection* y PII, caché semántica, verificación de *grounding* y trazas OpenTelemetry (TTFT, TPOT, desglose LLM vs. Sistema).

---

## Dos Vistas Sincronizadas

Ambas vistas comparten los 3 escenarios interactivos (`?mode=pure`, `?mode=rag`, `?mode=agent`), telemetría de KV Cache / latencia y el inspector de *payloads* reales, permitiendo alternar en cualquier momento desde el selector superior:

| Vista | Ruta | Tecnología | Propósito Pedagógico |
| :--- | :--- | :--- | :--- |
| **✦ Universo 3D** | `/` (`index.html`) | Three.js + Shaders GLSL + Bloom + Física 0-G Rapier3D (WASM) | Exploración espacial de **ida (`→`), bucle MCP (`⇄`) y vuelta (`←`)** por cada planeta orbital con cámara guiada, vuelo libre y sondas físicas. |
| **◈ Grafo 2D Básico** | `/basico/` (`basico/index.html`) | SVG interactivo + animaciones sin dependencias externas | Diagrama sinóptico limpio ideal para proyectar en clase, analizar aristas paso a paso e inspeccionar *logits* y JSON-RPC. |

---

## Escenarios Incluidos

1. **`1` · Modelo Puro (`?mode=pure`):** Ida y vuelta directa sin memoria externa ni herramientas; expone por qué el modelo aislado no conoce datos privados.
2. **`2` · Modelo + RAG (`?mode=rag`):** Guardrails de entrada, recuperación híbrida + *reranking* en Capa 3, inferencia aumentada y verificación de citas.
3. **`3` · Agente + MCP (`?mode=agent`):** Bucle agéntico de 2 iteraciones con *Constrained Decoding*, llamada `tools/call` por JSON-RPC 2.0 a una base de datos SQL externa vía MCP y reutilización del 76% de la KV Cache (*Prefix Hit*).

---

## Atajos de Teclado

| Tecla | Acción (2D y 3D) | Exclusivo en Universo 3D |
| :--- | :--- | :--- |
| `Espacio` | Reproducir / Pausar recorrido | — |
| `←` / `→` | Paso anterior / Paso siguiente | — |
| `R` | Reiniciar escenario al Paso 1 | — |
| `1` / `2` / `3` | Cambiar entre Puro, RAG y Agente + MCP | — |
| `WASD` + `Q/E` + `Shift` | — | Propulsores de vuelo espacial |
| `F` | — | Onda de choque física 0-G (Rapier3D) |
| `P` | — | Lanzar sonda cinética (Rapier3D) |
| `H` | — | Alternar vista despejada / Inspector |

---

## Ejecución Local

No requiere compilación ni *bundler*. Basta con servir la carpeta raíz mediante cualquier servidor HTTP estático:

```bash
npx serve .
# o con Python 3:
python3 -m http.server 8080
```

Luego abrí:
- `http://localhost:8080/` para **✦ Universo 3D**
- `http://localhost:8080/basico/` para **◈ Grafo 2D Básico**
