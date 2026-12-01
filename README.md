# Agente ReAct con LangGraph y memoria persistente

Agente de atención a clientes que responde preguntas sobre clientes y pedidos consultando una
base de datos (simulada) con herramientas. Decide **solo** cuándo usar cada herramienta, encadena
varias llamadas cuando necesita más de un dato, reintenta o pide aclaraciones si una herramienta
devuelve un error, y **recuerda la conversación** de cada sesión (`thread_id`) en SQLite, incluso
después de reiniciar el programa.

```
Usuario: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)
→ La herramienta devuelve: {"cliente_id": 102, "cliente": "Acme Logística S.A.", "pedidos": 3, "total": 14500, ...}
Respuesta: "El cliente 102 tuvo 3 pedidos y el total gastado fue de $14.500. ¿Querés saber algo más?"

Usuario: "¿Y el último?"
Respuesta: "El último pedido del cliente 102 fue el pedido 5042, realizado el 20 de noviembre de 2026, por un monto de $6.500."
```

## El grafo

```mermaid
graph LR
    START([START]) --> agente
    agente -- "pidió una herramienta<br/>(tools_condition)" --> herramientas
    agente -- "respuesta final" --> END([END])
    herramientas -- "resultado / error" --> agente
```

- **`agente`:** llama al LLM (`gpt-4.1-mini` con `bind_tools`). El modelo decide si responde o si pide
  una herramienta: no hay `if/else` que elija las rutas.
- **`herramientas`:** un `ToolNode` que ejecuta las herramientas que pidió el modelo.
- **`tools_condition`:** la arista condicional. Si el último mensaje del modelo pide una herramienta va a
  `herramientas`; si no, termina.
- **`herramientas → agente`:** el resultado vuelve al modelo, que decide de nuevo: otra herramienta o
  responder. Ese es el **ciclo ReAct** (razonar → actuar → observar).

## Estructura

```
├── database.py      # base de datos simulada: 5 clientes y sus pedidos (consultas async)
├── tools.py         # herramientas @tool: buscar_cliente y buscar_pedidos
├── graph.py         # estado (MessagesState), nodos, aristas, recursion_limit y recorte del historial
├── traza.py         # convierte los mensajes de cada turno en la traza ReAct (.log y .json)
├── main.py          # CLI: escenarios de prueba (--demo) o una pregunta con su thread_id
├── trazas/
│   ├── traza_react.log    # traza de ejecución real, legible
│   └── traza_react.json   # la misma traza, estructurada
├── tests/           # tests sin red ni API key
├── evaluacion.md    # checklist de la consigna y salida de los tests
├── .env.example
└── requirements.txt
```

## Cómo levantar el entorno

Requiere **Python 3.12+** y una API key de OpenAI.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # incluye pytest
cp .env.example .env                # y completá OPENAI_API_KEY en .env
```

| Variable | Obligatoria | Default | Descripción |
|---|---|---|---|
| `OPENAI_API_KEY` | sí | – | API key de OpenAI |
| `OPENAI_MODEL` | no | `gpt-4.1-mini` | Modelo del agente |

## Cómo se usa

**Escenarios de prueba** (genera las trazas en `trazas/`):

```bash
python main.py --demo
```

**Preguntas sueltas, con memoria por sesión:**

```bash
python main.py --thread mi-sesion "¿Cuántos pedidos tuvo el cliente 102?"
python main.py --thread mi-sesion "¿Y el último?"        # recuerda que hablábamos del 102
python main.py --thread otra-sesion "¿Y el último?"      # sesión nueva: no sabe de qué cliente
```

Cada comando es un proceso nuevo: la memoria sale de `checkpoints.sqlite`, no de la RAM.

**Tests** (no usan red ni API key):

```bash
pytest
```

## Trazas de ejecución

`trazas/traza_react.log` y `trazas/traza_react.json` son la salida real de `python main.py --demo`
con `gpt-4.1-mini`. Incluyen 6 escenarios:

| Escenario | Qué muestra | Llamadas a herramientas |
|---|---|---|
| Ejemplo de la consigna + memoria | `buscar_pedidos(102)` y después "¿Y el último?" se responde con lo que ya estaba en la conversación | 1, 0 |
| Multi-paso secuencial | `buscar_cliente("Panadería Rivas")` → con el id → `buscar_pedidos(101)` | 2 |
| Comparar dos clientes | `buscar_pedidos(205)` y `buscar_pedidos(206)` → calcula la diferencia | 2 |
| Error → aclaración → segundo intento | "Ferretería El Tornilo" no existe → la herramienta sugiere "El Tornillo" → el agente pregunta → "Sí, esa" → reintenta y busca los pedidos | 1, 2 |
| Información incompleta | "García" coincide con 2 clientes → pregunta cuál → "El de Rosario" → `buscar_pedidos(205)` | 1, 1 |
| Persistencia tras reiniciar | Se cierra y se reabre la conexión a SQLite: el agente recuerda el cliente y el total sin volver a consultar | 0 |

Extracto del escenario de error y segundo intento:

```
Usuario: "¿Cuántos pedidos tiene la Ferretería El Tornilo?"
→ El agente decide usar la herramienta: buscar_cliente(nombre='Ferretería El Tornilo')
→ La herramienta devuelve: {"error": "No hay ningún cliente que se llame 'Ferretería El Tornilo'.", "sugerencias": ["Ferretería El Tornillo"]}
Respuesta: "No encontré un cliente llamado "Ferretería El Tornilo". ¿Querías decir "Ferretería El Tornillo"?"

Usuario: "Sí, esa"
→ El agente decide usar la herramienta: buscar_cliente(nombre='Ferretería El Tornillo')
→ La herramienta devuelve: {"cantidad": 1, "clientes": [{"cliente_id": 310, "nombre": "Ferretería El Tornillo", "ciudad": "La Plata"}]}
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=310)
→ La herramienta devuelve: {"cliente_id": 310, "cliente": "Ferretería El Tornillo", "pedidos": 0, "total": 0, "detalle": []}
Respuesta: "La Ferretería El Tornillo no tiene pedidos registrados hasta ahora. ¿Quieres saber algo más?"
```

## Cómo funciona

### Herramientas (`tools.py`)

Dos herramientas con `@tool` y un esquema de Pydantic para los argumentos:

- **`buscar_cliente(nombre)`:** busca por nombre o parte del nombre (sin importar mayúsculas ni
  tildes). Si no encuentra nada devuelve un **error con sugerencias** de nombres parecidos; si hay
  varios, los devuelve todos.
- **`buscar_pedidos(cliente_id)`:** cantidad de pedidos, total y detalle ordenado por fecha. Si el id
  no existe, devuelve un error.

El LLM elige la herramienta leyendo **sólo el docstring**, así que cada uno dice qué hace, cuándo
usarla, qué devuelve y qué hacer si falla (por ejemplo: *"si hay varios clientes, NO elijas uno:
preguntale al usuario"*). Si el modelo manda argumentos inválidos (un texto donde va un número), el
`ToolNode` le devuelve el error como mensaje en vez de cortar el programa (`handle_tool_errors=True`).

### Estado (`graph.py`)

```python
class AgentState(MessagesState):
    ...
```

Hereda de `MessagesState`, que trae el campo `messages` con el reducer `add_messages`: cada nodo
devuelve sólo los mensajes nuevos y se **suman** al historial en vez de pisarlo. (`add_messages` hace lo
mismo que `operator.add` para una lista, y además reemplaza un mensaje si llega otro con el mismo id.)

### Persistencia

Uso `AsyncSqliteSaver`, la versión async de `SqliteSaver` (del paquete `langgraph-checkpoint-sqlite`).
El `SqliteSaver` común no sirve con `await app.ainvoke(...)`: lanza `NotImplementedError` y la propia
librería indica usar la versión async. El checkpointer guarda el estado del grafo después de cada paso
en `checkpoints.sqlite`, separado por `thread_id`:

```python
config = {"configurable": {"thread_id": "mi-sesion"}, "recursion_limit": 10}
await app.ainvoke({"messages": [HumanMessage("¿Y el último?")]}, config=config)
```

Con el mismo `thread_id` el agente recibe toda la conversación anterior; con otro, arranca de cero.

### Límites para no gastar de más

- **`recursion_limit = 10`:** cada pregunta puede dar como máximo 10 pasos por el grafo. Si el modelo
  entrara en un loop pidiendo herramientas, LangGraph corta y el programa responde que superó el
  límite en vez de seguir gastando API (está probado en los tests).
- **Recorte del historial:** antes de llamar al modelo, `trim_messages` le pasa sólo lo último de la
  conversación que entra en 4.000 tokens, cortando siempre en un mensaje del usuario para no dejar una
  respuesta de herramienta sin su pedido. El historial completo sigue guardado en SQLite; lo que se
  recorta es lo que se le manda al modelo.

## Tests

`tests/test_agente.py` (17 tests) usa un modelo falso que sigue un guion de llamadas a herramientas, y
un `AsyncSqliteSaver` real sobre un archivo temporal. Cubren las herramientas (búsqueda, ambigüedad,
errores con sugerencias), que el estado herede de `MessagesState`, la estructura del grafo, el
razonamiento multi-paso, que los errores de las herramientas vuelvan al modelo, el corte por
`recursion_limit`, la memoria después de reconectar a SQLite (y que otro `thread_id` no la vea), el
recorte del historial y el formato de la traza.
