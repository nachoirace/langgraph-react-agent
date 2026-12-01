# Evaluación de la entrega

Antes de subir el repo lo probé desde cero: cloné el commit, armé un entorno nuevo con Python 3.12,
instalé **sólo** lo de `requirements.txt` y corrí los tests y el agente con la API real.

## Checklist de la consigna

| Punto | Estado | Dónde |
|---|---|---|
| Herramientas con `@tool`, docstrings claros y argumentos validados con Pydantic | ✅ | `tools.py` (`buscar_cliente`, `buscar_pedidos`) |
| Estado que hereda de `MessagesState` (reducer `add_messages`) | ✅ | `graph.py` → `AgentState` |
| Grafo: nodo del modelo + `ToolNode` + `tools_condition` + ciclo de vuelta al modelo | ✅ | `graph.py` → `construir_grafo` |
| El agente decide solo qué herramienta usar (sin `if/else` de rutas) | ✅ | `bind_tools` + `tools_condition` |
| Razonamiento multi-paso (secuencial y comparando clientes) | ✅ | `trazas/traza_react.log` |
| Ante un error de la herramienta, reintenta o pide aclaración | ✅ | escenarios "Tornilo" y "García" en las trazas |
| Memoria persistente en SQLite por `thread_id`, que sobrevive a un reinicio | ✅ | `AsyncSqliteSaver` en `main.py` |
| `recursion_limit` y recorte del historial | ✅ | `graph.py` (`RECURSION_LIMIT`, `recortar_historial`) |
| Trazas de ejecución en `.log` y `.json` | ✅ | `trazas/` (salida real de `gpt-4.1-mini`) |
| README con diagrama del grafo, instalación y uso | ✅ | `README.md` |
| `pytest` y `pytest-asyncio` en `requirements.txt` | ✅ | `requirements.txt` |

## Tests (entorno limpio)

Versiones instaladas desde `requirements.txt`: langgraph 1.2.25, langgraph-checkpoint-sqlite 3.1.3,
langchain-core 1.8.5, langchain-openai 1.8.5, pytest 9.2.0, pytest-asyncio 1.5.0.

```
$ pytest -v
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0
rootdir: langgraph-react-agent
configfile: pytest.ini
testpaths: tests
asyncio: mode=Mode.AUTO, debug=False, asyncio_default_fixture_loop_scope=function, asyncio_default_test_loop_scope=function
collecting ... collected 17 items
tests/test_agente.py::test_buscar_cliente_por_nombre_sin_tildes PASSED   [  5%]
tests/test_agente.py::test_buscar_cliente_ambiguo_devuelve_varios PASSED [ 11%]
tests/test_agente.py::test_buscar_cliente_inexistente_devuelve_error_con_sugerencias PASSED [ 17%]
tests/test_agente.py::test_buscar_pedidos_del_ejemplo_de_la_consigna PASSED [ 23%]
tests/test_agente.py::test_buscar_pedidos_de_un_cliente_que_no_existe PASSED [ 29%]
tests/test_agente.py::test_las_herramientas_tienen_descripcion_para_el_llm PASSED [ 35%]
tests/test_agente.py::test_el_estado_hereda_de_messages_state PASSED     [ 41%]
tests/test_agente.py::test_config_de_sesion_tiene_thread_id_y_recursion_limit PASSED [ 47%]
tests/test_agente.py::test_estructura_del_grafo PASSED                   [ 52%]
tests/test_agente.py::test_razonamiento_multipaso_con_dos_herramientas PASSED [ 58%]
tests/test_agente.py::test_el_error_de_la_herramienta_vuelve_al_modelo PASSED [ 64%]
tests/test_agente.py::test_argumentos_invalidos_no_rompen_el_grafo PASSED [ 70%]
tests/test_agente.py::test_recursion_limit_corta_un_loop_infinito PASSED [ 76%]
tests/test_agente.py::test_recuerda_la_sesion_despues_de_reconectar PASSED [ 82%]
tests/test_agente.py::test_reiniciar_sesion_funciona_con_una_base_nueva_y_borra_solo_ese_thread PASSED [ 88%]
tests/test_agente.py::test_recortar_historial_largo_empieza_en_un_mensaje_del_usuario PASSED [ 94%]
tests/test_agente.py::test_formato_del_log PASSED                        [100%]
============================== 17 passed in 3.37s ==============================
```

También pasan con `pytest -W error::DeprecationWarning` (no hay nada que use APIs deprecadas).

## Prueba con la API real

`python main.py --demo` con `gpt-4.1-mini`: los 6 escenarios corren sin errores (las trazas completas
están en `trazas/`).

| Escenario | Resultado |
|---|---|
| Ejemplo de la consigna + memoria | `buscar_pedidos(102)` → 3 pedidos, $14.500; "¿Y el último?" → pedido 5042, $6.500, sin volver a llamar a la herramienta |
| Multi-paso secuencial | `buscar_cliente("Panadería Rivas")` → `buscar_pedidos(101)` → $7.500 |
| Comparar dos clientes | 206 gastó $9.900 y 205 $7.400 → diferencia $2.500 |
| Error → aclaración → reintento | "Tornilo" no existe → sugiere "El Tornillo" → "Sí, esa" → reintenta → sin pedidos |
| Información incompleta | "García" coincide con 2 → pregunta cuál → "El de Rosario" → 2 pedidos |
| Persistencia tras reiniciar | reconecta a SQLite y recuerda Acme Logística S.A. y $14.500 |

Memoria entre procesos separados (CLI):

```
$ python main.py --thread prueba "¿Cuántos pedidos tuvo el cliente 101?"
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=101)
Respuesta: "El cliente 101 tuvo 3 pedidos. ¿Querés saber algo más?"

$ python main.py --thread prueba "¿Y cuál fue el más caro?"
Respuesta: "El pedido más caro del cliente 101 fue el pedido 5038, con un monto de $3.100."
```

Sin `OPENAI_API_KEY` el programa no se rompe: avisa `Falta OPENAI_API_KEY. Copiá .env.example a .env y completala.`

## Nota sobre `SqliteSaver`

Uso `AsyncSqliteSaver`, la versión async de `SqliteSaver` del mismo paquete: el agente usa
`await app.ainvoke(...)` y el `SqliteSaver` común ahí tira `NotImplementedError`.
