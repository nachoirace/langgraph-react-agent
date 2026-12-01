"""Tests sin red: un chat model falso sigue un guion (pide herramientas y después responde) y la persistencia
se prueba con un AsyncSqliteSaver real sobre un archivo temporal."""

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import MessagesState

from graph import MAX_TOKENS_HISTORIAL, RECURSION_LIMIT, AgentState, config_de_sesion, construir_grafo, recortar_historial
from main import preguntar, reiniciar_sesion
from tools import buscar_cliente, buscar_pedidos
from traza import cantidad_de_llamadas, como_log


class ModeloDeGuion(GenericFakeChatModel):
    """Devuelve las respuestas del guion en orden y guarda qué mensajes recibió en cada llamada."""

    recibidos: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ModeloDeGuion":
        return self

    async def ainvoke(self, input: Any, *args: Any, **kwargs: Any) -> AIMessage:
        self.recibidos.append(list(input))
        return await super().ainvoke(input, *args, **kwargs)


def guion(*respuestas: AIMessage) -> ModeloDeGuion:
    return ModeloDeGuion(messages=iter(respuestas), recibidos=[])


def pide(nombre: str, args: dict[str, Any], id_: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": nombre, "args": args, "id": id_}])


@pytest.fixture
async def checkpointer(tmp_path) -> Iterator[AsyncSqliteSaver]:
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        yield saver


# --- Herramientas ------------------------------------------------------------


async def test_buscar_cliente_por_nombre_sin_tildes():
    r = await buscar_cliente.ainvoke({"nombre": "acme"})
    assert r["clientes"][0]["cliente_id"] == 102


async def test_buscar_cliente_ambiguo_devuelve_varios():
    r = await buscar_cliente.ainvoke({"nombre": "Garcia"})
    assert r["cantidad"] == 2
    assert {c["ciudad"] for c in r["clientes"]} == {"Rosario", "Mendoza"}


async def test_buscar_cliente_inexistente_devuelve_error_con_sugerencias():
    r = await buscar_cliente.ainvoke({"nombre": "Panadería Ribas"})
    assert "error" in r
    assert r["sugerencias"] == ["Panadería Rivas"]


async def test_buscar_pedidos_del_ejemplo_de_la_consigna():
    r = await buscar_pedidos.ainvoke({"cliente_id": 102})
    assert (r["pedidos"], r["total"]) == (3, 14500)
    assert r["detalle"][-1] == {"pedido_id": 5042, "fecha": "2026-11-20", "total": 6500}  # el último


async def test_buscar_pedidos_de_un_cliente_que_no_existe():
    r = await buscar_pedidos.ainvoke({"cliente_id": 999})
    assert "error" in r


def test_las_herramientas_tienen_descripcion_para_el_llm():
    for herramienta in (buscar_cliente, buscar_pedidos):
        assert len(herramienta.description) > 200


# --- Estado y grafo ----------------------------------------------------------


def test_el_estado_hereda_de_messages_state():
    # MessagesState es un TypedDict: no admite issubclass, así que miro sus clases base declaradas
    assert MessagesState in AgentState.__orig_bases__
    assert "messages" in AgentState.__annotations__


def test_config_de_sesion_tiene_thread_id_y_recursion_limit():
    assert config_de_sesion("x") == {"configurable": {"thread_id": "x"}, "recursion_limit": 10}


async def test_estructura_del_grafo(checkpointer):
    grafo = construir_grafo(guion(), checkpointer).get_graph()
    aristas = {(e.source, e.target, e.conditional) for e in grafo.edges}
    assert ("__start__", "agente", False) in aristas
    assert ("agente", "herramientas", True) in aristas  # arista condicional (tools_condition)
    assert ("agente", "__end__", True) in aristas
    assert ("herramientas", "agente", False) in aristas  # el ciclo


# --- Razonamiento multi-paso -------------------------------------------------


async def test_razonamiento_multipaso_con_dos_herramientas(checkpointer):
    modelo = guion(
        pide("buscar_cliente", {"nombre": "Acme"}, "c1"),
        pide("buscar_pedidos", {"cliente_id": 102}, "c2"),
        AIMessage(content="Acme gastó $14.500 en 3 pedidos."),
    )
    pasos = await preguntar(construir_grafo(modelo, checkpointer), "t1", "¿Cuánto gastó Acme?")

    assert [p["tipo"] for p in pasos] == [
        "usuario", "llamada_herramienta", "resultado_herramienta",
        "llamada_herramienta", "resultado_herramienta", "respuesta",
    ]
    assert cantidad_de_llamadas(pasos) == 2
    assert pasos[4]["resultado"]["total"] == 14500  # el resultado real de la base vuelve al modelo
    assert isinstance(modelo.recibidos[2][-1], ToolMessage)  # en la 3ra llamada el modelo ve el resultado


async def test_el_error_de_la_herramienta_vuelve_al_modelo(checkpointer):
    modelo = guion(
        pide("buscar_cliente", {"nombre": "Panadería Ribas"}, "c1"),
        pide("buscar_cliente", {"nombre": "Panadería Rivas"}, "c2"),
        AIMessage(content="Es Panadería Rivas."),
    )
    pasos = await preguntar(construir_grafo(modelo, checkpointer), "t1", "¿Panadería Ribas?")
    assert "error" in pasos[2]["resultado"] and "Panadería Rivas" in pasos[2]["resultado"]["sugerencias"]
    assert pasos[4]["resultado"]["clientes"][0]["cliente_id"] == 101


async def test_argumentos_invalidos_no_rompen_el_grafo(checkpointer):
    modelo = guion(pide("buscar_pedidos", {"cliente_id": "ciento dos"}), AIMessage(content="¿Cuál es el número?"))
    pasos = await preguntar(construir_grafo(modelo, checkpointer), "t1", "pedidos")
    assert pasos[2]["tipo"] == "resultado_herramienta" and "error" in str(pasos[2]["resultado"]).lower()
    assert pasos[-1]["tipo"] == "respuesta"


async def test_recursion_limit_corta_un_loop_infinito(checkpointer):
    loop = guion(*(pide("buscar_pedidos", {"cliente_id": 102}, f"c{i}") for i in range(50)))
    pasos = await preguntar(construir_grafo(loop, checkpointer), "t1", "loop")
    assert f"límite de {RECURSION_LIMIT} pasos" in pasos[-1]["texto"]
    assert len(loop.recibidos) <= RECURSION_LIMIT


# --- Persistencia ------------------------------------------------------------


async def test_recuerda_la_sesion_despues_de_reconectar(tmp_path):
    db = str(tmp_path / "checkpoints.sqlite")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        modelo = guion(pide("buscar_pedidos", {"cliente_id": 102}), AIMessage(content="3 pedidos, $14.500."))
        await preguntar(construir_grafo(modelo, saver), "sesion-a", "¿Cliente 102?")

    # conexión nueva, como si el programa se hubiera reiniciado
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        modelo = guion(AIMessage(content="El último fue el 5042."))
        await preguntar(construir_grafo(modelo, saver), "sesion-a", "¿Y el último?")
        historial = modelo.recibidos[0]
        assert [type(m).__name__ for m in historial[1:]] == [
            "HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "HumanMessage",
        ]
        assert "14500" in historial[3].content  # el resultado de la herramienta del turno anterior

        # otro thread_id no ve nada de esa conversación
        otro = guion(AIMessage(content="¿De qué cliente?"))
        await preguntar(construir_grafo(otro, saver), "sesion-b", "¿Y el último?")
        assert len(otro.recibidos[0]) == 2  # system + la pregunta


async def test_reiniciar_sesion_funciona_con_una_base_nueva_y_borra_solo_ese_thread(checkpointer):
    app = construir_grafo(guion(AIMessage(content="hola"), AIMessage(content="chau")), checkpointer)
    await reiniciar_sesion(checkpointer, "nunca-usado")  # base recién creada: no tiene que fallar
    await preguntar(app, "a", "uno")
    await preguntar(app, "b", "dos")

    await reiniciar_sesion(checkpointer, "a")
    assert (await app.aget_state(config_de_sesion("a"))).values == {}
    assert len((await app.aget_state(config_de_sesion("b"))).values["messages"]) == 2


# --- Historial y traza -------------------------------------------------------


def test_recortar_historial_largo_empieza_en_un_mensaje_del_usuario():
    mensajes: list[BaseMessage] = []
    for i in range(200):
        mensajes += [HumanMessage(content=f"pregunta {i} " * 20), AIMessage(content=f"respuesta {i} " * 20)]
    recortado = recortar_historial(mensajes)
    assert len(recortado) < len(mensajes)
    assert isinstance(recortado[0], HumanMessage)
    assert recortado[-1] is mensajes[-1]
    assert MAX_TOKENS_HISTORIAL > 0


def test_formato_del_log():
    log = como_log([
        {"tipo": "usuario", "texto": "¿Cliente 102?"},
        {"tipo": "llamada_herramienta", "herramienta": "buscar_pedidos", "argumentos": {"cliente_id": 102}},
        {"tipo": "resultado_herramienta", "herramienta": "buscar_pedidos", "resultado": {"pedidos": 3}},
        {"tipo": "respuesta", "texto": "3 pedidos."},
    ])
    assert log.splitlines() == [
        'Usuario: "¿Cliente 102?"',
        "→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)",
        '→ La herramienta devuelve: {"pedidos": 3}',
        'Respuesta: "3 pedidos."',
    ]
