"""El grafo del agente: estado, nodo del modelo, nodo de herramientas y la arista condicional que arma el ciclo ReAct.

    START → agente ──(¿pidió una herramienta?)──→ herramientas ──→ agente   (ciclo)
                   └─────────────(no)───────────→ END
"""

import os

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import TOOLS

RECURSION_LIMIT = 10        # techo de pasos por pregunta: corta cualquier loop antes de gastar de más
MAX_TOKENS_HISTORIAL = 4000  # lo que le paso al modelo de la conversación guardada (el resto queda en el checkpoint)

SYSTEM_PROMPT = """Sos un asistente de atención a clientes que responde preguntas sobre clientes y pedidos.
Reglas:
- Los datos salen SIEMPRE de las herramientas: nunca inventes números, nombres ni fechas.
- Si una herramienta devuelve un error, leelo: si podés corregir los argumentos (por ejemplo, con una de las sugerencias), reintentá; si no, pedile al usuario lo que haga falta.
- Si hay más de un cliente posible, preguntá cuál antes de seguir.
- Si la respuesta ya está en la conversación, no hace falta volver a llamar a la herramienta.
- Respondé en español, breve, con los montos en pesos con separador de miles (ej. $14.500)."""


class AgentState(MessagesState):
    """Estado del agente. Hereda de MessagesState el campo `messages`, que ya trae el reducer
    add_messages: cada nodo devuelve sólo los mensajes nuevos y se suman al historial."""


def crear_modelo() -> BaseChatModel:
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), temperature=0)


def recortar_historial(mensajes: list[BaseMessage]) -> list[BaseMessage]:
    """Si la conversación crece mucho, le paso al modelo sólo lo último que entra en MAX_TOKENS_HISTORIAL.
    Corta siempre en un mensaje del usuario, para no dejar una respuesta de herramienta sin su pedido."""
    return trim_messages(
        mensajes,
        max_tokens=MAX_TOKENS_HISTORIAL,
        strategy="last",
        token_counter=count_tokens_approximately,
        start_on="human",
    )


def construir_grafo(modelo: BaseChatModel, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    modelo_con_herramientas = modelo.bind_tools(TOOLS)

    async def llamar_modelo(state: AgentState) -> dict[str, list[BaseMessage]]:
        # el modelo decide solo: responder o pedir una herramienta (no hay if/else de rutas)
        mensajes = [SystemMessage(SYSTEM_PROMPT), *recortar_historial(state["messages"])]
        respuesta = await modelo_con_herramientas.ainvoke(mensajes)
        return {"messages": [respuesta]}

    grafo = StateGraph(AgentState)
    grafo.add_node("agente", llamar_modelo)
    # handle_tool_errors: si una herramienta lanza una excepción, el error vuelve al modelo como mensaje
    grafo.add_node("herramientas", ToolNode(TOOLS, handle_tool_errors=True))

    grafo.add_edge(START, "agente")
    # tools_condition devuelve "tools" si el último mensaje pide una herramienta, o END si es la respuesta final
    grafo.add_conditional_edges("agente", tools_condition, {"tools": "herramientas", END: END})
    grafo.add_edge("herramientas", "agente")  # el resultado vuelve al modelo: este es el ciclo

    return grafo.compile(checkpointer=checkpointer)


def config_de_sesion(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
