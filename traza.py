"""Convierte los mensajes de cada turno en una traza ReAct legible (para el .log) y estructurada (para el .json)."""

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage


def pasos_del_turno(mensajes: list[BaseMessage]) -> list[dict[str, Any]]:
    """Los mensajes nuevos de un turno → [usuario, decisión de herramienta, resultado, ..., respuesta]."""
    pasos: list[dict[str, Any]] = []
    for m in mensajes:
        if isinstance(m, HumanMessage):
            pasos.append({"tipo": "usuario", "texto": m.content})
        elif isinstance(m, AIMessage) and m.tool_calls:
            for llamada in m.tool_calls:
                pasos.append({"tipo": "llamada_herramienta", "herramienta": llamada["name"], "argumentos": llamada["args"]})
        elif isinstance(m, ToolMessage):
            pasos.append({"tipo": "resultado_herramienta", "herramienta": m.name, "resultado": _como_json(m.content)})
        elif isinstance(m, AIMessage):
            pasos.append({"tipo": "respuesta", "texto": m.content})
    return pasos


def _como_json(contenido: Any) -> Any:
    try:
        return json.loads(contenido)
    except (TypeError, ValueError):
        return contenido


def como_log(pasos: list[dict[str, Any]]) -> str:
    lineas = []
    for p in pasos:
        match p["tipo"]:
            case "usuario":
                lineas.append(f'Usuario: "{p["texto"]}"')
            case "llamada_herramienta":
                args = ", ".join(f"{k}={v!r}" for k, v in p["argumentos"].items())
                lineas.append(f"→ El agente decide usar la herramienta: {p['herramienta']}({args})")
            case "resultado_herramienta":
                lineas.append(f"→ La herramienta devuelve: {json.dumps(p['resultado'], ensure_ascii=False)}")
            case "respuesta":
                lineas.append(f'Respuesta: "{p["texto"]}"')
    return "\n".join(lineas)


def cantidad_de_llamadas(pasos: list[dict[str, Any]]) -> int:
    return sum(p["tipo"] == "llamada_herramienta" for p in pasos)
