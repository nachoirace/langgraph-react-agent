"""Corre el agente.

    python main.py --demo                               # escenarios de prueba → trazas/traza_react.json y .log
    python main.py --thread mi-sesion "¿Cuántos pedidos tuvo el cliente 102?"
    python main.py --thread mi-sesion "¿Y el último?"   # misma sesión: recuerda lo anterior, aunque reinicies el programa
"""

import argparse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from graph import RECURSION_LIMIT, config_de_sesion, construir_grafo, crear_modelo
from traza import cantidad_de_llamadas, como_log, pasos_del_turno

load_dotenv()

BASE = Path(__file__).parent
DB_CHECKPOINTS = str(BASE / "checkpoints.sqlite")  # acá queda guardada la memoria de cada thread_id
CARPETA_TRAZAS = BASE / "trazas"

# Cada escenario es una sesión (thread_id) con uno o más mensajes del usuario
ESCENARIOS: list[dict[str, Any]] = [
    {
        "titulo": "Ejemplo de la consigna + memoria de la sesión",
        "thread_id": "demo-cliente-102",
        "mensajes": ["¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?", "¿Y el último?"],
    },
    {
        "titulo": "Multi-paso secuencial: el 2do paso necesita el resultado del 1ro",
        "thread_id": "demo-multipaso",
        "mensajes": ["¿Cuánto gastó en total la Panadería Rivas y cuándo fue su último pedido?"],
    },
    {
        "titulo": "Multi-paso: comparar dos clientes (la herramienta se llama 2 veces)",
        "thread_id": "demo-comparacion",
        "mensajes": ["¿Quién gastó más en total, el cliente 205 o el 206? ¿Por cuánta diferencia?"],
    },
    {
        "titulo": "Error de la herramienta → aclaración → segundo intento",
        "thread_id": "demo-reintento",
        "mensajes": ["¿Cuántos pedidos tiene la Ferretería El Tornilo?", "Sí, esa"],
    },
    {
        "titulo": "Información incompleta → pide aclaración",
        "thread_id": "demo-aclaracion",
        "mensajes": ["¿Cuántos pedidos tiene García?", "El de Rosario"],
    },
]


async def preguntar(app: CompiledStateGraph, thread_id: str, texto: str) -> list[dict[str, Any]]:
    """Un turno: manda el mensaje y devuelve los pasos ReAct que hizo el agente para responder."""
    config = config_de_sesion(thread_id)
    antes = len((await app.aget_state(config)).values.get("messages", []))
    try:
        resultado = await app.ainvoke({"messages": [HumanMessage(content=texto)]}, config=config)
    except GraphRecursionError:
        return [
            {"tipo": "usuario", "texto": texto},
            {"tipo": "respuesta", "texto": f"(cortado: superó el límite de {RECURSION_LIMIT} pasos)"},
        ]
    return pasos_del_turno(resultado["messages"][antes:])


async def reiniciar_sesion(checkpointer: AsyncSqliteSaver, thread_id: str) -> None:
    """Borra la memoria de un thread_id, para que el demo arranque de cero aunque ya se haya corrido antes."""
    await checkpointer.setup()  # en una base nueva las tablas recién se crean acá
    await checkpointer.adelete_thread(thread_id)


async def correr_demo() -> None:
    CARPETA_TRAZAS.mkdir(exist_ok=True)
    traza: dict[str, Any] = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        "recursion_limit": RECURSION_LIMIT,
        "escenarios": [],
    }
    bloques_log: list[str] = []

    async with AsyncSqliteSaver.from_conn_string(DB_CHECKPOINTS) as checkpointer:
        app = construir_grafo(crear_modelo(), checkpointer)
        for escenario in ESCENARIOS:
            await reiniciar_sesion(checkpointer, escenario["thread_id"])
            turnos = []
            for texto in escenario["mensajes"]:
                pasos = await preguntar(app, escenario["thread_id"], texto)
                turnos.append({"pasos": pasos, "llamadas_a_herramientas": cantidad_de_llamadas(pasos)})
            traza["escenarios"].append({**escenario, "turnos": turnos})
            bloque = f"=== {escenario['titulo']} (thread_id={escenario['thread_id']}) ===\n"
            bloque += "\n\n".join(como_log(t["pasos"]) for t in turnos)
            bloques_log.append(bloque)
            print(bloque + "\n")

    # Persistencia: cierro la conexión y abro una nueva, como si el programa se hubiera reiniciado
    async with AsyncSqliteSaver.from_conn_string(DB_CHECKPOINTS) as checkpointer:
        app = construir_grafo(crear_modelo(), checkpointer)
        texto = "Recordame de qué cliente estábamos hablando y cuánto gastó en total."
        pasos = await preguntar(app, "demo-cliente-102", texto)
        titulo = "Persistencia: misma sesión después de reiniciar (SQLite)"
        traza["escenarios"].append({
            "titulo": titulo,
            "thread_id": "demo-cliente-102",
            "mensajes": [texto],
            "turnos": [{"pasos": pasos, "llamadas_a_herramientas": cantidad_de_llamadas(pasos)}],
        })
        bloque = f"=== {titulo} (thread_id=demo-cliente-102) ===\n{como_log(pasos)}"
        bloques_log.append(bloque)
        print(bloque + "\n")

    (CARPETA_TRAZAS / "traza_react.json").write_text(json.dumps(traza, ensure_ascii=False, indent=2), encoding="utf-8")
    (CARPETA_TRAZAS / "traza_react.log").write_text("\n\n".join(bloques_log) + "\n", encoding="utf-8")
    print(f"Trazas guardadas en {CARPETA_TRAZAS}/")


async def correr_pregunta(thread_id: str, texto: str) -> None:
    async with AsyncSqliteSaver.from_conn_string(DB_CHECKPOINTS) as checkpointer:
        app = construir_grafo(crear_modelo(), checkpointer)
        print(como_log(await preguntar(app, thread_id, texto)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agente ReAct con LangGraph y memoria en SQLite.")
    parser.add_argument("pregunta", nargs="?", help="Pregunta para el agente.")
    parser.add_argument("--thread", default="sesion-1", help="thread_id de la sesión (default: sesion-1).")
    parser.add_argument("--demo", action="store_true", help="Corre los escenarios de prueba y guarda las trazas.")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Falta OPENAI_API_KEY. Copiá .env.example a .env y completala.")
    if args.demo:
        asyncio.run(correr_demo())
    elif args.pregunta:
        asyncio.run(correr_pregunta(args.thread, args.pregunta))
    else:
        parser.print_help()
