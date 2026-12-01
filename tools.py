"""Herramientas del agente. El LLM decide cuál usar leyendo SOLO el docstring y la descripción de
los argumentos, así que ahí explico qué hace cada una, cuándo usarla y qué devuelve si algo falla."""

from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

import database as db


class BuscarClienteInput(BaseModel):
    nombre: str = Field(
        min_length=2,
        description="Nombre del cliente o parte del nombre, tal como lo escribió el usuario (ej. 'Acme', 'García').",
    )


class BuscarPedidosInput(BaseModel):
    cliente_id: int = Field(gt=0, description="Número de cliente (ej. 102). Si sólo tenés el nombre, usá antes buscar_cliente.")


@tool(args_schema=BuscarClienteInput)
async def buscar_cliente(nombre: str) -> dict[str, Any]:
    """Busca clientes en la base de datos por nombre (o parte del nombre, sin importar mayúsculas ni tildes) y devuelve su cliente_id, nombre completo y ciudad. Usala cuando el usuario se refiere a un cliente por su nombre en lugar de su número, para obtener el cliente_id que necesita buscar_pedidos. Si hay varios clientes que coinciden, NO elijas uno: preguntale al usuario cuál es (por ejemplo por la ciudad). Si no encuentra ninguno devuelve un error con nombres parecidos; si alguna sugerencia coincide claramente con lo que quiso decir el usuario, volvé a buscar con ese nombre."""
    encontrados = await db.buscar_clientes_por_nombre(nombre)
    if not encontrados:
        return {
            "error": f"No hay ningún cliente que se llame '{nombre}'.",
            "sugerencias": await db.nombres_parecidos(nombre),
        }
    return {"cantidad": len(encontrados), "clientes": encontrados}


@tool(args_schema=BuscarPedidosInput)
async def buscar_pedidos(cliente_id: int) -> dict[str, Any]:
    """Consulta los pedidos de un cliente por su cliente_id numérico. Devuelve la cantidad de pedidos, el total gastado en pesos y la lista de pedidos (pedido_id, fecha AAAA-MM-DD y monto), ordenada del más viejo al más nuevo: el último de la lista es el pedido más reciente. Usala para preguntas sobre cantidad de pedidos, gasto total, último pedido o para comparar clientes (llamala una vez por cada cliente). Si el cliente_id no existe devuelve un error."""
    cliente = await db.obtener_cliente(cliente_id)
    if cliente is None:
        return {"error": f"No existe el cliente con id {cliente_id}. Si el usuario dio un nombre, buscalo con buscar_cliente."}
    pedidos = await db.pedidos_de_cliente(cliente_id)
    return {
        "cliente_id": cliente_id,
        "cliente": cliente["nombre"],
        "pedidos": len(pedidos),
        "total": sum(p["total"] for p in pedidos),
        "detalle": [{"pedido_id": p["pedido_id"], "fecha": p["fecha"], "total": p["total"]} for p in pedidos],
    }


TOOLS: list[BaseTool] = [buscar_cliente, buscar_pedidos]
