"""Base de datos de pedidos simulada (en memoria). Las consultas son async, como lo serían contra una base real."""

import asyncio
import unicodedata
from difflib import get_close_matches
from typing import TypedDict


class Cliente(TypedDict):
    cliente_id: int
    nombre: str
    ciudad: str


class Pedido(TypedDict):
    pedido_id: int
    cliente_id: int
    fecha: str
    total: int


CLIENTES: list[Cliente] = [
    {"cliente_id": 101, "nombre": "Panadería Rivas", "ciudad": "Córdoba"},
    {"cliente_id": 102, "nombre": "Acme Logística S.A.", "ciudad": "Buenos Aires"},
    {"cliente_id": 205, "nombre": "García Hnos.", "ciudad": "Rosario"},
    {"cliente_id": 206, "nombre": "García & Asociados", "ciudad": "Mendoza"},
    {"cliente_id": 310, "nombre": "Ferretería El Tornillo", "ciudad": "La Plata"},
]

PEDIDOS: list[Pedido] = [
    {"pedido_id": 4980, "cliente_id": 101, "fecha": "2026-08-12", "total": 1800},
    {"pedido_id": 5001, "cliente_id": 102, "fecha": "2026-09-03", "total": 4200},
    {"pedido_id": 5010, "cliente_id": 101, "fecha": "2026-09-21", "total": 2600},
    {"pedido_id": 5017, "cliente_id": 102, "fecha": "2026-10-15", "total": 3800},
    {"pedido_id": 5023, "cliente_id": 205, "fecha": "2026-10-02", "total": 2100},
    {"pedido_id": 5031, "cliente_id": 206, "fecha": "2026-10-28", "total": 9900},
    {"pedido_id": 5038, "cliente_id": 101, "fecha": "2026-11-05", "total": 3100},
    {"pedido_id": 5042, "cliente_id": 102, "fecha": "2026-11-20", "total": 6500},
    {"pedido_id": 5047, "cliente_id": 205, "fecha": "2026-11-24", "total": 5300},
]

LATENCIA_SIMULADA = 0.05  # segundos, como si fuera una consulta de red


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes, para que "Garcia" encuentre "García"."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(sin_tildes.lower().split())


async def buscar_clientes_por_nombre(nombre: str) -> list[Cliente]:
    await asyncio.sleep(LATENCIA_SIMULADA)
    buscado = normalizar(nombre)
    return [c for c in CLIENTES if buscado and buscado in normalizar(c["nombre"])]


async def nombres_parecidos(nombre: str) -> list[str]:
    await asyncio.sleep(LATENCIA_SIMULADA)
    por_normalizado = {normalizar(c["nombre"]): c["nombre"] for c in CLIENTES}
    parecidos = get_close_matches(normalizar(nombre), por_normalizado, n=3, cutoff=0.5)
    return [por_normalizado[p] for p in parecidos]


async def obtener_cliente(cliente_id: int) -> Cliente | None:
    await asyncio.sleep(LATENCIA_SIMULADA)
    return next((c for c in CLIENTES if c["cliente_id"] == cliente_id), None)


async def pedidos_de_cliente(cliente_id: int) -> list[Pedido]:
    await asyncio.sleep(LATENCIA_SIMULADA)
    return sorted((p for p in PEDIDOS if p["cliente_id"] == cliente_id), key=lambda p: p["fecha"])
