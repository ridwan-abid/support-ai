from datetime import datetime
from typing import Any

import httpx

from app.orders.base import OrderItem, OrderProvider, OrderRecord, OrderStatus

_STATUS_MAP: dict[str, OrderStatus] = {
    "pending": "CONFIRMED",
    "confirmed": "CONFIRMED",
    "processing": "PROCESSING",
    "fulfilled": "SHIPPED",
    "shipped": "SHIPPED",
    "completed": "DELIVERED",
    "delivered": "DELIVERED",
    "cancelled": "CANCELLED",
}

class StoreApiOrderProvider(OrderProvider):
    """Fetches and normalizes live customer orders from an external store REST API."""

    def __init__(self, base_url: str, api_token: str, timeout_seconds: float = 5.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {api_token}",
            "Accept": "application/json",
        }
        self._timeout = timeout_seconds

    def _map_to_order_record(self, raw: dict[str, Any]) -> OrderRecord:
        raw_status = str(raw.get("fulfillment_status", "confirmed")).lower()
        normalized_status: OrderStatus = _STATUS_MAP.get(raw_status, "CONFIRMED")

        raw_items: list[dict[str, Any]] = raw.get("line_items") or []
        items = [
            OrderItem(
                sku=str(line["sku"]),
                name=str(line["title"]),
                quantity=int(line["qty"]),
                unit_price=float(line["price"]),
            )
            for line in raw_items
        ]

        shipment: dict[str, Any] = raw.get("shipment") or {}
        return OrderRecord(
            order_id=str(raw["order_number"]).upper(),
            customer_id=str(raw["customer"]["id"]),
            customer_email=str(raw["customer"]["email"]).lower(),
            customer_name=str(raw["customer"]["full_name"]),
            status=normalized_status,
            total_amount=float(raw["grand_total"]),
            currency=str(raw.get("currency", "USD")),
            placed_at=datetime.fromisoformat(raw["created_at"]),
            shipping_address=str(raw["shipping"]["formatted_address"]),
            carrier=shipment.get("carrier"),
            tracking_number=shipment.get("tracking_code"),
            estimated_delivery=shipment.get("eta_date"),
            items=items,
        )

    def get_order(self, order_id: str) -> OrderRecord | None:
        normalized_id = order_id.strip().upper()
        with httpx.Client(timeout=self._timeout) as client:
            response = client.get(
                f"{self._base_url}/v1/orders/{normalized_id}",
                headers=self._headers,
            )
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return self._map_to_order_record(response.json())

    def list_orders_for_customer(self, customer_id: str) -> list[OrderRecord]:
        with httpx.Client(timeout=self._timeout) as client:
            response = client.get(
                f"{self._base_url}/v1/customers/{customer_id}/orders",
                headers=self._headers,
            )
            response.raise_for_status()
            rows = response.json().get("orders", [])
            return [self._map_to_order_record(row) for row in rows]