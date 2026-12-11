# [M3 NEW FILE] Canonical order schemas and abstract OrderProvider interface.
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

OrderStatus = Literal["CONFIRMED", "PROCESSING", "SHIPPED", "DELIVERED", "CANCELLED"]


class OrderItem(BaseModel):
    sku: str
    name: str
    quantity: int
    unit_price: float


class OrderRecord(BaseModel):
    order_id: str
    customer_id: str
    customer_email: str
    customer_name: str
    status: OrderStatus
    total_amount: float
    currency: str = "USD"
    placed_at: datetime
    shipping_address: str
    carrier: str | None = None
    tracking_number: str | None = None
    estimated_delivery: str | None = None
    items: list[OrderItem] = Field(default_factory=list[OrderItem])


class OrderProvider(ABC):
    """Abstract interface for order backends (Mock, WooCommerce, Shopify, ERP)."""

    @abstractmethod
    def get_order(self, order_id: str) -> OrderRecord | None:
        """Fetch an order by case-insensitive order ID, or None if not found."""

    @abstractmethod
    def list_orders_for_customer(self, customer_id: str) -> list[OrderRecord]:
        """Return all orders belonging to a verified customer_id."""