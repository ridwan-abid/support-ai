from functools import lru_cache
from datetime import datetime, timedelta, timezone

from app.orders.base import OrderItem, OrderProvider, OrderRecord

from app.core.config import settings


class MockOrderProvider(OrderProvider):
    """In-memory order store seeded with realistic scenarios matching Veloce Gear policies."""

    def __init__(self) -> None:
        now = datetime.now(timezone.utc)
        seeded: list[OrderRecord] = [
            OrderRecord(
                order_id="ORD-1001",
                customer_id="cust_alice",
                customer_email="alice@example.com",
                customer_name="Alice Vance",
                status="SHIPPED",
                total_amount=89.99,
                placed_at=now - timedelta(days=2),
                shipping_address="742 Evergreen Terrace, Springfield, IL 62704",
                carrier="UPS",
                tracking_number="1Z999AA10123456784",
                estimated_delivery="2026-12-08",
                items=[
                    OrderItem(
                        sku="VG-PACK-20L",
                        name="Veloce Trail Backpack 20L",
                        quantity=1,
                        unit_price=89.99,
                    )
                ],
            ),
            OrderRecord(
                order_id="ORD-1002",
                customer_id="cust_alice",
                customer_email="alice@example.com",
                customer_name="Alice Vance",
                status="CONFIRMED",
                total_amount=49.99,
                placed_at=now - timedelta(minutes=20),  # Within 60-min cancellation window
                shipping_address="742 Evergreen Terrace, Springfield, IL 62704",
                items=[
                    OrderItem(
                        sku="VG-CHRG-65W",
                        name="Veloce 65W GaN Fast Charger",
                        quantity=1,
                        unit_price=49.99,
                    )
                ],
            ),
            OrderRecord(
                order_id="ORD-2001",
                customer_id="cust_bob",
                customer_email="bob@example.com",
                customer_name="Bob Mercer",
                status="DELIVERED",
                total_amount=340.00,  # Exceeds $250 refund escalation threshold
                placed_at=now - timedelta(days=6),
                shipping_address="1901 Market St, Apt 4B, San Francisco, CA 94103",
                carrier="FedEx",
                tracking_number="784910293847",
                estimated_delivery="2026-12-03",
                items=[
                    OrderItem(
                        sku="VG-JKT-PRO",
                        name="Veloce All-Weather Shell Jacket",
                        quantity=1,
                        unit_price=340.00,
                    )
                ],
            ),
            OrderRecord(
                order_id="ORD-3001",
                customer_id="cust_claire",
                customer_email="claire@example.com",
                customer_name="Claire Lin",
                status="PROCESSING",
                total_amount=129.00,
                placed_at=now - timedelta(minutes=45),
                shipping_address="88 Beacon St, Boston, MA 02108",
                items=[
                    OrderItem(
                        sku="VG-BUDS-ANC",
                        name="Veloce Pulse ANC Earbuds",
                        quantity=1,
                        unit_price=129.00,
                    )
                ],
            ),
        ]
        self._orders: dict[str, OrderRecord] = {
            order.order_id.upper(): order for order in seeded
        }
    def get_order(self, order_id: str) -> OrderRecord | None:
        return self._orders.get(order_id.strip().upper())

    def list_orders_for_customer(self, customer_id: str) -> list[OrderRecord]:
        return [
            order
            for order in self._orders.values()
            if order.customer_id == customer_id
        ]

_mock_provider = MockOrderProvider()

@lru_cache(maxsize=1)
def get_order_provider() -> OrderProvider:
    """FastAPI dependency returning the configured OrderProvider implementation."""
    if settings.order_provider_backend == "store_api":
        if not settings.store_api_base_url or not settings.store_api_token:
            raise ValueError(
                "STORE_API_BASE_URL and STORE_API_TOKEN must be configured when "
                "ORDER_PROVIDER_BACKEND='store_api'."
            )
        from app.orders.store_provider import StoreApiOrderProvider

        return StoreApiOrderProvider(
            base_url=settings.store_api_base_url,
            api_token=settings.store_api_token,
        )
    return _mock_provider