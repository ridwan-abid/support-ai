from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import (
    decode_verification_token,
    issue_verification_token,
    require_api_key,
)
from app.db.repository import get_or_create_customer, write_audit_log
from app.db.session import get_db
from app.orders.base import OrderProvider, OrderRecord
from app.orders.provider import get_order_provider

router = APIRouter(tags=["Orders & Verification"], dependencies=[Depends(require_api_key)])

class CustomerVerifyRequest(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=64)
    email: str = Field(..., min_length=3, max_length=255)

class CustomerVerifyResponse(BaseModel):
    verified: bool
    customer_id: str
    verification_token: str
    expires_in_seconds: int

@router.post("/customers/verify", response_model=CustomerVerifyResponse)
def verify_customer(
    payload: CustomerVerifyRequest,
    db: Session = Depends(get_db),
    order_provider: OrderProvider = Depends(get_order_provider),
) -> CustomerVerifyResponse:
    """Verify customer identity via order_id + email and issue a signed verification token."""
    normalized_order_id = payload.order_id.strip().upper()
    normalized_email = payload.email.strip().lower()

    order = order_provider.get_order(normalized_order_id)
    if order is None or order.customer_email.strip().lower() != normalized_email:
        write_audit_log(
            db,
            event_type="customer_verification",
            actor_ref=normalized_email,
            resource_type="order",
            resource_id=normalized_order_id,
            outcome="denied",
            details={"reason": "order_id_or_email_mismatch"},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Order number and email address do not match our records.",
        )
    get_or_create_customer(
        db,
        customer_id=order.customer_id,
        email=order.customer_email,
        name=order.customer_name,
    )

    token = issue_verification_token(
        customer_id=order.customer_id,
        email=order.customer_email,
    )

    write_audit_log(
        db,
        event_type="customer_verification",
        actor_ref=order.customer_id,
        resource_type="order",
        resource_id=order.order_id,
        outcome="allowed",
        details={"email": normalized_email},
    )

    return CustomerVerifyResponse(
        verified=True,
        customer_id=order.customer_id,
        verification_token=token,
        expires_in_seconds=settings.verification_token_ttl_minutes * 60,
    )

@router.get("/orders/{order_id}", response_model=OrderRecord)
def get_order_details(
    order_id: str,
    x_verification_token: str | None = Header(default=None, alias="X-Verification-Token"),
    db: Session = Depends(get_db),
    order_provider: OrderProvider = Depends(get_order_provider),
) -> OrderRecord:
    """Return order details only if the signed verification token proves ownership."""
    normalized_order_id = order_id.strip().upper()
    if not x_verification_token:
        write_audit_log(
            db,
            event_type="order_access",
            actor_ref="unverified",
            resource_type="order",
            resource_id=normalized_order_id,
            outcome="denied",
            details={"reason": "missing_verification_token"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Customer verification required via X-Verification-Token header.",
        )

    claims = decode_verification_token(x_verification_token)
    order = order_provider.get_order(normalized_order_id)

    if order is None:
        write_audit_log(
            db,
            event_type="order_access",
            actor_ref=claims.customer_id,
            resource_type="order",
            resource_id=normalized_order_id,
            outcome="denied",
            details={"reason": "order_not_found"},
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order {normalized_order_id} not found.",
        )

    if (
        order.customer_id != claims.customer_id
        or order.customer_email.strip().lower() != claims.email
    ):
        write_audit_log(
            db,
            event_type="order_access",
            actor_ref=claims.customer_id,
            resource_type="order",
            resource_id=order.order_id,
            outcome="denied",
            details={
                "reason": "ownership_mismatch",
                "owner_customer_id": order.customer_id,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to access this order.",
        )

    write_audit_log(
        db,
        event_type="order_access",
        actor_ref=claims.customer_id,
        resource_type="order",
        resource_id=order.order_id,
        outcome="allowed",
    )

    return order