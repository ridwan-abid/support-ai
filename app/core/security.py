import base64
import hashlib
import hmac
import json
import time

from fastapi import Header, HTTPException, status
from pydantic import BaseModel

from app.core.config import settings


class VerifiedCustomerClaims(BaseModel):
    customer_id: str
    email: str
    exp: int

def require_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-key"),
) -> str:
    """Validate machine-to-machine X-API-Key header using constant-time comparison."""
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.n8n_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header."
        )
    return x_api_key

def _compute_signature(encoded_payload: str) -> str:
    digest = hmac.new(
        settings.verification_secret_key.encode("utf-8"),
        encoded_payload.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")

def issue_verification_token(customer_id: str, email: str) -> str:
    """Mint a short-lived HMAC-SHA256 token proving customer ownership."""
    claims = VerifiedCustomerClaims(
        customer_id=customer_id,
        email=email,
        exp=int(time.time()) + (settings.verification_token_ttl_minutes * 60),
    )

    raw_bytes = claims.model_dump_json().encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw_bytes).decode("ascii").rstrip("=")
    signature = _compute_signature(encoded)
    return f"{encoded}.{signature}"


def decode_verification_token(token: str) -> VerifiedCustomerClaims:
    """Verify signature and expiration of a customer verification token."""
    parts = token.strip().split(".")
    if len(parts) != 2:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed verification token.",
        )
    encoded_payload, provided_sig = parts
    expected_sig = _compute_signature(encoded_payload)
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid verification token signature.",
        )

    padding = "=" * (-len(encoded_payload) % 4)
    try:
        decoded_bytes = base64.urlsafe_b64decode(encoded_payload + padding)
        claims = VerifiedCustomerClaims.model_validate(json.loads(decoded_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Corrupt verification token payload.",
        ) from exc

    if claims.exp < int(time.time()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Verification token has expired. Please re-verify your order and email.",
        )

    return claims