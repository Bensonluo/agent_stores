"""Application side of the private merchant transport."""

from dataclasses import dataclass
from urllib.parse import quote

import httpx
from fastapi import HTTPException

from app.config.settings import settings
from app.models.database.merchant import Membership, MerchantStore


@dataclass
class Merchant:
    member: Membership
    store: MerchantStore

    @property
    def writable(self) -> bool:
        return settings.MERCHANT_WRITE_ENABLED and self.member.role == "operator"

    async def call(self, path: str, method: str = "GET", **kwargs):
        if (
            not settings.MERCHANT_ENABLED
            or settings.COMMERCE_PROVIDER_MODE != "external"
            or settings.COMMERCE_EXTERNAL_PROVIDER_URL
            or not settings.MERCHANT_TOKEN
            or settings.MERCHANT_TOKEN == settings.COMMERCE_PROVIDER_TOKEN
        ):
            raise HTTPException(503, "SOURCE_DISABLED")
        return await self._send(
            path, method, settings.COMMERCE_PROVIDER_URL, settings.MERCHANT_TOKEN, **kwargs
        )

    async def _send(self, path, method, url, token, *, transport=None, **kwargs):
        headers = {
            "Authorization": "Bearer " + token,
            "X-Store": self.store.id,
            "X-Store-Label": quote(self.store.display_name, safe=""),
            "X-Dataset": self.store.dataset_id,
            "X-Actor": self.member.actor_ref,
            **kwargs.pop("headers", {}),
        }
        try:
            async with httpx.AsyncClient(
                **({"transport": transport} if transport is not None else {}),
                base_url=url.rstrip("/") + "/internal/merchant/v1/",
                timeout=settings.COMMERCE_PROVIDER_TIMEOUT_SECONDS,
                trust_env=False,
            ) as client:
                result = await client.request(method, path, headers=headers, **kwargs)
            data = result.json()
            if not isinstance(data, dict):
                raise ValueError()
        except (httpx.HTTPError, ValueError):
            raise HTTPException(503, "SOURCE_UNAVAILABLE") from None
        if result.status_code in {404, 409, 422}:
            raise HTTPException(
                result.status_code,
                data.get("detail") if isinstance(data.get("detail"), str) else "INVALID",
            )
        if not result.is_success:
            raise HTTPException(503, "SOURCE_UNAVAILABLE")
        return data
