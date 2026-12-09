import asyncio
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, Field, StringConstraints, ValidationError

from tsz_agent.config import Settings

MAX_BALANCE_RESPONSE_BYTES = 16 * 1024


class BalanceUnavailable(Exception):
    pass


class DeepSeekBalanceInfo(BaseModel):
    currency: Literal["CNY", "USD"]
    total_balance: Annotated[str, StringConstraints(pattern=r"^-?[0-9]+(\.[0-9]+)?$")]


class DeepSeekBalance(BaseModel):
    balance_infos: list[DeepSeekBalanceInfo] = Field(min_length=1)


async def read_balance(settings: Settings) -> DeepSeekBalance:
    key = settings.deepseek_api_key
    if key is None or not (token := key.get_secret_value()) or not token.isascii():
        raise BalanceUnavailable
    try:
        async with (
            asyncio.timeout(5),
            httpx.AsyncClient(trust_env=False) as client,
            client.stream(
                "GET",
                "https://api.deepseek.com/user/balance",
                headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
            ) as response,
        ):
            if response.status_code != 200:
                raise BalanceUnavailable
            # Do not let an upstream decoder expand a chunk before the size check.
            if response.headers.get("Content-Encoding", "identity").strip().lower() != "identity":
                raise BalanceUnavailable
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > MAX_BALANCE_RESPONSE_BYTES:
                    raise BalanceUnavailable
                body.extend(chunk)
            return DeepSeekBalance.model_validate_json(body)
    except (TimeoutError, httpx.HTTPError, ValidationError):
        raise BalanceUnavailable from None
