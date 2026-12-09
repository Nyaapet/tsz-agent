import asyncio
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, Field, StringConstraints, ValidationError

from tsz_agent.config import Settings


class BalanceUnavailable(Exception):
    pass


class DeepSeekBalanceInfo(BaseModel):
    currency: Literal["CNY", "USD"]
    total_balance: Annotated[str, StringConstraints(pattern=r"^-?[0-9]+(\.[0-9]+)?$")]


class DeepSeekBalance(BaseModel):
    balance_infos: list[DeepSeekBalanceInfo] = Field(min_length=1)


async def read_balance(settings: Settings) -> DeepSeekBalance:
    key = settings.deepseek_api_key
    if key is None or not key.get_secret_value():
        raise BalanceUnavailable
    try:
        async with asyncio.timeout(5), httpx.AsyncClient(trust_env=False) as client:
            response = await client.get(
                "https://api.deepseek.com/user/balance",
                headers={"Authorization": f"Bearer {key.get_secret_value()}"},
            )
            if response.status_code != 200:
                raise BalanceUnavailable
            return DeepSeekBalance.model_validate_json(response.content)
    except (TimeoutError, httpx.HTTPError, ValidationError):
        raise BalanceUnavailable from None
