"""Explicit offline binding of an exclusively owned provider database."""

import argparse
import asyncio

from app.commerce_provider.api import create_app, lifespan
from app.commerce_provider.merchant_api import bind


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-exclusive", required=True, choices=["demo-store"])
    parser.parse_args()
    app = create_app()
    async with lifespan(app):
        print(await bind(app.state.commerce_core))


if __name__ == "__main__":
    asyncio.run(main())
