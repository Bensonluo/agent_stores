"""Local-only administration of existing accounts."""

import argparse
import asyncio
import getpass
from uuid import UUID, uuid4

from app.models.database import (  # noqa: F401  Register User relationships in a standalone CLI.
    message,
    session,
)
from app.models.database.merchant import Membership, MembershipEvent, MerchantStore
from app.models.database.user import User


async def assign(db, user_id, dataset, role, by, *, store_id="demo-store", commit=True):
    user = await db.get(User, user_id)
    if not user or user.is_guest or (not user.is_active and role != "revoke"):
        raise ValueError("Active account required")
    store = await db.get(MerchantStore, store_id)
    if not store:
        if role == "revoke" or store_id != "demo-store":
            raise ValueError("Unknown store")
        db.add(MerchantStore(id="demo-store", dataset_id=dataset, display_name="Agent Store"))
        await db.flush()
    elif store.dataset_id != dataset:
        raise ValueError("Dataset mismatch")
    m = await db.get(Membership, (user_id, store_id))
    if not m:
        if role == "revoke":
            raise ValueError("Unknown member")
        m = Membership(store_id=store_id, user_id=user_id, actor_ref=str(uuid4()))
        db.add(m)
    m.active = role != "revoke"
    if m.active:
        m.role = role
    db.add(MembershipEvent(actor_ref=m.actor_ref, granted_by=by, action=role))
    if commit:
        await db.commit()


async def main():
    from app.api.database import async_session_maker

    p = argparse.ArgumentParser()
    p.add_argument("user_id", type=int)
    p.add_argument("dataset", type=UUID)
    p.add_argument("role", choices=["viewer", "operator", "revoke"])
    a = p.parse_args()
    async with async_session_maker() as db:
        await assign(db, a.user_id, str(a.dataset), a.role, getpass.getuser())


if __name__ == "__main__":
    asyncio.run(main())
