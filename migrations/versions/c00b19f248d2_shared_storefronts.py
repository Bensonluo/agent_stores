"""Enable multiple stores while retaining every existing membership and favorite."""

import sqlalchemy as sa
from alembic import op

revision = "c00b19f248d2"
down_revision = "b7ac19423fa1"
branch_labels = None
depends_on = None


def change(rule):
    db = op.get_bind()
    checks = sa.inspect(db).get_check_constraints("merchant_stores")
    # SQLite batch copies omit unnamed checks. PostgreSQL assigns a constraint name.
    with op.batch_alter_table("merchant_stores") as batch:
        for check in checks:
            if check["name"] and "provider_id" in check["sqltext"]:
                batch.drop_constraint(check["name"], type_="check")
        batch.create_check_constraint("ck_merchant_source", rule)


def upgrade():
    change("provider_id='generated'")


def downgrade():
    if op.get_bind().scalar(sa.text("SELECT count(*) FROM merchant_stores WHERE id!='demo-store'")):
        raise RuntimeError("Cannot downgrade while additional stores exist")
    change("id='demo-store' AND provider_id='generated'")
