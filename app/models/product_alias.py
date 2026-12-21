from __future__ import annotations

from sqlalchemy import ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.mixins import TimestampMixin


class ProductAlias(Base, TimestampMixin):
    """What a shop calls a product ("basmati rice") → the catalog product it
    picked for it ("1060 basmati rice"), with how often it was picked."""

    __tablename__ = "product_aliases"
    __table_args__ = (UniqueConstraint("user_id", "said", "inventory_id", name="uq_product_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    said: Mapped[str] = mapped_column(String(200), nullable=False)
    inventory_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("inventory.id", ondelete="CASCADE"), nullable=False
    )
    hits: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")

    def __repr__(self) -> str:
        return f"<ProductAlias user={self.user_id} said={self.said!r} inv={self.inventory_id} hits={self.hits}>"
