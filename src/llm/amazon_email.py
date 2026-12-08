"""The model's reading of an Amazon email: is it an order confirmation, and what was bought.

One structured call per email. The products' categories are constrained to the project's blueprint (an enum of
its leaf keys plus ``unknown``, as in ``classify``); without a blueprint they are free short labels. The order
number is also looked for with a regex, which wins over the model's answer when the two differ: it is the key
that makes an order unique.
"""

from __future__ import annotations

import html as html_lib
import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from src.llm.base import LLMClient
from src.llm.classify import UNKNOWN, Leaf, leaf_categories

logger = logging.getLogger(__name__)

MAX_TEXT = 12_000
ORDER_NUMBER_RE = re.compile(r"\b(\d{3}-\d{7}-\d{7})\b")
EMAIL_KINDS = ("order_confirmation", "shipping", "delivery", "refund", "return", "other")


class AmazonItem(BaseModel):
    name: str = Field(description="The product as written in the email, shortened to its essence (brand, model), max 120 chars")
    quantity: float = Field(default=1, description="Units ordered (1 when not stated)")
    unit_price: float | None = Field(default=None, description="Price of one unit, or null")
    line_total: float | None = Field(default=None, description="Price of the line (unit price × quantity), or null")
    category: str = Field(description="The spending category of this product")
    confidence: float = Field(ge=0, le=1, description="How sure you are of the category")


class AmazonEmailReading(BaseModel):
    email_kind: Literal["order_confirmation", "shipping", "delivery", "refund", "return", "other"] = Field(
        description="order_confirmation ONLY for the email Amazon sends when an order is placed (products, prices, "
        "order total). A shipping or delivery notice, a refund, a return label, a review request or marketing is not."
    )
    order_number: str | None = Field(default=None, description="The Amazon order number (3-7-7 digits), or null")
    order_date: str | None = Field(default=None, description="The order date, YYYY-MM-DD, or null")
    total: float | None = Field(default=None, description="The order total charged, positive, or null")
    currency: str | None = Field(default=None, description="ISO 4217 code of the total, e.g. EUR")
    items: list[AmazonItem] = Field(default_factory=list, description="The products of the order (empty when not an order confirmation)")
    summary: str = Field(description="One sentence in the email's language: what was bought, for whom if stated")
    confidence: float = Field(ge=0, le=1, description="How sure you are of kind, total and products")


SYSTEM_PROMPT = """You read the emails Amazon sends to a customer and extract the order they describe, for a personal finance tracker.
Rules:
- email_kind is order_confirmation only for the "order placed / thank you for your order" email that lists the products and the order total. Shipping and delivery updates, refunds, returns, review requests, subscription reminders and marketing are not orders: give the kind, an empty items list and a short summary.
- Products: one entry per line, with the quantity and the prices as written. Never invent prices: null when absent. The order total is the amount charged (including shipping, after discounts, gift cards excluded when the email says so).
- Each product gets a spending category. {category_rule}
- confidence per product is your honest probability the category is right (below 0.6 when guessing). Dates are YYYY-MM-DD. The summary never contains addresses, names of other people or card numbers."""

BLUEPRINT_RULE = "Answer with the key of exactly one listed category, or `unknown` when none fits."
FREE_RULE = "Use a short lowercase label (1-2 words, e.g. groceries, baby, electronics, clothing, home, health, books, toys)."


def strip_html(html: str) -> str:
    """A rough text of an HTML body: scripts and styles dropped, tags to spaces, entities decoded, whitespace folded."""
    text = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", html or "")
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d|table)>", "\n", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def email_text(plain: str | None, html: str | None) -> str:
    """The plain text when the email has one, else the HTML read as text; capped for the prompt."""
    text = (plain or "").strip()
    if len(text) < 40 and html:
        text = strip_html(html)
    return text[:MAX_TEXT]


def find_order_number(*texts: str | None) -> str | None:
    for text in texts:
        if text:
            found = ORDER_NUMBER_RE.search(text)
            if found:
                return found.group(1)
    return None


def _schema(leaves: list[Leaf]) -> type[BaseModel]:
    if not leaves:
        return AmazonEmailReading
    allowed = Literal[tuple([leaf.key for leaf in leaves] + [UNKNOWN])]  # type: ignore[valid-type]
    item = create_model("AmazonItemConstrained", __base__=AmazonItem, category=(allowed, Field(description="The key of the product's category")))
    return create_model("AmazonEmailReadingConstrained", __base__=AmazonEmailReading, items=(list[item], Field(default_factory=list)))  # type: ignore[valid-type]


def _categories_text(blueprint: dict[str, Any], leaves: list[Leaf]) -> str:
    if not leaves:
        return ""
    lines = []
    for leaf in leaves:
        extra = f" — {leaf.description}" if leaf.description else ""
        examples = f" (e.g. {', '.join(leaf.examples[:4])})" if leaf.examples else ""
        if leaf.kind == "income":
            continue
        lines.append(f"- {leaf.key}: {leaf.path}{extra}{examples}")
    instructions = (blueprint.get("instructions") or "").strip()
    owner = f"Owner's instructions:\n{instructions}\n\n" if instructions else ""
    return f"{owner}Categories (answer with the key before the colon):\n" + "\n".join(lines) + "\n\n"


def _user_prompt(subject: str, sender: str, date: str, text: str, blueprint: dict[str, Any], leaves: list[Leaf]) -> str:
    return (
        _categories_text(blueprint, leaves)
        + f"Email from: {sender}\nDate: {date}\nSubject: {subject}\n\nBody:\n\"\"\"\n{text}\n\"\"\""
    )


async def read_amazon_email(
    llm: LLMClient, subject: str, sender: str, date: str, text: str, blueprint: dict[str, Any]
) -> AmazonEmailReading:
    """One structured call. Raises ``LLMError`` when the provider is unavailable."""
    leaves = [leaf for leaf in leaf_categories(blueprint or {}) if leaf.kind != "income"]
    rule = BLUEPRINT_RULE if leaves else FREE_RULE
    system = SYSTEM_PROMPT.format(category_rule=rule)
    answer = await llm.structured(system, _user_prompt(subject, sender, date, text, blueprint or {}, leaves), _schema(leaves))
    reading = AmazonEmailReading.model_validate(answer.model_dump())
    allowed = {leaf.key for leaf in leaves}
    for item in reading.items:
        if leaves and item.category not in allowed:
            item.category = UNKNOWN
    regex_number = find_order_number(subject, text)
    if regex_number and reading.order_number != regex_number:
        reading.order_number = regex_number
    if reading.order_number and not ORDER_NUMBER_RE.fullmatch(reading.order_number.strip()):
        reading.order_number = regex_number
    return reading


__all__ = ["EMAIL_KINDS", "AmazonEmailReading", "AmazonItem", "email_text", "find_order_number", "read_amazon_email", "strip_html"]
