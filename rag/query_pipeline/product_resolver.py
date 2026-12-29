"""Resolve product references to the metadata stored with Jubilee chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from chromadb.api.types import Where


@dataclass(frozen=True)
class Product:
    canonical: str
    document: str
    policy_type: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class ProductResolution:
    products: tuple[Product, ...] = ()
    ambiguous: bool = False
    unresolved: bool = False
    matched_aliases: tuple[str, ...] = ()
    clarification: str | None = None

    @property
    def identified(self) -> bool:
        return bool(self.products)

    @property
    def status(self) -> str:
        if self.ambiguous:
            return "ambiguous"
        if self.unresolved:
            return "unresolved"
        if len(self.products) > 1:
            return "multiple"
        return "resolved" if self.products else "general"

    @property
    def resolved_product(self) -> str:
        return "; ".join(product.canonical for product in self.products)

    @property
    def documents(self) -> tuple[str, ...]:
        return tuple(product.document for product in self.products)


# Chroma currently stores the same policy_type for all products. `document`
# contains the product-specific value and is therefore the selective key.
POLICY_TYPE = "health_insurance_plans"
PRODUCTS = (
    Product(
        canonical="J-Care Johari",
        document="j_care_johari_brochure",
        policy_type=POLICY_TYPE,
        aliases=("J-Care Johari", "J Care Johari", "JCare Johari", "Johari"),
    ),
    Product(
        canonical="J-Care Junior",
        document="j_care_junior_brochure",
        policy_type=POLICY_TYPE,
        aliases=("J-Care Junior", "J Care Junior", "JCare Junior", "J-Care Jr", "Junior"),
    ),
    Product(
        canonical="J-Senior",
        document="j_senior_brochure",
        policy_type=POLICY_TYPE,
        aliases=("J-Senior", "J Senior", "JSenior", "J-Seniors"),
    ),
    Product(
        canonical="CoverBora",
        document="cover_bora_brochure",
        policy_type=POLICY_TYPE,
        aliases=("CoverBora", "Cover Bora", "Cover-Bora"),
    ),
    # J-Care is a separate brochure and is named explicitly in cross-product
    # evaluation questions, so it has its own exact document mapping.
    Product(
        canonical="J-Care",
        document="j_care_brochure",
        policy_type=POLICY_TYPE,
        aliases=("J-Care", "J Care", "JCare"),
    ),
)


def _alias_pattern(alias: str) -> re.Pattern[str]:
    words = re.findall(r"[A-Za-z0-9]+", alias)
    expression = r"[\W_]*".join(re.escape(word) for word in words)
    return re.compile(rf"(?<!\w){expression}(?!\w)", re.IGNORECASE)


_ALIASES = sorted(
    (
        (alias, product, _alias_pattern(alias))
        for product in PRODUCTS
        for alias in product.aliases
    ),
    key=lambda item: (-len(re.sub(r"\W", "", item[0])), item[0].casefold()),
)
_GENERIC_JCARE_FAMILY = re.compile(
    r"(?<!\w)j[\W_]*care\s+(?:products?|plans?|variants?|options?)(?!\w)",
    re.IGNORECASE,
)


def _resolve_text(text: str, *, explicit: bool = False) -> ProductResolution:
    if not isinstance(text, str) or not text.strip():
        return ProductResolution(unresolved=explicit)

    if _GENERIC_JCARE_FAMILY.search(text) and not re.search(
        r"(?<!\w)(?:j[\W_]*care[\W_]*johari|johari|j[\W_]*care[\W_]*junior|junior)(?!\w)",
        text,
        re.IGNORECASE,
    ):
        return ProductResolution(
            ambiguous=True,
            clarification="Please specify which J-Care product you mean: J-Care, J-Care Johari, or J-Care Junior.",
        )

    candidates = []
    for alias, product, pattern in _ALIASES:
        for match in pattern.finditer(text):
            candidates.append((match.start(), match.end(), alias, product))
    candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0], item[2].casefold()))

    accepted: list[tuple[int, int, str, Product]] = []
    for candidate in candidates:
        start, end, _, _ = candidate
        if any(start < kept_end and end > kept_start for kept_start, kept_end, _, _ in accepted):
            continue
        accepted.append(candidate)

    # Preserve the order in which distinct products appeared in the text.
    accepted.sort(key=lambda item: item[0])
    products = []
    aliases = []
    seen = set()
    for _, _, alias, product in accepted:
        if product.document not in seen:
            products.append(product)
            aliases.append(alias)
            seen.add(product.document)

    if explicit and not products:
        return ProductResolution(unresolved=True)
    return ProductResolution(products=tuple(products), matched_aliases=tuple(aliases))


def resolve_products(
    question: str,
    explicit_selection: str | list[str] | tuple[str, ...] | None = None,
) -> ProductResolution:
    """Resolve question mentions, or an explicit selection which takes priority.

    The evaluation sentinel ``Cross-document`` is deliberately treated as no
    explicit product so product mentions in the question can resolve normally.
    """
    if explicit_selection is not None:
        if isinstance(explicit_selection, str):
            selections = [explicit_selection]
        else:
            selections = list(explicit_selection)
        selections = [item.strip() for item in selections if isinstance(item, str) and item.strip()]
        if selections and all(item.casefold() == "cross-document" for item in selections):
            explicit_selection = None
        elif selections:
            results = [_resolve_text(selection, explicit=True) for selection in selections]
            if any(result.ambiguous or result.unresolved for result in results):
                return next(result for result in results if result.ambiguous or result.unresolved)
            products = []
            aliases = []
            seen = set()
            for result in results:
                for product, alias in zip(result.products, result.matched_aliases):
                    if product.document not in seen:
                        products.append(product)
                        aliases.append(alias)
                        seen.add(product.document)
            return ProductResolution(products=tuple(products), matched_aliases=tuple(aliases))
        else:
            return ProductResolution(unresolved=True)

    return _resolve_text(question)


def product_where(resolution: ProductResolution) -> Where | None:
    """Build a Chroma filter using the discriminating stored product metadata."""
    if not resolution.products:
        return None
    if len(resolution.products) == 1:
        return {"document": resolution.products[0].document}
    return {"document": {"$in": list(resolution.documents)}}
