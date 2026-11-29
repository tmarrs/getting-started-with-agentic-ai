from pathlib import Path

from pydantic import TypeAdapter

from business.product import Product


class ProductService:
    """Provides access to product catalog and inventory information."""

    def __init__(self) -> None:
        data_file = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "products.json"
        )

        self._products = TypeAdapter(list[Product]).validate_json(
            data_file.read_text(encoding="utf-8")
        )

    def get_product(self, product_name: str) -> Product | None:
        """Retrieve a product by its name.

        Args:
            product_name: Name of the requested product.

        Returns:
            Matching product, or None if not found.
        """
        normalized_name = product_name.strip().casefold()

        product = next(
            (
                item for item in self._products
                if item.name.casefold() == normalized_name
            ),
            None
        )

        return product