"""CLI wrapper: ``python -m tajweed_embeddings.build.rulepack --check``."""
from __future__ import annotations

from typing import Optional, Sequence

from ..dsl.compiler import main as _compiler_main


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _compiler_main(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["main"]
