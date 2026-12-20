"""Allow running as `python -m dma_budget`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
