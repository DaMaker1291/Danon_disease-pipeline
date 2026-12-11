"""``python -m danon.audit`` keeps running the temporal-leakage audit."""

from danon.audit.legacy import main

if __name__ == "__main__":
    raise SystemExit(main())
