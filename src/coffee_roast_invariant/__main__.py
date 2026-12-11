"""Package module entrypoint for running coffee_roast_invariant via python3 -m."""

from __future__ import annotations

import json
import sys

from coffee_roast_invariant.cli import main


def run_entrypoint(argv: list[str] | None = None) -> int:
    """Invoke CLI entrypoint and format unexpected top-level failures cleanly."""
    try:
        return int(main(argv))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        err_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        sys.stderr.write(json.dumps(err_payload) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
