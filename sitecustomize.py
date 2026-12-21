"""Install only the post-import finder in this interpreter (also runs under spawn)."""

import os
import sys

try:
    from h3_opt.runtime import install

    install()
except Exception as error:
    print(f"[h3-opt pid={os.getpid()}] bootstrap disabled: {error!r}", file=sys.stderr)
    if os.environ.get("H3_OPT_STRICT", "0").lower() in {"1", "true", "yes", "on"}:
        # Python's site module otherwise swallows ordinary startup exceptions.
        raise SystemExit(1) from error
