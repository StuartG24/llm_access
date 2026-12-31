"""Enable ``python -m llm_access`` by delegating to the CLI entry point."""

from llm_access.cli import main

raise SystemExit(main())
