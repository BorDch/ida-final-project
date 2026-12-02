# SECOM project coding conventions

Keep research code explicit, readable, and small. Prefer descriptive names and straightforward control flow over compressed expressions or extra abstractions.

- Leave one blank line after a function signature when the body has no docstring. Keep a docstring immediately after the signature when present.
- Separate distinct operations with blank lines. Use two blank lines between top-level functions and classes.
- Break long calls, conditions, and data structures across lines with consistent indentation.
- Add useful type annotations and concise docstrings to nontrivial functions. Comments should explain scientific or mathematical choices that are not obvious from the code.
- Keep data validation, model fitting, evaluation, and reporting responsibilities clear. Avoid unnecessary classes, wrappers, and frameworks.
- Preserve the verified baseline's data identity, saved split, fold configuration, preprocessing order, models, metrics, thresholds, and output schemas unless a later task explicitly changes the scientific design.
- Fit learned preprocessing only within training folds. Never use the held-out test set for development decisions.
- Do not run an automatic formatter that removes intentional visual spacing. Use focused tests and baseline parity checks after readability changes.
- Keep raw data, local environments, caches, credentials, and machine-specific files out of Git.
