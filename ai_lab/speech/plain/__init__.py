"""The plain speech backends (Mac) and their host: no editor page, one runtime each.

The backends are named `<engine>_backend.py`, never after the runtime they
import: `server.py` runs as a script, so this folder is first on the path, and a
`piper.py` here would hide the real `piper` package.
"""
