"""Start the local API with the existing embedding and web environments."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
# The local embedding environment and the project .venv use the same Python version.
# Reuse the web packages already installed in the project environment.
web_packages = ROOT / ".venv" / "Lib" / "site-packages"
if web_packages.is_dir():
    sys.path.append(str(web_packages))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_app:app", host="127.0.0.1", port=8000)
