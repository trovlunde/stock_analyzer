"""Settings shared by every test."""

import os

# Keep the developer's own .env out of the tests: load_dotenv() would otherwise put
# real API keys, SMTP or database settings into them. Set at import time because some
# modules call load_dotenv() when they are imported.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
