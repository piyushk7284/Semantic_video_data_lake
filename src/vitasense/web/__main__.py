import os
import threading
import webbrowser

import uvicorn


def main():
    host = os.environ.get("VITASENSE_WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("VITASENSE_WEB_PORT", "8000"))
    if os.environ.get("VITASENSE_WEB_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    uvicorn.run("vitasense.web.server:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
