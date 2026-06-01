import sys

from app import build_ui

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    ui = build_ui()
    ui.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
    )
