from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the morphogenic live monitor UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import uvicorn
    except ModuleNotFoundError:
        raise SystemExit("Missing dependency: uvicorn. Run `pip install -r requirements.txt`.")

    try:
        from painting_engine.live_monitor import app
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing dependency: {exc.name}. Run `pip install -r requirements.txt`.")

    uvicorn.run(app, host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
