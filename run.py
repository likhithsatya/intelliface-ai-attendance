import os

from waitress import serve

from app import create_app

if __name__ == "__main__":
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "5000"))
    print(f"IntelliFace is at http://{host}:{port}")
    serve(create_app(), host=host, port=port, threads=8)
