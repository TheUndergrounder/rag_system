#!/usr/bin/env python
"""
Скрипт запуска FastAPI-сервера.
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )