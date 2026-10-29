#!/usr/bin/env python
"""
Script for launching the FastAPI server.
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
