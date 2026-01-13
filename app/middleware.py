"""Middleware for rate limiting and error handling."""
from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from app.config import settings
from core.utils import redis_client
import time
from typing import Callable


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware using Redis."""
    
    # Endpoints exempt from rate limiting
    EXEMPT_PATHS = {"/health", "/", "/docs", "/openapi.json", "/redoc"}
    EXEMPT_PREFIXES = ["/tasks/", "/static/"]
    
    async def dispatch(self, request: Request, call_next: Callable):
        if not settings.RATE_LIMIT_ENABLED:
            return await call_next(request)
        
        # Skip rate limiting for exempt paths
        path = request.url.path
        if path in self.EXEMPT_PATHS:
            return await call_next(request)
        
        # Skip rate limiting for exempt prefixes (like task polling)
        for prefix in self.EXEMPT_PREFIXES:
            if path.startswith(prefix):
                return await call_next(request)
        
        # Get client IP
        client_ip = request.client.host if request.client else "unknown"
        rate_limit_key = f"rate_limit:{client_ip}"
        
        try:
            redis = redis_client()
            current = redis.get(rate_limit_key)
            
            if current is None:
                # First request
                redis.setex(rate_limit_key, settings.RATE_LIMIT_WINDOW, 1)
            else:
                current_count = int(current)
                if current_count >= settings.RATE_LIMIT_REQUESTS:
                    return JSONResponse(
                        status_code=429,
                        content={
                            "error": "Rate limit exceeded",
                            "message": f"Maximum {settings.RATE_LIMIT_REQUESTS} requests per {settings.RATE_LIMIT_WINDOW} seconds"
                        },
                        headers={"Retry-After": str(settings.RATE_LIMIT_WINDOW)}
                    )
                redis.incr(rate_limit_key)
            
            return await call_next(request)
            
        except Exception:
            # If Redis fails, allow request through
            return await call_next(request)


class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    """Global error handling middleware."""
    
    async def dispatch(self, request: Request, call_next: Callable):
        try:
            return await call_next(request)
        except HTTPException:
            raise
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Internal server error",
                    "message": str(e) if settings.API_RELOAD else "An error occurred"
                }
            )

