from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import app.models  # ensure all ORM models are registered before mapper use
from app.core.config import settings
from app.core.redis import init_redis, close_redis
from app.core.security_headers import SecurityHeadersMiddleware
from app.services.muril_service import muril_service
from app.api.v1.auth import router as auth_router
from app.api.v1.chat import router as chat_router
from app.api.v1.customers import router as customers_router
from app.api.v1.home import router as home_router
from app.api.v1.inventory import router as inventory_router
from app.api.v1.notifications import router as notifications_router
from app.api.v1.pages import router as pages_router
from app.api.v1.profile import router as profile_router
from app.api.v1.reminders import router as reminders_router


@asynccontextmanager
async def lifespan(application: FastAPI):
    await init_redis()
    if settings.muril_enabled:
        await muril_service.initialize()
    yield
    await close_redis()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(SecurityHeadersMiddleware)

app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(customers_router)
app.include_router(home_router)
app.include_router(inventory_router)
app.include_router(notifications_router)
app.include_router(pages_router)
app.include_router(profile_router)
app.include_router(reminders_router)


@app.head("/", include_in_schema=False)
@app.get("/")
async def root() -> dict:
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
    }


@app.head("/health", include_in_schema=False)
@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}
