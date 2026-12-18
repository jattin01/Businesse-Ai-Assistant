from __future__ import annotations

from pydantic import BaseModel, field_validator


class SendOTPRequest(BaseModel):
    email: str | None = None
    phone_number: str | None = None
    purpose: str = "login"


class SendOTPResponse(BaseModel):
    message: str
    destination: str
    expires_in_seconds: int
    debug_otp: str | None = None


class VerifyOTPRequest(BaseModel):
    phone_number: str
    otp: str
    purpose: str = "login"


class VerifyOTPResponse(BaseModel):
    message: str
    verified: bool
    access_token: str
    token_type: str
    user_id: int
    is_new_user: bool
    has_business: bool = False
    business_id: int | None = None
    business_name: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    is_new_user: bool
    user_id: int


class BusinessSetupRequest(BaseModel):
    business_name: str
    owner_name: str
    category: str | None = None


class BusinessSetupResponse(BaseModel):
    message: str
    business_id: int
    business_name: str


_VALID_SHOP_TYPES = ("kirana", "hardware", "medical", "garments", "general")


class ProfileSetupRequest(BaseModel):
    full_name: str
    user_type: str = "business"   # "business" | "customer"
    business_name: str | None = None  # required when user_type == "business"
    location: str | None = None       # optional, for business users
    shop_type: str = "general"        # kirana | hardware | medical | garments | general

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("must be at least 2 characters")
        if len(v) > 100:
            raise ValueError("must be at most 100 characters")
        return v

    @field_validator("user_type")
    @classmethod
    def validate_user_type(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("business", "customer"):
            raise ValueError("user_type must be 'business' or 'customer'")
        return v

    @field_validator("business_name")
    @classmethod
    def validate_business_name(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if len(v) < 2:
            raise ValueError("must be at least 2 characters")
        if len(v) > 100:
            raise ValueError("must be at most 100 characters")
        return v

    @field_validator("shop_type")
    @classmethod
    def validate_shop_type(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in _VALID_SHOP_TYPES:
            raise ValueError(f"shop_type must be one of: {', '.join(_VALID_SHOP_TYPES)}")
        return v


class ProfileSetupResponse(BaseModel):
    message: str
    user_id: int
    full_name: str
    user_type: str
    business_id: int | None = None
    business_name: str | None = None
    location: str | None = None
    shop_type: str | None = None


_VALID_PUSH_PLATFORMS = ("android", "ios", "web")


class PushTokenRegisterRequest(BaseModel):
    token: str
    platform: str | None = None
    device_id: str | None = None
    app_version: str | None = None

    @field_validator("token")
    @classmethod
    def validate_token(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 32:
            raise ValueError("token looks too short to be a valid FCM token")
        return v

    @field_validator("platform")
    @classmethod
    def validate_platform(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip().lower()
        if v not in _VALID_PUSH_PLATFORMS:
            raise ValueError(f"platform must be one of: {', '.join(_VALID_PUSH_PLATFORMS)}")
        return v

    @field_validator("device_id", "app_version")
    @classmethod
    def strip_optional_strings(cls, v: str | None) -> str | None:
        if v is None:
            return v
        value = v.strip()
        return value or None


class PushTokenRegisterResponse(BaseModel):
    message: str
    token_id: int
    is_active: bool
