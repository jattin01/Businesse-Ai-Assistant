from __future__ import annotations

import pytest


@pytest.mark.parametrize("path", ["/health", "/privacy-policy"])
async def test_default_security_headers(client, path):
    response = await client.get(path)

    assert response.status_code == 200
    csp = response.headers["content-security-policy"]
    assert "default-src 'none'" in csp
    assert "frame-ancestors 'self'" in csp
    assert response.headers["x-frame-options"] == "SAMEORIGIN"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "camera=()" in response.headers["permissions-policy"]


async def test_docs_csp_allows_swagger_assets(client):
    response = await client.get("/docs")

    assert response.status_code == 200
    csp = response.headers["content-security-policy"]
    assert "https://cdn.jsdelivr.net" in csp
    assert response.headers["x-frame-options"] == "SAMEORIGIN"


async def test_headers_not_duplicated(client):
    response = await client.get("/health")

    assert len(response.headers.get_list("content-security-policy")) == 1
    assert len(response.headers.get_list("x-frame-options")) == 1


@pytest.mark.parametrize("path", ["/", "/health", "/privacy-policy"])
async def test_head_requests_supported(client, path):
    response = await client.head(path)

    assert response.status_code == 200
    assert "content-security-policy" in response.headers
