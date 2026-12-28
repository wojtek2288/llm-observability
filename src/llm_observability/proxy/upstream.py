import httpx

from llm_observability.config import UpstreamSettings


class UpstreamClient:
    def __init__(
        self,
        settings: UpstreamSettings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.base_url.rstrip("/"),
            timeout=httpx.Timeout(
                settings.timeout_seconds,
                connect=settings.connect_timeout_seconds,
            ),
            limits=httpx.Limits(
                max_connections=settings.max_connections,
                max_keepalive_connections=settings.max_keepalive_connections,
                keepalive_expiry=settings.keepalive_expiry_seconds,
            ),
            http2=settings.http2,
            transport=transport,
        )

    @property
    def base_url(self) -> str:
        return self._settings.base_url

    async def health(self) -> httpx.Response:
        return await self._client.get("/health")

    async def list_models(self) -> httpx.Response:
        return await self._client.get("/v1/models")

    async def post_raw(
        self,
        path: str,
        content: bytes,
        headers: dict[str, str],
    ) -> httpx.Response:
        return await self._client.post(path, content=content, headers=headers)

    async def open_stream(
        self,
        path: str,
        content: bytes,
        headers: dict[str, str],
    ) -> httpx.Response:
        req = self._client.build_request("POST", path, content=content, headers=headers)
        return await self._client.send(req, stream=True)

    async def aclose(self) -> None:
        await self._client.aclose()
