from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"


class UpstreamSettings(BaseModel):
    base_url: str = "http://127.0.0.1:8080"
    timeout_seconds: float = 120.0
    connect_timeout_seconds: float = 10.0
    max_connections: int = 100
    max_keepalive_connections: int = 20
    keepalive_expiry_seconds: float = 30.0
    http2: bool = False


class TelemetrySettings(BaseModel):
    queue_maxsize: int = 8192
    inspection_queue_maxsize: int = 1024
    emit_structured_logs: bool = False
    entropy_spike_threshold: float | None = None


class ObservabilitySettings(BaseModel):
    prometheus_enabled: bool = True
    prometheus_tag_labels: tuple[str, ...] = ("quant", "experiment")
    trace_store_enabled: bool = True
    trace_store_max_streams: int = 200
    trace_store_max_tokens_per_stream: int = 2048
    trace_store_max_anomalies: int = 500


class MisalignmentSettings(BaseModel):
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8091"
    timeout_seconds: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    queue_maxsize: int = Field(default=32, ge=1)
    max_chars: int = Field(default=16384, ge=1)
    threshold: float | None = Field(default=None, ge=0, le=1)


class LangfuseSettings(BaseModel):
    enabled: bool = False
    host: str = "http://127.0.0.1:3002"
    public_key: str = ""
    secret_key: str = ""
    timeout_seconds: float = 5.0
    queue_maxsize: int = 1024
    max_pending_streams: int = 512
    capture_input: bool = True
    capture_output: bool = True
    capture_token_telemetry: bool = True
    max_tokens_per_trace: int = 512


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_OBS_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    server: ServerSettings = Field(default_factory=ServerSettings)
    upstream: UpstreamSettings = Field(default_factory=UpstreamSettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
    misalignment: MisalignmentSettings = Field(default_factory=MisalignmentSettings)
