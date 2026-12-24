"""Single-loop resource sampling session with bounded failure-isolated fan-out."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from recipe.common.observability.resources.models import (
    MAX_RESOURCE_OBSERVATIONS,
    ResourceObservation,
    ResourceObservationSample,
)

MAX_RESOURCE_PROVIDERS = 16
MAX_RESOURCE_CONSUMERS = 8


class ResourceProvider(Protocol):
    name: str

    def sample(self) -> ResourceObservationSample: ...

    def close(self) -> None: ...


class ResourceSampleConsumer(Protocol):
    name: str
    enabled: bool

    def consume(self, sample: ResourceObservationSample) -> None: ...


@dataclass(frozen=True, slots=True)
class ResourceComponentHealth:
    name: str
    failures: int
    last_error_type: str | None


@dataclass(frozen=True, slots=True)
class ResourceSamplingHealth:
    running: bool
    closed: bool
    polls: int
    provider_health: tuple[ResourceComponentHealth, ...]
    consumer_health: tuple[ResourceComponentHealth, ...]


@dataclass(slots=True)
class _MutableHealth:
    failures: int = 0
    last_error_type: str | None = None

    def fail(self, error: BaseException) -> None:
        self.failures += 1
        self.last_error_type = type(error).__name__


class CallbackResourceConsumer:
    """Small adapter suitable for either the Evidence or metrics consumer boundary."""

    def __init__(
        self,
        name: str,
        callback: Callable[[ResourceObservationSample], None],
        *,
        enabled: bool = True,
    ) -> None:
        if not name.strip():
            raise ValueError("consumer name must be non-empty")
        self.name = name
        self.enabled = enabled
        self._callback = callback

    def consume(self, sample: ResourceObservationSample) -> None:
        self._callback(sample)


class EvidenceResourceConsumer(CallbackResourceConsumer):
    def __init__(
        self,
        callback: Callable[[ResourceObservationSample], None],
        *,
        enabled: bool = True,
    ) -> None:
        super().__init__("evidence", callback, enabled=enabled)


class MetricsResourceConsumer(CallbackResourceConsumer):
    def __init__(
        self,
        callback: Callable[[ResourceObservationSample], None],
        *,
        enabled: bool = True,
    ) -> None:
        super().__init__("metrics", callback, enabled=enabled)


class ResourceSamplingSession:
    """Own at most one polling thread and deliver each poll once to every consumer."""

    def __init__(
        self,
        providers: tuple[ResourceProvider, ...],
        consumers: tuple[ResourceSampleConsumer, ...],
        *,
        interval_seconds: float,
        clock: Callable[[], str] | None = None,
    ) -> None:
        if not providers or len(providers) > MAX_RESOURCE_PROVIDERS:
            raise ValueError(f"providers must contain 1..{MAX_RESOURCE_PROVIDERS} entries")
        if len(consumers) > MAX_RESOURCE_CONSUMERS:
            raise ValueError(f"consumers exceed limit {MAX_RESOURCE_CONSUMERS}")
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        provider_names = [provider.name for provider in providers]
        consumer_names = [consumer.name for consumer in consumers]
        if len(provider_names) != len(set(provider_names)):
            raise ValueError("provider names must be unique")
        if len(consumer_names) != len(set(consumer_names)):
            raise ValueError("consumer names must be unique")
        self._providers = providers
        self._consumers = tuple(consumer for consumer in consumers if consumer.enabled)
        self._interval_seconds = interval_seconds
        self._clock = clock or _utc_now
        self._stop_event = threading.Event()
        self._poll_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._polls = 0
        self._provider_health = {name: _MutableHealth() for name in provider_names}
        self._consumer_health = {name: _MutableHealth() for name in consumer_names}

    @property
    def health(self) -> ResourceSamplingHealth:
        with self._state_lock:
            return ResourceSamplingHealth(
                running=self._thread is not None and self._thread.is_alive(),
                closed=self._closed,
                polls=self._polls,
                provider_health=tuple(
                    ResourceComponentHealth(name, item.failures, item.last_error_type)
                    for name, item in sorted(self._provider_health.items())
                ),
                consumer_health=tuple(
                    ResourceComponentHealth(name, item.failures, item.last_error_type)
                    for name, item in sorted(self._consumer_health.items())
                ),
            )

    def start(self) -> bool:
        with self._state_lock:
            if self._closed or not self._consumers:
                return False
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._sampling_loop,
                name="resource-sampling-session",
                daemon=True,
            )
            self._thread.start()
            return True

    def sample_now(self) -> ResourceObservationSample | None:
        if not self._consumers:
            return None
        with self._poll_lock:
            observations: list[ResourceObservation] = []
            identities: set[tuple[object, ...]] = set()
            for provider in self._providers:
                try:
                    sample = provider.sample()
                except Exception as error:
                    with self._state_lock:
                        self._provider_health[provider.name].fail(error)
                    continue
                for item in sample.observations:
                    identity = (
                        item.metric_name,
                        item.scope,
                        item.source,
                        item.subject,
                        item.physical_group,
                    )
                    if identity in identities:
                        with self._state_lock:
                            self._provider_health[provider.name].fail(
                                ValueError("duplicate resource observation identity")
                            )
                        continue
                    if len(observations) >= MAX_RESOURCE_OBSERVATIONS:
                        with self._state_lock:
                            self._provider_health[provider.name].fail(
                                ValueError("resource observation limit exceeded")
                            )
                        break
                    identities.add(identity)
                    observations.append(item)
            combined = ResourceObservationSample(self._clock(), tuple(observations))
            for consumer in self._consumers:
                try:
                    consumer.consume(combined)
                except Exception as error:
                    with self._state_lock:
                        self._consumer_health[consumer.name].fail(error)
            with self._state_lock:
                self._polls += 1
            return combined

    def stop(self) -> None:
        self._stop_event.set()
        with self._state_lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(1.0, self._interval_seconds * 2))
        with self._state_lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        self.stop()
        for provider in self._providers:
            try:
                provider.close()
            except Exception as error:
                with self._state_lock:
                    self._provider_health[provider.name].fail(error)

    def _sampling_loop(self) -> None:
        self.sample_now()
        while not self._stop_event.wait(self._interval_seconds):
            self.sample_now()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
