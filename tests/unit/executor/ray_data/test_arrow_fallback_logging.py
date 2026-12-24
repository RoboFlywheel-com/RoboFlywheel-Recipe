from __future__ import annotations

import io
import logging
from collections.abc import Iterator

import pytest

pytest.importorskip("ray")

from ray.data import DataContext
from ray.data._internal import logging as ray_logging
from ray.data._internal.tensor_extensions import arrow

from recipe.executor.ray_data.diagnostics import configure_arrow_object_fallback


class LargePayload:
    value = "preserved business value"

    def __repr__(self) -> str:
        return "PAYLOAD_MUST_NOT_APPEAR" + "x" * 262144


@pytest.fixture
def captured_arrow_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[logging.Logger, list[io.StringIO]]]:
    logger = logging.getLogger(arrow.__name__)
    streams = [io.StringIO(), io.StringIO()]
    handlers = [logging.StreamHandler(stream) for stream in streams]
    monkeypatch.setattr(logger, "handlers", handlers)
    monkeypatch.setattr(logger, "filters", [])
    monkeypatch.setattr(logger, "level", logging.DEBUG)
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(arrow, "log_once", lambda _: True)
    monkeypatch.setattr(DataContext.get_current(), "enable_fallback_to_arrow_object_ext_type", None)
    yield logger, streams
    for handler in handlers:
        handler.close()


@pytest.mark.parametrize("fallback", [None, True, False])
def test_conversion_preserves_payload_or_error_without_dumping_objects(
    captured_arrow_logs: tuple[logging.Logger, list[io.StringIO]],
    fallback: bool | None,
) -> None:
    _, streams = captured_arrow_logs
    configure_arrow_object_fallback()
    # Ray can restore another Dataset's context after the Worker was initialized.
    DataContext.get_current().enable_fallback_to_arrow_object_ext_type = fallback
    if fallback is False:
        with pytest.raises(arrow.ArrowConversionError):
            arrow.convert_to_pyarrow_array([LargePayload()], "item")
    else:
        result = arrow.convert_to_pyarrow_array([LargePayload()], "item")
        assert result.to_pylist()[0].value == LargePayload.value
    for stream in streams:
        text = stream.getvalue()
        assert len(text.encode()) < 2048
        assert "PAYLOAD_MUST_NOT_APPEAR" not in text
        if fallback is not True:
            assert "Failed to convert column 'item'" in text
            assert "exception_type=ArrowConversionError" in text


def test_filter_survives_ray_logging_reconfiguration_and_is_idempotent(
    captured_arrow_logs: tuple[logging.Logger, list[io.StringIO]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger, streams = captured_arrow_logs
    parent = logging.getLogger("ray.data")
    monkeypatch.setattr(parent, "handlers", [])
    monkeypatch.setattr(parent, "level", parent.level)
    monkeypatch.setattr(parent, "propagate", parent.propagate)
    configure_arrow_object_fallback()
    installed = tuple(logger.filters)
    try:
        for dataset in ("first", "second"):
            ray_logging.update_dataset_logger_for_worker(dataset)
            configure_arrow_object_fallback()
            assert tuple(logger.filters) == installed
            assert DataContext.get_current().enable_fallback_to_arrow_object_ext_type is True
        cached_record = logger.makeRecord(
            logger.name,
            logging.DEBUG,
            __file__,
            1,
            "Full details for Arrow conversion error on column 'item': %s",
            (LargePayload(),),
            (ValueError, ValueError("PAYLOAD_MUST_NOT_APPEAR"), None),
        )
        cached_record.exc_text = "PAYLOAD_MUST_NOT_APPEAR"
        logger.handle(cached_record)
        assert all("PAYLOAD_MUST_NOT_APPEAR" not in stream.getvalue() for stream in streams)
    finally:
        for handler in parent.handlers:
            handler.close()


def test_unrelated_diagnostics_and_real_errors_keep_their_details(
    captured_arrow_logs: tuple[logging.Logger, list[io.StringIO]],
) -> None:
    logger, streams = captured_arrow_logs
    configure_arrow_object_fallback()
    logger.debug("unrelated debug details")
    logger.warning("actionable warning")
    error = ValueError("real failure details")
    logger.error("conversion failed", exc_info=(ValueError, error, None))
    for stream in streams:
        text = stream.getvalue()
        assert "unrelated debug details" in text
        assert "actionable warning" in text
        assert "ValueError: real failure details" in text
