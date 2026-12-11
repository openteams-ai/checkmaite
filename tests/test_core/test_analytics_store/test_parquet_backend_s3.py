import fsspec.config
import pytest
from upath import UPath

from checkmaite.core._common.maite_evaluation_capability import MaiteEvaluationRecord
from checkmaite.core.analytics_store import ParquetBackend

pytestmark = pytest.mark.optional

s3fs = pytest.importorskip("s3fs")
moto_server = pytest.importorskip("moto.server")


@pytest.fixture
def s3_store(monkeypatch: pytest.MonkeyPatch):
    """Serve an isolated Moto S3 endpoint, with s3fs's listing cache on as it is by default."""
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    endpoint = f"http://{host}:{port}"

    # Polars reads these; s3fs reads the fsspec config below.
    storage_options = {
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_REGION": "us-east-1",
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_ALLOW_HTTP": "true",
    }
    for name, value in storage_options.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(
        fsspec.config.conf,
        "s3",
        {"client_kwargs": {"endpoint_url": endpoint, "region_name": "us-east-1"}, "use_listings_cache": True},
    )
    s3fs.S3FileSystem.clear_instance_cache()
    s3fs.S3FileSystem().call_s3("create_bucket", Bucket="checkmaite-test")
    try:
        yield "s3://checkmaite-test/analytics", storage_options
    finally:
        s3fs.S3FileSystem.clear_instance_cache()
        server.stop()


def _record(run_uid: str, output_value: float) -> MaiteEvaluationRecord:
    return MaiteEvaluationRecord(
        run_uid=run_uid,
        dataset_id="dataset",
        model_id="model",
        metric_id="metric",
        output_key="score",
        output_value=output_value,
    )


def test_s3_writes_final_objects_without_rename(s3_store, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second write to an existing S3 table succeeds and leaves only final ``.parquet`` objects.

    Regression test: the second write used to fail because Polars wrote a ``.tmp`` object
    s3fs's cached listing did not show, so renaming it raised ``FileNotFoundError``.
    """
    uri, storage_options = s3_store
    backend = ParquetBackend(uri, storage_options=storage_options)

    def reject_rename(*args, **kwargs):
        raise AssertionError("object-store writes must not rename")

    monkeypatch.setattr(UPath, "rename", reject_rename)
    backend.write([_record("first", 0.1)])
    backend.write([_record("second", 0.2)])

    rows = backend.query_sql("SELECT run_uid, output_value FROM maite_evaluation ORDER BY run_uid").rows()
    assert rows == [("first", 0.1), ("second", 0.2)]
    files = s3fs.S3FileSystem().find("checkmaite-test/analytics/maite_evaluation")
    assert len([path for path in files if path.endswith(".parquet")]) == 2
    assert not [path for path in files if path.endswith(".tmp")]
