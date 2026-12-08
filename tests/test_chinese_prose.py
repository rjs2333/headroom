"""Chinese prose routing, real loopback protocol and public CCR recovery."""

from __future__ import annotations

import json
import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import tomllib
from fastapi.testclient import TestClient

from headroom.cache.compression_store import get_compression_store, reset_compression_store
from headroom.proxy.server import ProxyConfig, create_app
from headroom.transforms import chinese_prose as zh
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

ANCHORS = "2026年12月9日不得调整 JOB_17 的上限 <= 80毫秒，必须使用 C:\\logs\\run.txt。"
SUMMARY = f"安排复核，保留备查材料。{ANCHORS}"
SOURCE = (
    "请先查阅之前的协调说明，把大家已经确认的执行安排整理出来。日常沟通背景可合并描述，"
    "相关材料整理完毕以后统一交给负责复核的同事，供后续查证使用。期间发生的任何变化都要及时"
    "联系同事交换意见，等大家了解现场的情况之后再约定下一步待处理的事情。"
    "各方补充的说明都放在一起，方便复核的人顺着时间和经过查阅。在最终整理完成以后，"
    "请将用过的材料集中保管，方便以后遇到同类问题时继续查阅。" + ANCHORS
)


@pytest.fixture(autouse=True)
def setup_zh(tmp_path, monkeypatch):
    # Exercise metadata discovery even when running from a source checkout
    # with --no-install-project. The installed wheel declares this same entry.
    dist = tmp_path / "headroom_zh_test-0.dist-info"
    dist.mkdir()
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    entries = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["entry-points"]
    entry = entries["headroom.compressor"][zh.NAME]
    (dist / "entry_points.txt").write_text(f"[headroom.compressor]\n{zh.NAME} = {entry}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    monkeypatch.setenv("HEADROOM_REQUIRE_RUST_CORE", "false")
    monkeypatch.setenv("HEADROOM_TELEMETRY", "off")
    monkeypatch.setenv("HEADROOM_BEACON", "off")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.delenv("HEADROOM_ZH_ENDPOINT", raising=False)
    reset_compression_store()
    yield
    reset_compression_store()


def router(selected=True, **config):
    return ContentRouter(
        ContentRouterConfig(
            active_external_compressors=[zh.NAME] if selected else None,
            enable_kompress=False,
            **config,
        )
    )


@contextmanager
def local_model(monkeypatch, prediction=SUMMARY, status=200, finish_reason="stop"):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request))
            payload = json.dumps(
                {"choices": [{"finish_reason": finish_reason, "message": {"content": prediction}}]}
            ).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv(
            "HEADROOM_ZH_ENDPOINT", f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield requests
        finally:
            server.shutdown()
            thread.join()


def test_public_compress_and_retrieve(monkeypatch):
    source = SOURCE.removesuffix(ANCHORS) * 5 + ANCHORS
    with local_model(monkeypatch) as requests:
        app = create_app(
            ProxyConfig(
                optimize=True,
                compressors={zh.NAME},
                disable_kompress=True,
                cache_enabled=False,
                rate_limit_enabled=False,
                cost_tracking_enabled=False,
                subscription_tracking_enabled=False,
            )
        )
        with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345)) as client:
            body = {
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "Review the material."},
                    {"role": "assistant", "content": "I will read it."},
                    {"role": "tool", "content": source, "tool_call_id": "call_a"},
                    {"role": "user", "content": "Continue."},
                ],
            }
            default = client.post("/v1/compress", json=body)
            assert default.status_code == 200
            assert requests == []
            result = client.post("/v1/compress", json={**body, "config": {"mode": "ccr"}})
            assert result.status_code == 200, result.text
            data = result.json()
            assert data["tokens_saved"] > 0
            output = data["messages"][2]["content"]
            assert output.startswith(SUMMARY + "\n\n")
            digest = re.search(r"<<ccr:([0-9a-f]{24})>>$", output)[1]
            recovered = client.get(f"/v1/retrieve/{digest}")
            assert recovered.status_code == 200
            assert recovered.json()["original_content"] == source
        [(path, request)] = requests
        assert path == "/v1/chat/completions"
        assert request["stream"] is False
        assert request["messages"][-1] == {"role": "user", "content": source}


@pytest.mark.parametrize(
    "text",
    [
        "This is ordinary English prose. " * 20,
        SOURCE + "\nHere is an English paragraph within the document.",
        SOURCE + '\n```python\nprint("a")\n```',
        SOURCE + '\n{"answer": 1}',
        SOURCE + "\n2026-12-09 02:03:04 INFO job started",
        SOURCE + "\n名称 | 状态\n修改 | 已完成",
        SOURCE + "\n<<ccr:0123456789abcdeffedcba98>>",
        SOURCE + "\nRetrieve original: hash=123456789abc",
    ],
)
def test_declines_non_prose_without_inference(monkeypatch, text):
    with local_model(monkeypatch) as requests:
        assert (
            router().compress(text).compressed == router(selected=False).compress(text).compressed
        )
        assert requests == []


@pytest.mark.parametrize(
    "prediction",
    [
        SUMMARY.replace("<=", ">="),
        SUMMARY.replace("毫秒", "秒"),
        SUMMARY.replace("2026", "2027"),
        SUMMARY.replace("不得", "可以"),
        SUMMARY.replace("必须", ""),
        SUMMARY.replace("JOB_17", "JOB_170"),
        SUMMARY.replace("run.txt", "run.txt.bak"),
        SUMMARY + "<<ccr:0123456789abcdeffedcba98>>",
        SOURCE + "请再复核。",
        SOURCE[1:],  # marker overhead defeats the gain
    ],
)
def test_declines_anchor_loss_and_no_net_gain(monkeypatch, prediction):
    with local_model(monkeypatch, prediction) as requests:
        assert (
            router().compress(SOURCE).compressed
            == router(selected=False).compress(SOURCE).compressed
        )
        assert len(requests) == 1


@pytest.mark.parametrize(
    ("rule", "flipped"),
    [
        ("甲不允许自动重启。乙允许自动重启。", "乙不允许自动重启。甲允许自动重启。"),
        ("甲必须留档，乙负责复核。", "乙必须留档，甲负责复核。"),
        ("如果甲在场，乙负责复核。", "如果乙在场，甲负责复核。"),
        ("甲组上限 <= 80毫秒，乙组上限 <= 20毫秒。", "乙组上限 <= 80毫秒，甲组上限 <= 20毫秒。"),
    ],
)
def test_rejects_subject_swap_with_identical_anchors(monkeypatch, rule, flipped):
    # No anchors in the background, so dropping it is permitted when the rule
    # survives intact. The old anchor-only check accepted every flipped result.
    background = "本次说明面向值班人员，文中提到的处理流程由维护小组统一发布，详情可见内部工作台。"
    source = background * 6 + rule
    assert zh._anchors(source) == zh._anchors(flipped)
    with local_model(monkeypatch, flipped) as requests:
        result = router().compress(source)
        assert result.compressed == source
        assert len(requests) == 1
    with local_model(monkeypatch, rule) as requests:
        result = router().compress(source)
        assert result.strategy_chain == ["external:kompress_zh"]
        assert result.compressed.startswith(rule + "\n\n<<ccr:")
        assert len(requests) == 1


def test_reported_swap_reaches_model_and_keeps_original(monkeypatch):
    pad = "本次说明面向值班人员，文中提到的处理流程由维护小组统一发布，详情可以在内部工作台查阅。"
    source = pad * 6 + "甲不允许自动重启。乙允许自动重启。"
    with local_model(monkeypatch, "乙不允许自动重启。甲允许自动重启。") as requests:
        assert router().compress(source).compressed == source
        assert len(requests) == 1


@pytest.mark.parametrize(
    "options", [{"lossless": True}, {"ccr_inject_marker": False}, {"ccr_enabled": False}]
)
def test_marker_disabled_is_inert(monkeypatch, options):
    with local_model(monkeypatch) as requests:
        assert (
            router(**options).compress(SOURCE).compressed
            == router(selected=False, **options).compress(SOURCE).compressed
        )
        assert requests == []


def test_unavailable_ccr_drops_generated_result(monkeypatch):
    store = get_compression_store()
    monkeypatch.setattr(store, "exists", lambda _hash: False)
    with local_model(monkeypatch) as requests:
        assert router().compress(SOURCE).compressed == SOURCE
        assert len(requests) == 1


@pytest.mark.parametrize(
    "settings", [{"status": 503}, {"finish_reason": "length"}, {"prediction": None}]
)
def test_unavailable_or_invalid_model_response(monkeypatch, settings):
    with local_model(monkeypatch, **settings) as requests:
        assert router().compress(SOURCE).compressed == SOURCE
        assert len(requests) == 1


def test_missing_endpoint_and_no_remote_or_offline_socket(monkeypatch):
    def connection(*_args, **_kwargs):
        pytest.fail("the compressor tried to open a socket")

    monkeypatch.setattr(zh.http.client, "HTTPConnection", connection)
    assert router().compress(SOURCE).compressed == SOURCE
    monkeypatch.setenv("HEADROOM_ZH_ENDPOINT", "http://192.0.2.1:8000/v1/chat/completions")
    assert router().compress(SOURCE).compressed == SOURCE
    monkeypatch.setenv("HEADROOM_ZH_ENDPOINT", "http://127.0.0.1:8000/v1/chat/completions")
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    assert router().compress(SOURCE).compressed == SOURCE


def test_wall_timeout_does_not_queue_additional_work(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def blocked(*_args):
        started.set()
        assert release.wait(5)
        return SUMMARY

    monkeypatch.setattr(zh, "_generate", blocked)
    monkeypatch.setenv("HEADROOM_ZH_ENDPOINT", "http://127.0.0.1:8000/v1/chat/completions")
    monkeypatch.setenv("HEADROOM_ZH_TIMEOUT_SECONDS", "0.05")
    try:
        assert router().compress(SOURCE).compressed == SOURCE
        assert started.is_set()
        assert zh._IN_FLIGHT.locked()
        assert router().compress(SOURCE).compressed == SOURCE
    finally:
        release.set()
        with zh._IN_FLIGHT:
            pass
