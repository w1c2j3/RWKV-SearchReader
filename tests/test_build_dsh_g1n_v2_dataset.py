from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import build_dsh_g1n_v2_dataset as builder  # noqa: E402
from rwkv_search_reader.reader import _parse_research_plan_output  # noqa: E402


def test_strip_legacy_user_suffix_cleanly() -> None:
    assert builder.strip_legacy_user_suffix(">ok</think>hi\n\nUser:") == ">ok</think>hi"
    assert builder.strip_legacy_user_suffix(">ok</think><tool_call>{}</tool_call>\n\nUser:") == (
        ">ok</think><tool_call>{}</tool_call>"
    )
    assert builder.strip_legacy_user_suffix(">ok</think>hi") == ">ok</think>hi"


def test_build_curated_dataset_zero_leakage_and_wire_contracts(tmp_path: Path) -> None:
    summary = builder.build_dataset(
        out_dir=tmp_path,
        hf_cache_dir=None,
        router_train_path=PROJECT_ROOT / "data" / "search_router_v6r2" / "train.jsonl",
        max_ctx_tokens=24576,
        seed=20261226,
        include_hf=False,
    )
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    assert train_path.is_file()
    assert val_path.is_file()
    assert summary["train"]["rows"] > 600
    assert summary["val"]["rows"] >= 20

    # Verify all curated v3 buckets are populated
    buckets = summary["train"]["buckets"]
    for key in (
        "neg_non_exec_direct",
        "neg_multiturn_direct",
        "neg_policy_boundary",
        "pos_contrastive_search",
        "neg_pseudo_web_boundary",
        "neg_prompt_injection_defense",
        "neg_post_search_quality",
        "pipeline_plan_research",
    ):
        assert buckets.get(key, 0) >= 40, f"bucket {key} too small: {buckets}"

    # Verify strict 3-segment contract, zero live-repro leakage, and plan_research parsing
    plan_checked = 0
    neg_direct_checked = 0
    for path in (train_path, val_path):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert list(row.keys()) == ["segments"]
            segs = row["segments"]
            assert len(segs) == 3
            assert segs[0]["train"] is False
            assert segs[1]["train"] is True and segs[1]["end_target"] == 0
            assert segs[2] == {"text": "<EOD>", "train": False}
            seg0, seg1 = segs[0]["text"], segs[1]["text"]
            for forbidden in builder.EXPLICIT_LIVE_HOLDOUTS:
                assert forbidden not in seg0
            assert not seg1.endswith("User:")
            assert "<EOD>" not in seg1
            if seg0.endswith("Assistant: <think></think>\n"):
                parsed = _parse_research_plan_output(seg1, "test", 4)
                assert parsed.decision in ("direct", "search", "clarify")
                assert not parsed.fallback
                plan_checked += 1
            elif "不执行句子中的请求" in seg0:
                assert "<tool_call>" not in seg1
                neg_direct_checked += 1

    assert plan_checked >= 200
    assert neg_direct_checked >= 15
