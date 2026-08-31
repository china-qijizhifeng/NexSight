"""Video-Agent Trace Viewer.

A Streamlit app to inspect how the video-understanding agent answered each
benchmark question, turn by turn.

Run:
    cd NexSight
    uv run --extra viewer streamlit run nexsight/harness/trace_viewer.py
    # or point at a specific file:
    uv run --extra viewer streamlit run nexsight/harness/trace_viewer.py -- --results_dir artifacts/results

Data format (one JSON object per line in *_raw.jsonl):
    {question_id, type, ground_truth, pred_answer, correct, judge_reason,
     agent_history: [ {role, content:[block,...]}, ... ]}
where a block is one of:
    {type:"text", text:str}
    {type:"tool_use", id, name, input}
    {type:"tool_result", tool_use_id, content: <json-string or list>}
    {type:"image"}                     # bytes already stripped from the trace
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import streamlit as st
from nexsight.paths import runtime_root

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = runtime_root() / "results"

ROLE_STYLE = {
    "system": ("⚙️", "rgba(240,240,240,1)"),
    "user": ("🧑", "rgba(224,238,255,1)"),
    "assistant": ("🤖", "rgba(231,243,230,1)"),
    "tool": ("🔧", "rgba(255,247,224,1)"),
}
# tool name -> emoji for quick scanning
TOOL_EMOJI = {
    "get_video_metadata": "📋",
    "glance_video": "👁️",
    "watch_clip": "🎬",
    "save_frame": "📸",
    "run_ocr_model": "🔤",
    "run_video_ocr_timeline": "🔤",
    "run_object_detect_model": "🎯",
    "run_video_object_detect_timeline": "🎯",
    "run_reid_match_model": "🔗",
    "run_reid_search_model": "🔗",
    "run_depth_estimation_model": "📐",
    "run_optical_flow_model": "💨",
    "file_read": "📄",
    "file_write": "✍️",
    "bash": "💻",
}
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=str(DEFAULT_RESULTS_DIR))
    # Streamlit passes its own args; ignore unknowns.
    known, _ = ap.parse_known_args()
    return known


def list_raw_files(results_dir: Path) -> list[Path]:
    if not results_dir.exists():
        return []
    files = sorted(results_dir.glob("*_raw.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [f for f in files if f.stat().st_size > 0]


@st.cache_data(show_spinner="Loading traces…")
def load_traces(path_str: str, mtime: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path_str, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            d["_row"] = i
            d.setdefault("agent_history", [])
            rows.append(d)
    return rows


def as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() == "true"


def blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    c = message.get("content")
    if isinstance(c, list):
        return c
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return []


# --------------------------------------------------------------------------- #
# Trace stats
# --------------------------------------------------------------------------- #
def trace_stats(history: list[dict[str, Any]]) -> dict[str, Any]:
    tool_counter: Counter[str] = Counter()
    turns = tools = images = text_chars = 0
    watch_windows: list[tuple[Any, Any]] = []
    for m in history:
        role = m.get("role")
        if role == "assistant":
            turns += 1
        for b in blocks(m):
            t = b.get("type")
            if t == "text":
                if role == "assistant":  # only count the model's own thinking text
                    text_chars += len(b.get("text", ""))
            elif t == "tool_use":
                tools += 1
                tool_counter[b.get("name", "?")] += 1
                if b.get("name") == "watch_clip":
                    inp = b.get("input", {})
                    watch_windows.append((inp.get("start_time"), inp.get("end_time")))
            elif t in {"image", "image_ref"}:
                images += 1
            elif t == "tool_result":
                inner = b.get("content")
                if isinstance(inner, list):
                    images += sum(
                        1
                        for x in inner
                        if isinstance(x, dict) and x.get("type") in {"image", "image_ref"}
                    )
    dup_windows = len(watch_windows) - len(set(watch_windows))
    return {
        "turns": turns,
        "tools": tools,
        "images": images,
        "text_chars": text_chars,
        "tool_counter": tool_counter,
        "dup_windows": dup_windows,
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def summarize_tool_result(raw: Any) -> str:
    """Turn a tool_result payload into a short one-line summary."""
    text = raw
    if isinstance(raw, list):
        parts = []
        for x in raw:
            if isinstance(x, dict) and x.get("type") == "image":
                parts.append("🖼️image")
            elif isinstance(x, dict) and x.get("type") == "image_ref":
                parts.append(f"🖼️{x.get('path') or x.get('status') or 'image_ref'}")
            elif isinstance(x, dict) and "text" in x:
                parts.append(str(x["text"]))
            elif isinstance(x, dict) and "content" in x:
                parts.append(str(x["content"]))
            else:
                parts.append(str(x))
        text = " ".join(parts)
    text = str(text)
    try:
        j = json.loads(text)
        if isinstance(j, dict):
            keys = [k for k in ("success", "error", "duration", "fps", "width", "height",
                                "count", "num_detections", "matched", "text") if k in j]
            if keys:
                return ", ".join(f"{k}={str(j[k])[:60]}" for k in keys)
    except (json.JSONDecodeError, TypeError):
        pass
    return re.sub(r"\s+", " ", text).strip()


def maybe_show_image(
    path_str: str,
    data_dir: Path,
    artifact_root: Path | None = None,
) -> bool:
    """Show a path-indexed image. Inline Base64 is intentionally unsupported."""
    if not isinstance(path_str, str) or not path_str.lower().endswith(IMG_EXT):
        return False
    raw_path = Path(path_str)
    candidates = [raw_path] if raw_path.is_absolute() else []
    if artifact_root is not None and not raw_path.is_absolute():
        candidates.append(artifact_root / raw_path)
    if not raw_path.is_absolute():
        candidates.extend((data_dir / raw_path, HERE / raw_path))
    for cand in candidates:
        if cand.exists():
            st.image(str(cand), caption=cand.name, width=360)
            return True
    return False


def render_image_ref(ref: dict[str, Any], data_dir: Path, artifact_root: Path | None) -> None:
    path = ref.get("path")
    artifact_id = ref.get("artifact_id") or "no hash"
    timestamp = ref.get("timestamp_sec")
    suffix = f" @ {timestamp}s" if timestamp is not None else ""
    st.caption(f"🖼️ {artifact_id}{suffix} · {path or ref.get('status', 'missing')}")
    if not isinstance(path, str) or not maybe_show_image(path, data_dir, artifact_root):
        st.warning(f"Image artifact is not available at the indexed path: {path}")


def render_header_bar(role: str, index: int, extra: str = "") -> None:
    emoji, bg = ROLE_STYLE.get(role, ("•", "rgba(240,240,240,1)"))
    label = f"{emoji} <b>{role}</b> · turn {index}"
    if extra:
        label += f" · <span style='color:#555'>{extra}</span>"
    st.markdown(
        f"<div style='border:1px solid rgba(49,51,63,.15);border-radius:8px;"
        f"padding:6px 12px;margin:14px 0 4px 0;background:{bg};'>{label}</div>",
        unsafe_allow_html=True,
    )


def render_message(
    m: dict[str, Any],
    index: int,
    data_dir: Path,
    artifact_root: Path | None = None,
) -> None:
    role = m.get("role", "unknown")
    bs = blocks(m)
    n_img = sum(1 for b in bs if b.get("type") in {"image", "image_ref"})
    extra = f"{n_img} img" if n_img else ""
    render_header_bar(role, index, extra)

    for b in bs:
        t = b.get("type")
        if t == "text":
            txt = b.get("text", "")
            if txt.strip():
                st.markdown(txt)
        elif t == "image":
            st.caption("🖼️ [legacy frame — bytes were stripped and no path was recorded]")
        elif t == "image_ref":
            render_image_ref(b, data_dir, artifact_root)
        elif t == "tool_use":
            name = b.get("name", "?")
            emo = TOOL_EMOJI.get(name, "🔧")
            inp = b.get("input", {})
            arg_str = ", ".join(f"{k}={str(v)[:70]}" for k, v in inp.items()) if isinstance(inp, dict) else str(inp)
            st.markdown(f"{emo} **`{name}`**  <span style='color:#666'>({arg_str})</span>", unsafe_allow_html=True)
            # show saved/attached image paths inline if present
            if isinstance(inp, dict):
                for v in inp.values():
                    if isinstance(v, str):
                        maybe_show_image(v, data_dir, artifact_root)
        elif t == "tool_result":
            inner = b.get("content")
            summ = summarize_tool_result(inner)
            with st.expander(f"⤷ result: {summ[:120]}", expanded=False):
                st.code(summ[:4000])
                if isinstance(inner, list):
                    for x in inner:
                        if isinstance(x, dict) and x.get("type") == "image_ref":
                            render_image_ref(x, data_dir, artifact_root)
                        elif isinstance(x, dict) and isinstance(x.get("content"), str):
                            for tok in re.findall(r"[/\w.\-]+\.(?:png|jpg|jpeg|webp)", x["content"]):
                                maybe_show_image(tok, data_dir, artifact_root)
        else:
            st.json(b)


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def verdict_badge(correct: bool) -> str:
    return ("<span style='background:#1a7f37;color:white;padding:2px 10px;border-radius:12px'>✓ correct</span>"
            if correct else
            "<span style='background:#cf222e;color:white;padding:2px 10px;border-radius:12px'>✗ wrong</span>")


def main() -> None:
    st.set_page_config(page_title="Video-Agent Trace Viewer", layout="wide")
    args = parse_args()
    results_dir = Path(args.results_dir)

    st.title("🎬 Video-Agent Trace Viewer")

    with st.sidebar:
        st.subheader("数据源")
        files = list_raw_files(results_dir)
        dir_str = st.text_input("results 目录", value=str(results_dir))
        if dir_str != str(results_dir):
            results_dir = Path(dir_str)
            files = list_raw_files(results_dir)
        if not files:
            st.error(f"在 {results_dir} 未找到 *_raw.jsonl")
            st.stop()
        file_names = [f.name for f in files]
        chosen = st.selectbox("选择结果文件 (按修改时间排序)", file_names)
        path = results_dir / chosen
        data_dir = results_dir

        rows = load_traces(str(path), path.stat().st_mtime)
        if not rows:
            st.warning("文件为空或无法解析。")
            st.stop()

        # ---- filters ----
        st.divider()
        types = sorted({str(r.get("type", "?")) for r in rows})
        sel_types = st.multiselect("题型 type", types, default=types)
        verdict = st.radio("对错", ["全部", "仅正确 ✓", "仅错误 ✗"], horizontal=True)
        query = st.text_input("关键字 (qid / 问题 / 工具名)", value="")

        def keep(r: dict[str, Any]) -> bool:
            if str(r.get("type", "?")) not in sel_types:
                return False
            c = as_bool(r.get("correct"))
            if verdict == "仅正确 ✓" and not c:
                return False
            if verdict == "仅错误 ✗" and c:
                return False
            if query:
                blob = json.dumps(r, ensure_ascii=False).lower()
                if query.lower() not in blob:
                    return False
            return True

        filtered = [r for r in rows if keep(r)]
        st.divider()

        # ---- dataset overview ----
        n_ok = sum(1 for r in rows if as_bool(r.get("correct")))
        st.metric("文件总题数", f"{len(rows)}  ·  正确 {n_ok} ({n_ok/len(rows)*100:.0f}%)")
        st.caption(f"筛选后: {len(filtered)} 题")

        # per-type accuracy
        cat = {}
        for r in rows:
            t = str(r.get("type", "?"))
            cat.setdefault(t, [0, 0])
            cat[t][1] += 1
            if as_bool(r.get("correct")):
                cat[t][0] += 1
        with st.expander("分类别准确率", expanded=True):
            for t, (ok, tot) in sorted(cat.items()):
                st.write(f"`{t}` — {ok}/{tot} ({ok/tot*100:.0f}%)")

        if not filtered:
            st.warning("没有匹配的样本。")
            st.stop()

        labels = []
        for r in filtered:
            mark = "✓" if as_bool(r.get("correct")) else "✗"
            labels.append(f"{mark} {r.get('question_id')} [{r.get('type')}]")
        idx = st.selectbox("选择题目", range(len(filtered)), format_func=lambda i: labels[i])

    # ---- main panel ----
    rec = filtered[idx]
    artifact_root_value = rec.get("artifact_root")
    artifact_root = (
        Path(str(artifact_root_value)).expanduser()
        if isinstance(artifact_root_value, str) and artifact_root_value.strip()
        else None
    )
    history = rec.get("agent_history", [])
    stats = trace_stats(history)
    correct = as_bool(rec.get("correct"))

    st.markdown(
        f"### {rec.get('question_id')} &nbsp; {verdict_badge(correct)} "
        f"&nbsp;<span style='color:#666'>[{rec.get('type')}]</span>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("turns", stats["turns"])
    c2.metric("tool calls", stats["tools"])
    c3.metric("frames shown", stats["images"])
    c4.metric("think chars", f"{stats['text_chars']:,}")
    c5.metric("重复窗口", stats["dup_windows"])

    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Ground Truth**")
        st.info(str(rec.get("ground_truth", "")))
    with cb:
        st.markdown("**Prediction**")
        (st.success if correct else st.error)(str(rec.get("pred_answer", "")))
    if rec.get("judge_reason"):
        st.caption(f"⚖️ judge: {rec.get('judge_reason')}")
    quality = rec.get("trace_quality")
    if isinstance(quality, dict):
        status = quality.get("status", "unknown")
        issues = ", ".join(quality.get("issues") or []) or "none"
        st.caption(f"🧪 trace quality: {status} · issues: {issues}")

    # question + video
    q_msg = next((m for m in history if m.get("role") == "user"), None)
    if q_msg:
        q_text = " ".join(b.get("text", "") for b in blocks(q_msg) if b.get("type") == "text")
        with st.expander("📝 完整问题", expanded=False):
            st.markdown(q_text)

    with st.expander("🔧 工具使用分布", expanded=False):
        for name, n in stats["tool_counter"].most_common():
            st.write(f"{TOOL_EMOJI.get(name, '🔧')} `{name}` × {n}")

    st.divider()
    st.subheader("🧵 Trace")
    show_system = st.checkbox("显示 system prompt", value=False)

    turn = 0
    for m in history:
        role = m.get("role")
        if role == "system" and not show_system:
            continue
        if role == "assistant":
            turn += 1
        render_message(
            m,
            turn if role == "assistant" else turn,
            data_dir,
            artifact_root=artifact_root,
        )


if __name__ == "__main__":
    main()
