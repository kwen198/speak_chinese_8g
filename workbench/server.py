# -*- coding: utf-8 -*-
"""工作台后端：FastAPI + WebSocket。与编排器解耦，只通过 Engine 的公开方法通信。

接口一览
--------
  GET  /                      单页工作台
  GET  /api/state             全量状态快照（含历史/日志/降级事件）
  POST /api/envcheck          跑一遍环境检查（不加载模型，秒级）
  POST /api/config/startup    启动级配置：写入并重建管线（会中断当前任务）
  POST /api/config/runtime    运行级配置：即时生效，不重启
  POST /api/pipeline/start    构建并（可选）预热
  POST /api/pipeline/stop     停止并卸载全部模型
  POST /api/degrade/edge      一键降级到 Edge TTS（卸载本地 TTS）
  POST /api/restore/local     恢复本地 TTS（重新加载，显存上升）
  POST /api/task              上传音频跑完整链路（后台执行）
  POST /api/speak             TTS 试听（跳过 ASR/翻译）
  POST /api/reference         上传克隆参考音
  WS   /ws                    ≥1Hz 推送 GPU/内存/CPU + 管线事件
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from orchestrator.config import AppConfig
from orchestrator.engine import Engine
from orchestrator.envcheck import run_checks
from orchestrator.providers import build_tagger

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("workbench")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = HERE / "static"

app = FastAPI(title="ASR/TTS 实时工作台", docs_url=None, redoc_url=None)
cfg = AppConfig()
engine = Engine(cfg)
_env_state: dict = {"ok": False, "items": [], "blocking": [], "ts": 0}


def _video_mode(mode) -> str:
    """视频/文件字幕只有 concat|cumulative 两档（ChunkedASRFeeder）。

    `stream.mode` 现在是系统声音采集的模式（scan/concat），scan 对视频无意义；
    统一在这里归一化，避免把 "scan" 透传给视频链路（Feeder 虽会兜底成 concat，
    但 API 回显会误导）。
    """
    m = str(mode or cfg.get("stream.mode", "concat")).lower()
    return "cumulative" if m == "cumulative" else "concat"


async def _body(request: Request) -> dict:
    """容错读取 JSON body：解析失败返回 {}，绝不因客户端手抖而 500。

    实测踩过：用 curl/PowerShell 手工构造 body 时引号被吃掉，服务端直接抛
    JSONDecodeError → 500，看起来像服务坏了，其实是入参问题。
    """
    try:
        raw = await request.body()
        if not raw:
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:                             # noqa: BLE001
        return {}


@app.on_event("startup")
async def _on_startup() -> None:
    engine.build()
    # 采样独立跑在线程里：nvidia-smi 一次约 0.24s，同步采样会把事件循环堵住，
    # 既压不上去频率（实测只有 1.3Hz），也会拖慢任务进度推送。
    asyncio.create_task(_sampler())
    logger.info("工作台启动: ASR=%s TTS=%s", engine.asr.name, engine.tts.primary)


async def _sampler() -> None:
    interval = max(0.2, 1.0 / float(cfg.get("workbench.monitor_hz", 2)))
    while True:
        try:
            await asyncio.to_thread(engine.monitor.sample, engine.resident_models())
        except Exception as e:                    # noqa: BLE001
            logger.debug("采样失败: %s", e)
        await asyncio.sleep(interval)


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    await engine.shutdown()


# ---------------------------------------------------------------- 基础接口
@app.get("/api/state")
async def api_state():
    return JSONResponse(engine.snapshot())


@app.get("/api/config")
async def api_config():
    return JSONResponse({
        "config": cfg.public_view(),
        "restart_required": cfg.restart_required,
        "runtime_keys": sorted(__import__("orchestrator.config", fromlist=["RUNTIME_KEYS"]).RUNTIME_KEYS),
    })


@app.post("/api/envcheck")
async def api_envcheck():
    global _env_state
    _env_state = await run_checks(cfg)
    return JSONResponse(_env_state)


@app.get("/api/envcheck")
async def api_envcheck_last():
    return JSONResponse(_env_state)


# ---------------------------------------------------------------- 配置
@app.post("/api/config/startup")
async def api_config_startup(request: Request):
    patch = (await _body(request)).get("patch", {})
    res = cfg.apply_patch(patch)
    engine.cfg = cfg
    # 启动级：重建管线（中断当前任务），并重跑环境检查
    rebuild = await engine.rebuild_and_restart()
    global _env_state
    _env_state = await run_checks(cfg)
    return JSONResponse({"ok": True, "applied": res,
                         "rebuild": rebuild,
                         "envcheck": {"ok": _env_state["ok"],
                                      "blocking": _env_state["blocking"]}})


@app.post("/api/config/runtime")
async def api_config_runtime(request: Request):
    patch = (await _body(request)).get("patch", {})
    res = cfg.apply_patch(patch)
    # 运行级：rebuild 只重建 tagger（很便宜），管线与模型不动
    if any(k.startswith("style_tagger") for k in patch):
        engine.tagger = build_tagger(cfg)
    engine.cfg = cfg
    if "mpv.target_wpm" in patch and engine.playback:
        pass  # 目标 WPM 在每段合成时读取，天然即时生效
    return JSONResponse({"ok": True, "applied": res,
                         "tagger": engine.tagger.name if engine.tagger else "",
                         "note": "运行级参数已即时生效，无需重启"})


@app.post("/api/pipeline/start")
async def api_pipeline_start(request: Request):
    body = await _body(request)
    if not _env_state.get("ok"):
        _env_state.update(await run_checks(cfg))
        if not _env_state.get("ok"):
            return JSONResponse(
                {"ok": False, "error": "环境检查未通过，已阻止启动",
                 "blocking": _env_state["blocking"]}, status_code=409)
    if body.get("preload_asr"):
        asyncio.create_task(_preload())
    engine.status = "idle"
    engine.log("info", "管线已启动（就绪）")
    return JSONResponse({"ok": True, "asr": engine.asr.name,
                         "tts": engine.tts.primary})


async def _preload() -> None:
    try:
        await engine._ensure_asr()
        engine.log("info", "ASR 预热完成")
    except Exception as e:                        # noqa: BLE001
        engine.log("error", f"ASR 预热失败: {e}")


@app.post("/api/pipeline/stop")
async def api_pipeline_stop():
    await engine.shutdown()
    return JSONResponse({"ok": True, "status": engine.status})


# ---------------------------------------------------------------- 降级/恢复
@app.post("/api/degrade/edge")
async def api_degrade():
    try:
        res = await engine.degrade_to_edge()
        return JSONResponse(res)
    except Exception as e:                        # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.post("/api/restore/local")
async def api_restore():
    try:
        res = await engine.restore_local_tts()
        return JSONResponse(res)
    except Exception as e:                        # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


# ---------------------------------------------------------------- 任务
@app.post("/api/task")
async def api_task(file: UploadFile, name: str = ""):
    if engine.status == "running":
        return JSONResponse({"ok": False, "error": "上一任务仍在进行"}, status_code=409)
    up_dir = Path(cfg.get("app.output_dir")) / "_uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "a.wav").suffix or ".wav"
    dst = up_dir / f"{int(time.time())}{suffix}"
    dst.write_bytes(await file.read())
    asyncio.create_task(_run_task(str(dst), name))

    async def _run_task(path: str, nm: str) -> None:
        try:
            await engine.run_file(path, nm)
        except Exception as e:                    # noqa: BLE001
            engine.log("error", f"后台任务失败: {e}")

    return JSONResponse({"ok": True, "file": str(dst),
                         "hint": "已提交，状态见 /api/state 与 WebSocket 事件"})


@app.post("/api/speak")
async def api_speak(request: Request):
    body = await _body(request)
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"ok": False, "error": "text 为空"}, status_code=400)
    try:
        res = await engine.speak(text, body.get("reference_audio", ""))
    except Exception as e:                        # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    # 转成可访问 URL
    try:
        rel = os.path.relpath(res["path"], cfg.get("app.output_dir"))
        if not rel.startswith(".."):
            res["url"] = "/outputs/" + rel.replace("\\", "/")
    except Exception:                             # noqa: BLE001
        pass
    return JSONResponse({"ok": True, **res})


# ---------------------------------------------------------------- 流式字幕
_stream_task: Optional[asyncio.Task] = None
_stream_stats: dict = {}


@app.post("/api/stream/start")
async def api_stream_start(file: UploadFile, target: str = "", mode: str = ""):
    """上传音频 → 增量 ASR → StreamRevise → 逐帧字幕事件走 WS。"""
    global _stream_task, _stream_stats
    if _stream_task and not _stream_task.done():
        return JSONResponse({"ok": False, "error": "流式字幕正在运行"}, status_code=409)

    from orchestrator.audio import find_ffmpeg, to_wav16k
    from orchestrator.providers.translation_stream import (LLamaCompletionClient,
                                                           StreamTranslator)
    from orchestrator.streaming import StreamingSubtitles

    base = cfg.get("stream.mt_url", "http://127.0.0.1:8081")
    client = LLamaCompletionClient(base, n_predict=int(cfg.get("stream.n_predict", 256)))
    health = await client.health()
    if not health.get("ok"):
        return JSONResponse(
            {"ok": False, "error": f"流式翻译服务不可达: {base}（先启动 llama-server）",
             "detail": health}, status_code=503)

    work = Path(cfg.get("app.output_dir")) / "_stream" / f"{int(time.time())}"
    work.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "a.wav").suffix or ".wav"
    raw = work / f"in{suffix}"
    raw.write_bytes(await file.read())
    ff = find_ffmpeg(cfg.get("audio.ffmpeg", ""))
    wav = to_wav16k(str(raw), str(work / "src16k.wav"), ff)
    if not wav:
        return JSONResponse({"ok": False, "error": "音频解码失败"}, status_code=400)

    await engine._ensure_asr()
    translator = StreamTranslator(client,
                                  target_lang=target or cfg.get("stream.target_lang", "en"),
                                  source_lang=cfg.get("stream.source_lang", "auto"))
    subs = StreamingSubtitles(
        engine.asr, translator, wav,
        chunk_sec=float(cfg.get("stream.chunk_sec", 2.5)),
        max_utterance_sec=float(cfg.get("stream.max_utterance_sec", 9)),
        mode=_video_mode(mode),
        work_dir=str(work), language=cfg.get("asr.language", "zh"),
        source_lang=cfg.get("stream.source_lang", "auto"))

    async def _run() -> None:
        global _stream_stats
        try:
            async for ev in subs.events():
                engine._emit(ev)                  # 复用现有 WS 广播
            _stream_stats = subs.summary()
            engine.log("info", f"流式字幕完成: {_stream_stats.get('updates')} 次更新，"
                               f"首字幕 {_stream_stats.get('first_subtitle_ms')}ms")
            engine._emit({"type": "stream_done", "stats": _stream_stats})
        except asyncio.CancelledError:
            engine.log("info", "流式字幕已停止")
        except Exception as e:                    # noqa: BLE001
            engine.log("error", f"流式字幕失败: {type(e).__name__}: {e}")
            engine._emit({"type": "stream_error", "error": str(e)})

    _stream_stats = {}
    _stream_task = asyncio.create_task(_run())
    return JSONResponse({"ok": True, "mt": base,
                         "target": translator.target_lang,
                         "chunk_sec": float(cfg.get("stream.chunk_sec", 2.5)),
                         "mode": _video_mode(mode)})


@app.post("/api/stream/stop")
async def api_stream_stop():
    global _stream_task
    if _stream_task and not _stream_task.done():
        _stream_task.cancel()
        return JSONResponse({"ok": True, "stopped": True})
    return JSONResponse({"ok": True, "stopped": False})


@app.get("/api/stream/status")
async def api_stream_status():
    return JSONResponse({
        "running": bool(_stream_task and not _stream_task.done()),
        "stats": _stream_stats,
        "mt_url": cfg.get("stream.mt_url", ""),
        "target": cfg.get("stream.target_lang", "en"),
        "mode": _video_mode(None),
        "chunk_sec": cfg.get("stream.chunk_sec", 2.5),
    })


@app.post("/api/reference")
async def api_reference(file: UploadFile):
    ref = Path(cfg.get("tts.reference_audio"))
    ref.parent.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    if len(data) < 1024:
        return JSONResponse({"ok": False, "error": "参考音过小"}, status_code=400)
    ref.write_bytes(data)
    return JSONResponse({"ok": True, "path": str(ref), "bytes": len(data)})


# ---------------------------------------------------------------- 视频字幕
_video_jobs: dict[str, dict] = {}
_video_task: Optional[asyncio.Task] = None


def _video_root() -> Path:
    p = Path(cfg.get("app.output_dir")) / "_video"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _make_cue_emitter(video_id: str = ""):
    """把 StreamingSubtitles 的事件统一成前端契约的 `cue`。"""
    def emit(ev: dict) -> None:
        cue = {
            "type": "cue",
            "utterance_id": ev.get("utterance_id", 0),
            "t_start": ev.get("t_start", 0.0),
            "t_end": ev.get("t_end", 0.0),
            "source": ev.get("source", ""),
            "translation": ev.get("translation", ""),
            "is_final": bool(ev.get("is_final")),
            "revised": bool(ev.get("revised")),
            "erased_chars": int(ev.get("erased_chars") or 0),
            "asr_ms": int(ev.get("asr_ms") or 0),
            "mt_ms": int(ev.get("mt_ms") or 0),
            "video_id": video_id,
        }
        engine._emit(cue)
    return emit


@app.post("/api/video/open")
async def api_video_open(request: Request):
    """打开视频：multipart(file) 或 JSON {"path": "..."}。返回可播 URL 与时长。"""
    from orchestrator.video import prepare

    body = await _body(request)
    src = (body.get("path") or "").strip()
    if not src:
        form = await request.form()
        up = form.get("file")
        if up is None or not getattr(up, "filename", ""):
            return JSONResponse({"ok": False, "error": "需要 file 或 path"}, status_code=400)
        tmp = _video_root() / "_uploads"
        tmp.mkdir(parents=True, exist_ok=True)
        suffix = Path(up.filename).suffix or ".mp4"
        src_path = tmp / f"{int(time.time())}{suffix}"
        src_path.write_bytes(await up.read())
        src = str(src_path)
    if not os.path.isfile(src):
        return JSONResponse({"ok": False, "error": f"文件不存在: {src}"}, status_code=400)

    # 转码进度：ffmpeg 在子线程里跑，必须 call_soon_threadsafe 才能安全推到 WS
    loop = asyncio.get_running_loop()

    def _prog(pct: int, phase: str) -> None:
        loop.call_soon_threadsafe(engine._emit, {
            "type": "video_progress", "percent": int(pct), "phase": phase})

    res = await asyncio.to_thread(
        prepare, src, str(_video_root()), cfg.get("audio.ffmpeg", ""), "", _prog)
    if not res.get("ok"):
        return JSONResponse({"ok": False, "error": res.get("error"),
                             "info": res.get("info")}, status_code=400)

    vid = res["video_id"]
    _video_jobs[vid] = {"info": res, "state": "opened", "cues": 0, "cues_list": []}
    rel = os.path.relpath(res["play_path"], cfg.get("app.output_dir"))
    return JSONResponse({
        "ok": True, "video_id": vid,
        "play_url": "/outputs/" + rel.replace("\\", "/"),
        "duration": res.get("duration"),
        "has_audio": res.get("has_audio"),
        "mode": res.get("mode"),
        "warnings": res.get("warnings", []),
        "info": res.get("info", {}),
    })


@app.post("/api/video/subtitles")
async def api_video_subtitles(request: Request):
    """为已打开的 video_id 生成字幕，逐条以 cue 事件推送。"""
    global _video_task
    body = await _body(request)
    vid = body.get("video_id", "")
    job = _video_jobs.get(vid)
    if not job:
        return JSONResponse({"ok": False, "error": "未知 video_id，先调用 /api/video/open"},
                            status_code=404)
    if _video_task and not _video_task.done():
        return JSONResponse({"ok": False, "error": "上一个字幕任务还在跑"}, status_code=409)
    wav = job["info"].get("wav")
    if not wav:
        return JSONResponse({"ok": False, "error": "该视频没有音轨，无法生成字幕"
                             "（可改用「系统声音」入口）"}, status_code=400)

    from orchestrator.providers.translation_stream import (LLamaCompletionClient,
                                                           StreamTranslator)
    from orchestrator.streaming import StreamingSubtitles

    base = cfg.get("stream.mt_url", "http://127.0.0.1:8081")
    client = LLamaCompletionClient(base, n_predict=int(cfg.get("stream.n_predict", 256)))
    health = await client.health()
    if not health.get("ok"):
        return JSONResponse({"ok": False,
                             "error": f"流式翻译服务不可达: {base}（先启动 llama-server）"},
                            status_code=503)

    target = body.get("target") or cfg.get("stream.target_lang", "en")
    mode = _video_mode(body.get("mode"))
    chunk = float(body.get("chunk_sec") or cfg.get("stream.chunk_sec", 2.5))
    pace = body.get("pace", "fast")           # fast=预生成 / realtime=跟随播放
    await engine._ensure_asr()

    # 源/目标语言：视频默认 auto 检测（写死 zh 会让外语视频识别废掉）
    source = (body.get("source") or cfg.get("asr.language", "auto") or "auto").strip()
    translator = StreamTranslator(client, target_lang=target, source_lang=source)
    subs = StreamingSubtitles(engine.asr, translator, wav, chunk_sec=chunk,
                              max_utterance_sec=float(cfg.get("stream.max_utterance_sec", 9)),
                              mode=mode, work_dir=job["info"]["dir"],
                              language=source, source_lang=source)
    emit = _make_cue_emitter(vid)

    async def _run() -> None:
        job["state"] = "running"
        # 保留上一轮已收集的字幕：新任务被立即停止（或中途失败）时不能把上一轮
        # 的结果冲掉，否则「停止 → 生成配音成品」会报「还没有字幕可用于配音」。
        job["prev_cues_list"] = list(job.get("cues_list") or [])
        job["cues"] = 0
        job["cues_list"] = []
        t0 = time.time()
        try:
            async for ev in subs.events():
                if pace == "realtime":
                    wait = float(ev.get("t_start") or 0) - (time.time() - t0)
                    if wait > 0:
                        await asyncio.sleep(min(wait, 3.0))
                emit(ev)
                job["cues"] += 1
                # 留一份在服务端：配音成品要以它为时间轴，不依赖前端状态
                job["cues_list"].append({
                    "t_start": float(ev.get("t_start") or 0),
                    "t_end": float(ev.get("t_end") or 0),
                    "source": ev.get("source", ""),
                    "translation": ev.get("translation", ""),
                    "is_final": bool(ev.get("is_final")),
                })
            job["state"] = "done"
            stats = subs.summary()
            job["stats"] = stats
            engine._emit({"type": "video_done", "video_id": vid, "stats": stats})
            engine.log("info", f"视频字幕完成: {vid} {job['cues']} 条，"
                               f"首字幕 {stats.get('first_subtitle_ms')}ms")
        except asyncio.CancelledError:
            job["state"] = "stopped"
            if not job.get("cues_list"):
                # 这一轮还没产出就被停 → 恢复上一轮字幕，保证配音/导出仍可用
                job["cues_list"] = job.get("prev_cues_list") or []
                job["cues"] = len(job["cues_list"])
            engine._emit({"type": "video_stopped", "video_id": vid})
            engine.log("info", f"视频字幕已停止: {vid}（保留 {job['cues']} 条）")
        except Exception as e:                    # noqa: BLE001
            job["state"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"
            if not job.get("cues_list"):
                job["cues_list"] = job.get("prev_cues_list") or []
                job["cues"] = len(job["cues_list"])
            engine._emit({"type": "video_error", "video_id": vid, "error": job["error"]})
            engine.log("error", f"视频字幕失败: {job['error']}")

    _video_task = asyncio.create_task(_run())
    return JSONResponse({"ok": True, "video_id": vid, "target": target,
                         "mode": mode, "chunk_sec": chunk, "pace": pace})


@app.get("/api/video/status")
async def api_video_status():
    return JSONResponse({
        "running": bool(_video_task and not _video_task.done()),
        "jobs": {k: {kk: vv for kk, vv in v.items() if kk != "info"}
                 for k, v in list(_video_jobs.items())[-10:]},
    })


@app.post("/api/video/stop")
async def api_video_stop():
    """停止字幕生成。会唤醒被 pace=realtime 拖住的循环，并广播 video_stopped。"""
    global _video_task
    if _video_task and not _video_task.done():
        _video_task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(_video_task), timeout=5.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
        _video_task = None
        return JSONResponse({"ok": True, "stopped": True})
    return JSONResponse({"ok": True, "stopped": False})


@app.post("/api/video/dub")
async def api_video_dub(request: Request):
    """视频配音成品：按 cue 时间轴逐句 TTS → 铺回视频音轨 → 导出 mp4。"""
    from orchestrator.dub import dub_video

    body = await _body(request)
    vid = body.get("video_id", "")
    job = _video_jobs.get(vid)
    if not job:
        return JSONResponse({"ok": False, "error": "未知 video_id"}, status_code=404)
    cues = job.get("cues_list") or []
    if not cues:
        return JSONResponse({"ok": False,
                             "error": "还没有字幕可用于配音（先生成字幕）"},
                            status_code=400)

    loop = asyncio.get_running_loop()

    def _prog(pct: int, phase: str) -> None:
        loop.call_soon_threadsafe(engine._emit, {
            "type": "dub_progress", "video_id": vid,
            "percent": int(pct), "phase": phase})

    out_dir = os.path.join(job["info"]["dir"], "dub")
    await engine._ensure_tts()
    res = await dub_video(engine.tts, job["info"]["play_path"], cues, out_dir,
                          duration=float(job["info"].get("duration") or 0),
                          ffmpeg=cfg.get("audio.ffmpeg", ""),
                          reference_audio=cfg.get("tts.reference_audio", ""),
                          on_progress=_prog)
    if not res.get("ok"):
        return JSONResponse({"ok": False, "error": res.get("error")}, status_code=500)

    rel = os.path.relpath(res["path"], cfg.get("app.output_dir"))
    url = "/outputs/" + rel.replace("\\", "/")
    job["dub_url"] = url
    engine.log("info", f"配音成品已生成: {vid}（{res['placed']}/{res['total_cues']} 句）")
    engine._emit({"type": "dub_done", "video_id": vid, "url": url,
                  "placed": res["placed"], "total_cues": res["total_cues"]})
    return JSONResponse({"ok": True, "url": url, "path": res["path"],
                         "placed": res["placed"], "total_cues": res["total_cues"],
                         "duration": res.get("duration"),
                         "tts": engine.tts.primary})


# ---------------------------------------------------------------- 译音播报（耳机听中文）
_voice_player = None


@app.post("/api/video/voice")
async def api_video_voice(request: Request):
    """只生成「对齐时间轴的译音轨」（wav），供前端与视频同步播放。"""
    from orchestrator.dub import dub_video

    body = await _body(request)
    vid = body.get("video_id", "")
    job = _video_jobs.get(vid)
    if not job:
        return JSONResponse({"ok": False, "error": "未知 video_id"}, status_code=404)
    cues = job.get("cues_list") or []
    if not cues:
        return JSONResponse({"ok": False, "error": "先生成字幕，再生成译音轨"},
                            status_code=400)

    loop = asyncio.get_running_loop()

    def _prog(pct: int, phase: str) -> None:
        loop.call_soon_threadsafe(engine._emit, {
            "type": "voice_progress", "video_id": vid,
            "percent": int(pct), "phase": phase})

    out_dir = os.path.join(job["info"]["dir"], "voice")
    await engine._ensure_tts()
    res = await dub_video(engine.tts, job["info"]["play_path"], cues, out_dir,
                          duration=float(job["info"].get("duration") or 0),
                          ffmpeg=cfg.get("audio.ffmpeg", ""),
                          reference_audio=cfg.get("tts.reference_audio", ""),
                          on_progress=_prog, mux=False)
    if not res.get("ok"):
        return JSONResponse({"ok": False, "error": res.get("error")}, status_code=500)
    rel = os.path.relpath(res["wav"], cfg.get("app.output_dir"))
    url = "/outputs/" + rel.replace("\\", "/")
    job["voice_url"] = url
    engine.log("info", f"译音轨已生成: {vid}（{res['placed']}/{res['total_cues']} 句）")
    return JSONResponse({"ok": True, "url": url, "path": res["wav"],
                         "placed": res["placed"], "total_cues": res["total_cues"],
                         "duration": res.get("duration"), "tts": engine.tts.primary})


@app.get("/api/voice/devices")
async def api_voice_devices():
    from orchestrator.voice import list_outputs
    outs = await asyncio.to_thread(list_outputs)
    return JSONResponse({"ok": bool(outs), "devices": outs})


@app.post("/api/voice/play")
async def api_voice_play(request: Request):
    """把一段译音播到指定输出设备（耳机）。用于「画面在扬声器、中文进耳机」。"""
    global _voice_player
    from orchestrator.voice import VoicePlayer

    body = await _body(request)
    path = body.get("path") or ""
    url = body.get("url") or ""
    if not path and url:
        rel = url.replace("/outputs/", "").replace("/", os.sep)
        path = os.path.join(cfg.get("app.output_dir"), rel)
    if not path or not os.path.isfile(path):
        return JSONResponse({"ok": False, "error": f"音频不存在: {path or url}"},
                            status_code=400)

    device = body.get("device_id", "")
    if _voice_player is None or _voice_player.device_id != device:
        if _voice_player:
            _voice_player.stop()
        _voice_player = VoicePlayer(device_id=device)
    ok = _voice_player.enqueue(path)
    if not ok:
        return JSONResponse({"ok": False, "error": "入队失败（队列满或缺文件）"},
                            status_code=500)
    return JSONResponse({"ok": True, "device_id": device,
                         "status": _voice_player.status()})


@app.post("/api/voice/stop")
async def api_voice_stop():
    global _voice_player
    if _voice_player:
        _voice_player.stop()
        st = _voice_player.status()
        _voice_player = None
        return JSONResponse({"ok": True, "stopped": True, "status": st})
    return JSONResponse({"ok": True, "stopped": False})


@app.get("/api/voice/status")
async def api_voice_status():
    return JSONResponse({"ok": True,
                         "status": _voice_player.status() if _voice_player else
                         {"running": False, "spoken": 0}})


# ---------------------------------------------------------------- 云端服务测试
@app.post("/api/cloud/asr/test")
async def api_cloud_asr_test(request: Request):
    """用当前配置跑一条真实云端 ASR（默认拿参考音做素材）。"""
    from orchestrator.providers.cloud_qwen import probe_asr

    body = await _body(request)
    audio = body.get("audio") or cfg.get("tts.reference_audio", "")
    if not audio or not os.path.isfile(str(audio)):
        return JSONResponse({"ok": False, "error": f"测试音频不存在: {audio}"},
                            status_code=400)
    try:
        res = await probe_asr(cfg, audio)
        return JSONResponse(res)
    except Exception as e:                        # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        engine.log("warning", f"云端 ASR 测试失败: {msg}")
        return JSONResponse({"ok": False, "error": msg[:400]}, status_code=502)


@app.post("/api/cloud/tts/test")
async def api_cloud_tts_test(request: Request):
    """用当前配置合成一句云端 TTS，返回可试听的 URL。"""
    from orchestrator.providers.cloud_qwen import probe_tts

    body = await _body(request)
    text = (body.get("text") or "云端语音合成联通性测试。").strip()
    try:
        res = await probe_tts(cfg, text)
        rel = os.path.relpath(res["path"], cfg.get("app.output_dir"))
        res["url"] = "/outputs/" + rel.replace("\\", "/")
        return JSONResponse(res)
    except Exception as e:                        # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        engine.log("warning", f"云端 TTS 测试失败: {msg}")
        return JSONResponse({"ok": False, "error": msg[:400]}, status_code=502)


# ---------------------------------------------------------------- 系统声音
_capture_task: Optional[asyncio.Task] = None
_capture_obj = None
_capture_state: dict = {"running": False}
# 浏览器直采（B1 页内视频压减）断流兜底回调：capture start 时设置，stop 时清空；
# /ws/capture_in 断开时调用（函数引用不能进 _capture_state——status 要 JSON 化）。
_tap_fallback_fn = None
# ★2026-12-21 运行中切换译音播报的回调（capture start 设置 / stop 清空）：
# 关闭=立即停播+清队列+卸载 GPU TTS；开启=重载引擎/播放器继续（/api/capture/voice）。
_capture_ctrl = None


@app.get("/api/capture/devices")
async def api_capture_devices():
    from orchestrator.capture import list_devices
    return JSONResponse(await asyncio.to_thread(list_devices))


@app.post("/api/capture/start")
async def api_capture_start(request: Request):
    """系统声音 → 字幕（可选：同时把译文播到耳机，做同传）。"""
    global _capture_task, _voice_player, _tap_fallback_fn, _capture_ctrl
    body = await _body(request)
    if _capture_task and not _capture_task.done():
        return JSONResponse({"ok": False, "error": "采集已在进行"}, status_code=409)

    from orchestrator.capture import LoopbackCapture
    from orchestrator.providers.translation_stream import (LLamaCompletionClient,
                                                           StreamTranslator)

    base = cfg.get("stream.mt_url", "http://127.0.0.1:8081")
    client = LLamaCompletionClient(base, n_predict=int(cfg.get("stream.n_predict", 256)))
    health = await client.health()
    if not health.get("ok"):
        return JSONResponse({"ok": False,
                             "error": f"流式翻译服务不可达: {base}"}, status_code=503)

    # ── ASR 模式（用户要求：字幕对标 tako <500ms 档）──────────────────────
    # scan  = llama.cpp GGUF（Qwen3-ASR :8082）增长窗整体重扫 + LaB-2 语义句界。
    #         扫描恒定 250–500ms 与窗长无关（KV 前缀缓存），无分块拼接断词，
    #         final=语义完整句（正是播报门控需要的信号）。不启动 transformers
    #         ASR worker，省 ~2.8GB VRAM。
    # concat = 旧 3s 分块拼接路径（transformers worker），llama ASR 不可达时回退。
    mode = str(body.get("mode") or cfg.get("stream.mode", "scan") or "scan").lower()
    asr_llama = None
    if mode == "scan":
        from orchestrator.providers.asr_llama import LLamaServerASR
        asr_url = str(cfg.get("asr.llama_url", "http://127.0.0.1:8082"))
        asr_llama = LLamaServerASR(asr_url,
                                   timeout=float(cfg.get("asr.llama_timeout", 60)))
        if not await asr_llama.health():
            ok = await LLamaServerASR.ensure_running(
                exe=str(cfg.get("asr.llama_exe", "")),
                model=str(cfg.get("asr.llama_model", "")),
                mmproj=str(cfg.get("asr.llama_mmproj", "")),
                base_url=asr_url,
                ctx=int(cfg.get("asr.llama_ctx", 2048)),
                log_path=str(Path(cfg.get("app.log_dir", "logs")) / "llama_asr.log"),
                kv_q8=bool(cfg.get("asr.llama_kv_q8", True)))
            if not ok:
                mode = "concat"
                engine.log("warning",
                           f"llama ASR({asr_url}) 不可达且自动拉起失败，回退 concat 分块模式")
    if mode == "concat":
        await engine._ensure_asr()

    target = body.get("target") or cfg.get("stream.target_lang", "en")
    src_lang = (body.get("source") or cfg.get("asr.language", "auto") or "auto").strip()
    translator = StreamTranslator(client, target_lang=target, source_lang=src_lang)
    # ── 一键预设（presets）─────────────────────────────────────────────────
    # 前端「同传档位」三按钮只发 preset 名；body 显式字段优先于预设值，
    # 高级用户仍可用 dub_mode/tts_provider/voice 精细覆盖。
    preset = str(body.get("preset", "") or "").strip()
    pcfg: dict = {}
    _presets_all = cfg.get("presets", {}) or {}
    if isinstance(_presets_all, dict) and preset:
        pcfg = dict(_presets_all.get(preset, {}) or {})
        if not pcfg:
            engine.log("warning", f"未知预设「{preset}」，按 body/config 默认执行")
    # ── 一键同传：自动端点解析（2026-12-16 优化）────────────────────────────
    # 日常逻辑：原声从系统默认输出播放 → 采集就固定采系统默认输出，绝不因开播报
    # 把采集挪走；译音自动选：默认/采集端点是耳机→同端点（播报期静音原声防自激）；
    # 默认外放且另有耳机→中文自动进耳机；无独立耳机→同端点静音。
    # 用户在「设备（高级）」里显式选了端点就尊重显式选择（同端点时只启用防自激，
    # 不再静默改采）；显式字段优先级仍高于自动解析。
    want_voice = bool(body.get("voice", pcfg.get("voice", False)))
    tts_prefer = str(body.get("tts_provider") or pcfg.get("tts_provider")
                     or "").strip()
    capture_req = str(body.get("device_id", "") or "").strip()
    voice_req = str(body.get("voice_device", "") or "").strip()
    capture_auto = not capture_req
    voice_auto = False
    auto_mode = auto_reason = ""
    _def = ""
    if want_voice or capture_auto:
        from orchestrator.audio import default_output_id
        _def = default_output_id()
    capture_device = capture_req or _def
    voice_device = voice_req
    if want_voice and not voice_device:
        from orchestrator.voice import pick_auto_voice
        auto = pick_auto_voice(capture_device, _def)
        voice_device = str(auto.get("id") or capture_device or _def)
        voice_auto = True
        auto_mode = str(auto.get("mode") or
                        ("same" if voice_device == capture_device else "separate"))
        auto_reason = str(auto.get("reason") or "")
    # ── 分频监听 / 原声压减 / 浏览器直采决议（★2026-12-21，方案文档同名）──────
    # monitor_mode：browser_tap（页内视频直采）> explicit(split|mute) > 自动
    #   （无播报 off / 异端点 separate / 同端点 split——split_enabled 默认 true）。
    # split 的能力判定（设备 2ch、自检泄漏）在下面 _split_selfcheck 里做，失败降级 mute。
    from orchestrator.voice import resolve_monitor_mode
    duck_source = str(body.get("duck_source") or pcfg.get("duck_source")
                      or cfg.get("voice.duck_source", "off") or "off").strip().lower()
    if duck_source not in ("off", "on_play", "always"):
        duck_source = "off"
    try:
        _dl = (body.get("duck_level") if body.get("duck_level") is not None
               else pcfg.get("duck_level", cfg.get("voice.duck_level", 0.0)))
        duck_level = max(0.0, min(0.5, float(_dl)))
    except (TypeError, ValueError):
        duck_level = 0.0
    if duck_source != "off" and not want_voice:
        duck_source = "off"          # 压减只在同传（有译音播报）时有意义
    # browser_tap 由前端声明（页内视频已加载才发 true）；无数据时 watchdog 回退回环
    tap_mode = bool(body.get("browser_tap", False)) and duck_source != "off"
    same_ep = bool(want_voice and capture_device and voice_device
                   and capture_device == voice_device)
    explicit_monitor = str(body.get("monitor") or "").strip().lower()
    if "mute_on_playback" in body and explicit_monitor not in ("split", "mute"):
        # 兼容旧键：True→播报期静音（旧行为）；False→按自动决议（默认分频）
        explicit_monitor = "mute" if bool(body["mute_on_playback"]) else ""
    split_enabled = bool(cfg.get("voice.monitor_split", True))
    monitor_mode = resolve_monitor_mode(
        want_voice=want_voice, same_endpoint=same_ep or tap_mode,
        explicit=explicit_monitor, split_enabled=split_enabled,
        browser_tap=tap_mode)
    split_tts_ch = str(cfg.get("voice.split_tts_channel", "right")).strip().lower()
    split_asr_ch = str(cfg.get("voice.split_asr_channel", "left")).strip().lower()
    if split_tts_ch not in ("left", "right"):
        split_tts_ch = "right"
    if split_asr_ch not in ("left", "right") or split_asr_ch == split_tts_ch:
        split_asr_ch = "left" if split_tts_ch == "right" else "right"
        engine.log("warning",
                   f"voice.split_asr_channel 与译音声道冲突，已纠正为 '{split_asr_ch}'")
    asr_ch_idx = 0 if split_asr_ch == "left" else 1
    # TTS pan 生效条件：split=同端点分频；browser_tap=译音也落默认输出
    # （与浏览器可听支路同物理端点，分耳监听）；异端点耳机=单声道（现状）。
    pan_channel = ""
    if monitor_mode == "split":
        pan_channel = split_tts_ch
    elif (monitor_mode == "browser_tap" and split_enabled
          and (not voice_device or voice_device == _def)):
        pan_channel = split_tts_ch
    capture_name = voice_name = ""
    try:
        from orchestrator.capture import device_name_of
        from orchestrator.voice import list_outputs
        outs = {d["id"]: d["name"] for d in list_outputs()}
        capture_name = outs.get(capture_device, "") or device_name_of(capture_device)
        voice_name = outs.get(voice_device, "")
    except Exception:                               # noqa: BLE001
        pass
    interp_note = ""
    if want_voice:
        if monitor_mode == "browser_tap":
            interp_note = ("页内视频浏览器直采：原声全音量直送识别，压减只影响监听——"
                           "压减窗口内字幕照常"
                           + (f"；译音走「{split_tts_ch}」声道分耳监听" if pan_channel
                              else "；译音单声道播放"))
        elif monitor_mode == "split":
            interp_note = (f"分频监听：原声持续从「{split_asr_ch}」声道进字幕，"
                           f"译音只播「{split_tts_ch}」声道"
                           f"（{capture_name or voice_name or '同端点'}）；"
                           "播报期无需静音、字幕不断流")
            if voice_auto and auto_reason:
                interp_note += f"（{auto_reason}）"
            interp_note += "；声道自检若检测到下混泄漏会自动回退「播报期静音」并在状态栏提示"
        elif monitor_mode == "mute":
            if voice_auto:
                interp_note = (f"一键配置：原声采集与译音都走「"
                               f"{capture_name or voice_name or '系统默认输出'}」；"
                               f"播报期间自动静音原声防自激")
                if auto_reason:
                    interp_note += f"（{auto_reason}）"
                interp_note += ("。如需画面外放、中文进耳机，可在下方"
                                "「设备（高级）」把译音改到耳机。")
            else:
                interp_note = (f"原声与译音都在「{capture_name or voice_name or '同一输出'}」；"
                               f"播报期间自动静音原声防自激（已按手动选择，不改采集）")
        elif capture_auto and voice_auto:
            interp_note = (f"一键配置：原声采集←「{capture_name or '系统默认输出'}」；"
                           f"译音→「{voice_name or '自动选择'}」；无需手动选择设备")
        elif capture_auto:
            interp_note = (f"原声采集自动←「{capture_name or '系统默认输出'}」；"
                           f"译音→「{voice_name or '所选听音设备'}」（译音为手动选择）")
        elif voice_auto:
            interp_note = (f"原声采集←「{capture_name or '所选采集设备'}」（手动选择）；"
                           f"译音自动→「{voice_name or '系统默认/耳机'}」")
        else:
            interp_note = (f"译音→「{voice_name or '所选听音设备'}」；"
                           f"原声采集←「{capture_name or '所选采集设备'}」")
    else:
        interp_note = (f"一键采集「{capture_name or '系统默认输出'}」；纯字幕不播报，无需选择设备"
                       if capture_auto else
                       f"采集「{capture_name or '所选设备'}」；纯字幕不播报")
    # 防自激策略统一由 monitor_mode 决定：只有 mute（旧行为/显式选择/自检回退）
    # 才在播报期丢采集块；split 靠声道隔离、browser_tap 天然无回环自激。
    # 旧 body 键 mute_on_playback 已在上面映射进 explicit_monitor，语义保持兼容。
    mute_on_play = monitor_mode == "mute"
    # scan 模式参数：默认值即 tako 实测配置（DEFAULT_SCAN_CFG），config 可覆写。
    # max_update_sec 从 tako 的 4.0 收紧到 2.5：HTTP 扫描足够便宜（~0.3–0.5s），
    # 连续朗读无停顿时也保持较快的字幕刷新（用户明确要求 <500ms 档体验）。
    scan_cfg = None
    if mode == "scan":
        scan_cfg = {"asr": asr_llama}
        for _ck, _sk in (("stream.scan_min_window_sec", "min_window_sec"),
                         ("stream.scan_interval_sec", "scan_interval_sec"),
                         ("stream.scan_confirm_sec", "scan_confirm_sec"),
                         ("stream.scan_min_update_sec", "min_update_sec"),
                         ("stream.scan_max_update_sec", "max_update_sec"),
                         ("stream.scan_trigger_silence_sec", "trigger_silence_sec"),
                         ("stream.scan_end_silence_sec", "end_silence_sec"),
                         ("stream.scan_max_speech_sec", "max_speech_sec"),
                         ("stream.scan_trim_min_sec", "trim_min_sec"),
                         ("stream.scan_trim_margin_sec", "trim_margin_sec"),
                         ("stream.scan_agreement", "agreement")):
            _v = cfg.get(_ck)
            if _v is not None:
                scan_cfg[_sk] = float(_v)
        # 一键克隆：保存首句原声，作为当前说话人的 Audio8 参考音
        # （★2026-12-21：即使启动时未开播报也保存，运行中开启播报仍能拿到首句参考）
        scan_cfg["save_ref"] = True
        scan_cfg.setdefault("ref_min_sec", 2.0)
        scan_cfg.setdefault("ref_max_sec", 15.0)
        scan_cfg.setdefault("ref_min_chars", 8)
    cap = LoopbackCapture(engine.asr, device_id=capture_device,
                          chunk_sec=float(body.get("chunk_sec")
                                          or cfg.get("stream.capture_chunk_sec", 3.0)),
                          language=src_lang,
                          # 死配置接线：长句上限与积压上限由配置控制（超时宁丢旧不追历史）
                          max_utterance_sec=float(cfg.get("stream.max_utterance_sec", 12.0)),
                          max_buffer_sec=float(cfg.get("stream.capture_max_buffer_sec", 6.0)),
                          work_dir=str(Path(cfg.get("app.output_dir")) / "_capture"),
                          mute_check=(lambda: (_voice_player is not None
                                               and bool(_voice_player.playing)))
                          if mute_on_play else None,
                          # ★分频监听：split 时采集只取 ASR 声道（TTS 只播对侧声道）
                          channel_select=(asr_ch_idx
                                          if monitor_mode == "split" else None),
                          # ★B1 浏览器直采：不开回环，块由 /ws/capture_in 注入
                          external_feed=tap_mode,
                          scan_backlog_sec=float(cfg.get("stream.scan_backlog_max_sec",
                                                         6.0)),
                          scan_cfg=scan_cfg)
    cap.mode_label = mode

    # ── 同传播报基础设施（★2026-12-21 无条件构建：支持采集运行中「译音播报」开关
    # 运行时启停——关闭=立即停播+清队列+卸载 GPU TTS；开启=重载引擎/播放器继续）。
    # 仅当 want_voice=True 时在启动阶段就加载 TTS + 启动播放器；want_voice=False 时
    # 运行中勾选也能懒加载（/api/capture/voice）。
    import collections as _collections
    from orchestrator.voice import VoicePlayer
    # ── 播报延迟遥测（「句终→出声 ≤2s」验收靠它归因）──────────────────
    # ev 字段：t_final(final 产出墙钟) / final_reason(commit|endpoint|force)
    #          t_flush(门控放行) / reason / chars / t_first_audio(首块合成完)
    #          first_path / t_play_start(播放子进程 start ack)
    _dub_events: "_collections.deque" = _collections.deque(maxlen=2000)
    _capture_state["dub_events"] = _dub_events
    _pending_evs: "_collections.deque" = _collections.deque(maxlen=64)

    # voice_play 事件：前端 B1 压减（GainNode 坡降/坡升）靠它驱动。
    # 回调在播放子进程 reader 线程执行（不变量 27：快且不抛）——
    # 只做 call_soon_threadsafe 转发，绝不在回调里做重活。
    _main_loop = asyncio.get_running_loop()

    def _emit_ts(ev: dict) -> None:
        try:
            _main_loop.call_soon_threadsafe(engine._emit, ev)
        except RuntimeError:            # 事件循环已关（停服竞态），忽略
            pass

    def _on_play_start(path: str) -> None:
        _emit_ts({"type": "voice_play", "playing": True, "path": path})
        for ev in list(_pending_evs):
            if ev.get("first_path") == path and "t_play_start" not in ev:
                ev["t_play_start"] = time.time()
                break

    _qa_keep_tts = os.environ.get("QA_KEEP_TTS", "").strip() == "1"

    def _on_play_done(path: str) -> None:
        _emit_ts({"type": "voice_play", "playing": False, "path": path})
        # 磁盘寿命：播完即删，避免 _voice 无限累积（旧实现 703 个 WAV）。
        # 长测 QA_KEEP_TTS=1 时保留供内容复核；只清本会话 TTS 产物。
        if _qa_keep_tts:
            return
        try:
            if path and os.path.isfile(path):
                os.remove(path)
        except Exception:                   # noqa: BLE001
            pass

    tts_dir = Path(cfg.get("app.output_dir")) / "_voice"
    tts_dir.mkdir(parents=True, exist_ok=True)
    # 启动新会话时清掉上次残留的 TTS WAV（旧实现只增不删，实测累积 703 个）；
    # 播放中的文件由 on_done 播完即删。
    try:
        if not _qa_keep_tts:
            for _old in tts_dir.glob("audio8_*.wav"):
                _old.unlink(missing_ok=True)
        # 分频自检突发残留（上一会话异常退出时可能留下）
        (tts_dir / "_split_check.wav").unlink(missing_ok=True)
    except Exception:                       # noqa: BLE001
        pass
    ref = cfg.get("tts.reference_audio", "")
    # 一键克隆：默认先用配置参考音；首句原声保存后切换到当前说话人（Audio8 生效）
    ref_state = {"audio": ref,
                 "text": cfg.get("tts.reference_text", ""),
                 "source": "config"}

    # R1 止血：合成任务从「每句 create_task（无界积压）」改为单消费者 + 有界队列。
    # 队列满 → drop-oldest（保最新定稿），积压增长斜率恒为 0，长时运行不追历史。
    _speak_q: asyncio.Queue = asyncio.Queue(maxsize=2)
    _capture_state["speak_dropped"] = 0

    # 运行时开关状态（/api/capture/voice）：enabled=当前是否在播报；provider=当前引擎
    voice_state = {"enabled": bool(want_voice), "unloading": None}
    voice_provider = ""
    base_tts_speed = 1.0
    _synth_busy = {"n": 0, "ev": asyncio.Event()}
    _synth_busy["ev"].set()

    def _ensure_voice_player() -> None:
        """懒创建/复用常驻播放器（关闭时销毁，开启时重建；设备/声道沿用启动决议）。"""
        global _voice_player
        if _voice_player is not None:
            return
        _voice_player = VoicePlayer(device_id=voice_device,
                                    on_start=_on_play_start,
                                    on_done=_on_play_done,
                                    pan_channel=pan_channel)
        _voice_player.start()

    async def _speak(text: str, ev: "dict | None" = None) -> None:
        if not text.strip() or _voice_player is None or not voice_state["enabled"]:
            return
        pp = engine.tts.get(voice_provider) or engine.tts
        # 滞后提速：播放排队 > 阈值一半时把原生语速引擎（kokoro）临时提到
        # dub_lag_speedup 消化队列（实测连续密语时合成快于播放，滞后藏在
        # 播放队列里，采集 backlog 看不见）；回落到低位后恢复基准语速。
        if hasattr(pp, "speed") and dub_lag_speedup > 1.0 and dub_lag_max > 0:
            try:
                lag_now = float(getattr(_voice_player, "queued_sec", 0.0))
                pp.speed = (dub_lag_speedup if lag_now > dub_lag_max * 0.5
                            else base_tts_speed)
            except Exception:               # noqa: BLE001
                pass
        _synth_busy["n"] += 1
        _synth_busy["ev"].clear()
        try:
            async for ch in pp.synthesize(
                    text, ref_state["audio"], ["neutral"],
                    {"out_dir": str(tts_dir), "ref_text": ref_state["text"]}):
                if not voice_state["enabled"]:
                    break                   # 运行中被关闭：不再入队剩余子句
                if ev is not None and "t_first_audio" not in ev:
                    ev["t_first_audio"] = time.time()
                    ev["first_path"] = ch.path
                    _pending_evs.append(ev)
                if _voice_player is not None:
                    _voice_player.enqueue(ch.path)
        except Exception as e:              # noqa: BLE001
            if ev is not None:
                ev["error"] = f"{type(e).__name__}: {e}"[:160]
            if voice_state["enabled"]:      # 关闭触发的 worker 中断不刷错误日志
                engine.log("warning", f"同传播报失败: {e}")
        finally:
            _synth_busy["n"] = max(0, _synth_busy["n"] - 1)
            if _synth_busy["n"] == 0:
                _synth_busy["ev"].set()

    async def _speak_loop() -> None:
        while True:
            text, ev = await _speak_q.get()
            if not voice_state["enabled"]:
                continue
            await _speak(text, ev)

    def _speak_submit(text: str, ev: "dict | None" = None) -> None:
        if not voice_state["enabled"]:
            return
        try:
            _speak_q.put_nowait((text, ev))
        except asyncio.QueueFull:
            try:
                _speak_q.get_nowait()
                _capture_state["speak_dropped"] += 1
            except asyncio.QueueEmpty:
                pass
            try:
                _speak_q.put_nowait((text, ev))
            except asyncio.QueueFull:
                _capture_state["speak_dropped"] += 1

    def _drain_speak_q() -> None:
        while True:
            try:
                _speak_q.get_nowait()
            except asyncio.QueueEmpty:
                break

    if want_voice:
        _ensure_voice_player()
        # 关键：同传时 ASR 必须常驻。不能用 _ensure_tts() 的默认行为（serial 策略会卸 ASR，
        # 实测导致带播报启动后 25 秒无字幕、无播报）。返回实际可用的零显存引擎。
        # prefer：一键预设指定的 TTS 引擎（audio8_tts/pyttsx3/llama_tts…），
        # 显存预算不足时仍自动退到零显存候选。
        voice_provider = await engine._ensure_tts(keep_asr=True,
                                                  prefer=tts_prefer)
        # 滞后提速的基准语速：仅对原生 speed 引擎（llama_tts/kokoro）有意义
        base_tts_speed = float(getattr(engine.tts.get(voice_provider),
                                       "speed", 1.0) or 1.0)

    # ── 播报质量门控（用户要求 #1：「在人员停止说话或信息基本表述完整时再TTS输出」）──
    # 旧行为：每个 final 立刻播 → final 常是 max_utt 硬切的半截话 → 播报全是碎句。
    # 新行为（dub_mode=sentence，默认）：final 译文先进缓冲，满足任一条件才合成播报：
    #   a) 句末标点收尾且长度达标（信息表述完整）；
    #   b) 说话人停顿 ≥gate_silence_sec（人停了，剩余缓冲必须立刻播出）；
    #   c) 缓冲等待 ≥gate_max_wait_sec（兜底，播报永不无限落后）。
    # 短碎片（"Yeah." "好。"）自动与后续整句合并成一次连贯播报。
    # dub_mode=immediate 保留旧行为（低延迟档）。
    dub_mode = str(body.get("dub_mode") or pcfg.get("dub_mode")
                   or cfg.get("voice.dub_mode", "sentence") or "sentence").lower()
    # gate 只由 dub_mode 决定；是否真的在播报由运行时 voice_state["enabled"] 决定
    # （★2026-12-21：关闭播报后再开启，沿用同一门控档位继续对后续定稿播报）
    gate = dub_mode == "sentence"
    gate_min_chars = float(pcfg.get("gate_min_chars",
                                    cfg.get("voice.gate_min_chars", 8)))
    gate_silence = float(pcfg.get("gate_silence_sec",
                                  cfg.get("voice.gate_silence_sec", 1.2)))
    gate_max_wait = float(pcfg.get("gate_max_wait_sec",
                                   cfg.get("voice.gate_max_wait_sec", 6.0)))
    # ── 滞后治理（第四轮）：连续密语时译音播放会累积滞后（合成快于播放消耗），
    # 三档 150s 实测 p50 8.8–13.3s（bt_interp_<档>.json）。治理两招：
    #   1) 播放排队 > dub_lag_max_sec → 本句跳过播报（字幕照常），滞后有硬上限；
    #   2) 排队 > 一半阈值 → 原生语速引擎（llama_tts）临时提速消化队列，尽量不跳句。
    dub_lag_max = float(pcfg.get("dub_lag_max_sec",
                                 cfg.get("voice.dub_lag_max_sec", 3.0)))
    dub_lag_speedup = float(pcfg.get("dub_lag_speedup",
                                     cfg.get("voice.dub_lag_speedup", 1.35)))
    dub_buf: list = []
    dub_t = {"first": 0.0, "last": 0.0}
    dub_meta = {"t_final": 0.0, "reasons": []}     # 缓冲中首个 final 的遥测锚点

    def _ends_sentence(s: str) -> bool:
        s = (s or "").rstrip()
        if not s:
            return False
        if s[-1] in "\"'”’』」》)":
            s = s[:-1].rstrip()
        return bool(s) and s[-1] in ".!?。！？…"

    def _dub_flush(reason: str) -> None:
        if not dub_buf:
            return
        if not voice_state["enabled"]:
            # 运行中关闭播报：丢弃门控缓冲，不播旧句（重开后只对新定稿播报）
            dub_buf.clear()
            dub_t["first"] = 0.0
            dub_t["last"] = 0.0
            dub_meta["t_final"] = 0.0
            dub_meta["reasons"] = []
            return
        text = " ".join(t.strip() for t in dub_buf if t.strip())
        dub_buf.clear()
        dub_t["first"] = 0.0
        ev = {"t_final": dub_meta["t_final"],
              "final_reason": "+".join(dub_meta["reasons"]) or "",
              "t_flush": time.time(), "reason": reason, "chars": len(text),
              "text": text[:500]}
        dub_meta["t_final"] = 0.0
        dub_meta["reasons"] = []
        if text:
            _capture_state["dub_flushed"] = _capture_state.get("dub_flushed", 0) + 1
            _capture_state["dub_last_reason"] = reason
            lag = (float(getattr(_voice_player, "queued_sec", 0.0))
                   if _voice_player is not None else 0.0)
            ev["player_lag_sec"] = round(lag, 2)
            if dub_lag_max > 0 and lag > dub_lag_max:
                # 跳句保实时：像真人同传「跟不上就抓大意」，字幕仍完整
                ev["skipped_lag"] = True
                _capture_state["speak_skipped_lag"] = (
                    _capture_state.get("speak_skipped_lag", 0) + 1)
                try:
                    _dub_events.append(ev)        # want_voice 时必存在
                except NameError:
                    pass
                logger.warning("译音滞后 %.1fs 超上限 %.1fs：跳过本句播报（%d 字）",
                               lag, dub_lag_max, len(text))
                return
            try:
                _dub_events.append(ev)            # want_voice 时必存在
            except NameError:
                pass
            _speak_submit(text, ev)

    async def _dub_flusher() -> None:
        """停顿/超时触发的门控冲刷（消费循环阻塞在 cond.wait 时也要能播）。"""
        while True:
            await asyncio.sleep(0.3)
            if not gate or not dub_buf or not voice_state["enabled"]:
                continue
            now_t = time.time()
            if now_t - dub_t["last"] >= gate_silence:
                _dub_flush("silence")
            elif dub_t["first"] and now_t - dub_t["first"] >= gate_max_wait:
                _dub_flush("timeout")

    async def _set_voice_enabled(enabled: bool) -> dict:
        """运行中切换译音播报（★2026-12-21，/api/capture/voice）。

        关闭：立即停播放器（切当前声音 + 清队列）→ 清待合成/门控缓冲 → 卸载 GPU TTS
        （释放显存，ASR 保留）；不重播关闭前被截断的句子。
        开启：按预设重新加载 TTS（如 Audio8 冷加载较慢，期间字幕/采集不受影响）→
        启动播放器 → 对后续定稿恢复播报（沿用启动时的门控档位与设备/声道）。
        """
        global _voice_player
        nonlocal voice_provider, base_tts_speed, monitor_mode
        enabled = bool(enabled)
        if enabled == bool(voice_state["enabled"]):
            return {"ok": True, "enabled": enabled, "provider": voice_provider}
        if enabled:
            # 若上一次关闭的后台卸载仍在进行，先等它结束（避免与重载交错）
            ut = voice_state.get("unloading")
            if ut is not None and not ut.done():
                try:
                    await ut
                except Exception:               # noqa: BLE001
                    pass
            provider = await engine._ensure_tts(keep_asr=True, prefer=tts_prefer)
            voice_provider = provider
            base_tts_speed = float(getattr(engine.tts.get(provider),
                                           "speed", 1.0) or 1.0)
            # 启动时是纯字幕（monitor_mode=off）：运行中开启播报需补防自激策略。
            # 简单稳妥：回环采集且与译音可能同端点 → 回退「播报期静音」兜底
            # （不动态启用未自检的分频）；直采/异端点无需静音。
            if monitor_mode == "off":
                loopback = not getattr(cap, "external_feed", False)
                same_ep_rt = loopback and (not voice_device
                                           or voice_device == capture_device)
                if same_ep_rt:
                    cap.mute_check = lambda: (_voice_player is not None
                                              and bool(_voice_player.playing))
                    monitor_mode = "mute"
                else:
                    monitor_mode = ("separate" if loopback else "browser_tap")
                _capture_state["monitor_mode"] = monitor_mode
            _ensure_voice_player()
            voice_state["enabled"] = True
            _capture_state["voice_enabled"] = True
            _capture_state["voice_provider"] = provider
            _capture_state["dub_mode"] = dub_mode
            engine.log("info", f"同传播报已开启（运行时）：{provider}"
                               f"（monitor_mode={monitor_mode}）")
            return {"ok": True, "enabled": True, "provider": provider,
                    "monitor_mode": monitor_mode}
        # ── 关闭 ──
        voice_state["enabled"] = False
        _capture_state["voice_enabled"] = False
        vp = _voice_player
        _voice_player = None
        if vp is not None:
            try:
                # 立即切当前声音并清空播放队列（放到线程里，避免同步 join 阻塞事件循环）
                await asyncio.to_thread(vp.stop)
            except Exception as e:          # noqa: BLE001
                logger.warning("停播放器异常: %s", e)
        _drain_speak_q()
        dub_buf.clear()
        dub_t["first"] = 0.0
        dub_t["last"] = 0.0
        dub_meta["t_final"] = 0.0
        dub_meta["reasons"] = []
        _emit_ts({"type": "voice_play", "playing": False, "stopped": True})
        # 卸载 GPU TTS（Audio8 worker 关闭需数秒）放后台：不阻塞前端按钮与状态查询；
        # 响应先返回 unloading=true，status 的 tts.loaded 随后变空。
        async def _unload_later() -> None:
            try:
                await asyncio.wait_for(_synth_busy["ev"].wait(), timeout=1.5)
            except asyncio.TimeoutError:
                pass
            try:
                await engine._unload_tts_gpu()
            except Exception as e:          # noqa: BLE001
                engine.log("warning", f"卸载 TTS 失败: {e}")
            engine.log("info", "同传播报已关闭（运行时）：GPU TTS 已卸载")
        voice_state["unloading"] = asyncio.get_running_loop().create_task(
            _unload_later())
        engine.log("info", "同传播报已关闭（运行时）：已停止播报，正在卸载 GPU TTS")
        return {"ok": True, "enabled": False, "provider": voice_provider,
                "unloading": True}

    # ── ★2026-12-21 分频监听自检/运行时守卫 + 浏览器直采 watchdog ──────────
    # 详见 docs/方案_分频监听与原声压减_20261221.md §2.4/§3.2。
    def _degrade_to_mute(reason: str) -> None:
        """split → mute 降级：挂回播报期丢块（旧防自激），状态全量可见。"""
        nonlocal monitor_mode
        monitor_mode = "mute"
        cap.mute_check = lambda: (_voice_player is not None
                                  and bool(_voice_player.playing))
        _capture_state["monitor_mode"] = "mute"
        _capture_state.setdefault("split", {})["leak"] = True
        engine.log("warning", f"分频监听降级为播报期静音：{reason}")

    async def _split_selfcheck() -> None:
        """分频监听启动自检：已知突发 → 捕获双声道归一化相关 → 通过或降级。

        数字下混泄漏（系统单声道音频/空间音效/驱动内部混音）时 ASR 声道
        ≈ k×突发波形，相关系数高；正常原声节目与突发不相关。coef_tts 过低
        说明突发没到达该端点回环（端点不一致/设备静音），隔离同样不可信 → 降级。
        """
        sc_res = {"ran": True, "pass": False, "coef_asr": None,
                  "coef_tts": None, "reason": ""}
        _capture_state.setdefault("split", {})["selfcheck"] = sc_res
        burst = str(Path(cfg.get("app.output_dir")) / "_voice" / "_split_check.wav")
        prev_mute = cap.mute_check
        try:
            from orchestrator.capture import TARGET_SR, probe_leak
            from orchestrator.voice import make_check_burst
            import numpy as np
            import soundfile as sf
            # 1) 等采集按立体声打开（最多 6s）。判据必须是 split_available+Hz 格式：
            #    tap 回退场景 record_format 初值为 "browser-tap"（非空但设备未开），
            #    只看非空会短路等待 → 误判「非立体声」降级 mute（实测踩坑）。
            for _ in range(60):
                rf = cap.record_format or ""
                if not cap.running:
                    break
                if getattr(cap, "split_available", False) and "Hz" in rf:
                    break
                await asyncio.sleep(0.1)
            if not cap.running:
                sc_res["reason"] = "采集未在运行"
                return
            if not (getattr(cap, "split_available", False)
                    and "Hz" in (cap.record_format or "")):
                sc_res["reason"] = (f"采集端点未按立体声打开"
                                    f"（{cap.record_format or '未知格式'}）")
                _degrade_to_mute(sc_res["reason"] + "，无法声道隔离")
                return
            # 2) 自检期丢采集块（突发不进 ASR；约 1–2s，muted_chunks 如实计数）
            cap.mute_check = lambda: True
            leak_th = float(cfg.get("voice.split_leak_coef", 0.15))
            # 检出下限：随机不相关信号的相关系数 ≈ 2/√N（0.5s@16k → ~0.03），
            # 0.12 已是 4× 噪声底。响原声与突发同播会稀释相关（实测 0.22 电平
            # 突发在响原声下 coef_tts 掉到 0.17 → 误降级）→ 更高电平 + 以
            # play_start_ts 锚定的精确测量窗 + 相对判据 + 一次加强重试。
            floor = 0.12
            coef_asr = coef_tts = 0.0
            passed = leaked = False
            attempt = 0
            for attempt, (lvl, bdur) in enumerate(((0.45, 0.5), (0.75, 0.8))):
                await asyncio.to_thread(make_check_burst, burst, bdur, 48000, lvl)
                d, bsr = await asyncio.to_thread(sf.read, burst)
                ref16 = np.interp(
                    np.linspace(0.0, 1.0, max(1, int(len(d) * TARGET_SR / bsr))),
                    np.linspace(0.0, 1.0, len(d)), d).astype("float32")
                spoken0 = int(getattr(_voice_player, "spoken", 0))
                pts0 = float(getattr(_voice_player, "play_start_ts", 0.0))
                t_enq = time.time()
                _voice_player.enqueue(burst)
                # 3) 等播完（最多 20s，含常驻播放子进程冷启动）
                for _ in range(200):
                    await asyncio.sleep(0.1)
                    if int(getattr(_voice_player, "spoken", 0)) > spoken0:
                        break
                # 精确测量窗：以 start ack（play_start_ts）为锚，而非入队时刻
                pts = float(getattr(_voice_player, "play_start_ts", 0.0))
                t_play = pts if pts > pts0 else t_enq
                await asyncio.sleep(0.25)          # 回环环形缓冲排空尾巴
                asr_ch, tts_ch = cap.channel_window(t_play - 0.35,
                                                    t_play + bdur + 0.5)
                coef_tts = probe_leak(tts_ch, ref16)[0] if tts_ch.size else 0.0
                coef_asr = probe_leak(asr_ch, ref16)[0] if asr_ch.size else 0.0
                if coef_asr >= leak_th:
                    leaked = True                  # 泄漏确凿，无需重试
                    break
                if coef_tts >= floor and coef_tts > 2.0 * coef_asr:
                    passed = True
                    break
                # 未检出/含糊 → 加强重试（更高电平、更长突发）
            sc_res.update({"coef_asr": coef_asr, "coef_tts": coef_tts,
                           "attempt": attempt})
            if leaked:
                sc_res["reason"] = (f"声道下混泄漏（ASR 声道 coef={coef_asr:.2f} ≥ "
                                    f"{leak_th}）：可能开启了系统「单声道音频」/空间音效")
                _degrade_to_mute(sc_res["reason"])
            elif passed:
                sc_res["pass"] = True
                engine.log("info",
                           f"分频监听自检通过（第{attempt + 1}次）：ASR 声道 "
                           f"coef={coef_asr:.3f}、译音声道 coef={coef_tts:.3f}")
            else:
                sc_res["reason"] = (f"译音声道未检出自检突发（coef={coef_tts:.2f} < "
                                    f"{floor}，已加强重试）：端点不一致或设备异常")
                _degrade_to_mute(sc_res["reason"])
        except Exception as e:                    # noqa: BLE001
            sc_res["reason"] = f"{type(e).__name__}: {e}"
            _degrade_to_mute(f"自检异常：{sc_res['reason']}")
        finally:
            if monitor_mode == "split":           # 已降级则保留降级挂上的 mute_check
                cap.mute_check = prev_mute
            try:
                os.remove(burst)
            except OSError:
                pass

    async def _split_guard() -> None:
        """运行时泄漏守卫（★2026-12-21 重写：与自检同锚定的双声道相关法）。

        旧实现用「当前时刻前 1.8s 窗 + 任意对齐」做相关（阈值 0.15），既可能漏
        （真实泄漏要恰好落在窗口对齐范围内）又会在真实设备上误判——用户实况：
        自检通过（coef_asr=0.0095 / coef_tts=0.8946），运行时却连续两次 >0.15
        → 误降级 mute → 播报期丢采集块 → 字幕断档、体感「翻译慢」。重写后：
        * 以 `VoicePlayer.play_start_ts`（start ack）为锚，在开播后取
          [t_play-0.35, t_play+0.35+m+0.35] 窗，ASR 声道与译音声道同时做相关
          （窗长对称保证模板位于 probe_leak 的搜索中心）；
        * 判泄漏须**两声道都强相关**：译音声道 coef_tts ≥ 0.50（确认 TTS 确实在播，
          否则本次不判定）、ASR 声道 coef_asr ≥ 0.35 且 ≥ 0.5×coef_tts（离线实测
          「独立语音 vs 短 TTS 模板」1800 窗：p99.9=0.275、max=0.306，旧阈值 0.15
          必然误报；真实下混时左声道含译音，coef_asr≈0.4–0.7 且与 coef_tts 同量级）；
        * 连续 2 个播报窗命中才降级 mute；系数进 info 日志便于复核。
        """
        from orchestrator.capture import TARGET_SR, probe_leak
        import numpy as np
        import soundfile as sf
        leak_th = 0.35
        ratio_th = 0.5
        tts_th = 0.50                         # 译音声道须清晰检出 TTS 才做判定
        streak = 0
        pending = None                        # 待测的一窗：{path,t_play,ref16,ready_at}
        while True:
            await asyncio.sleep(0.35)
            if _capture_state.get("monitor_mode") == "mute":
                return                        # 已降级，守卫结束
            vp = _voice_player
            now = time.time()
            if pending is None:
                path = getattr(vp, "playing", None) if vp is not None else None
                t_play = float(getattr(vp, "play_start_ts", 0.0) or 0.0)
                if (not path or not os.path.isfile(path)
                        or path.endswith("_split_check.wav")
                        or not t_play or now - t_play > 1.2
                        or now < t_play):
                    continue
                try:
                    d, sr0 = await asyncio.to_thread(sf.read, path)
                    m = d.mean(axis=1) if getattr(d, "ndim", 1) > 1 else d
                    n16 = int(len(m) * TARGET_SR / sr0)
                    if n16 < 1600:
                        continue
                    m_dur = min(1.0, n16 / TARGET_SR)   # 最多取 1s 模板
                    ref16 = np.interp(
                        np.linspace(0.0, 1.0, max(1, int(m_dur * TARGET_SR))),
                        np.linspace(0.0, 1.0, len(m)), m).astype("float32")
                except Exception:             # noqa: BLE001
                    continue
                # 模板（m_dur）以 t_play 为起点，窗两侧各留 0.35s → 位于搜索中心
                pending = {"t_play": t_play, "ref16": ref16,
                           "ready_at": t_play + m_dur + 0.75}
                continue
            if now < pending["ready_at"]:
                continue
            if now > pending["ready_at"] + 3.0:
                pending = None
                continue
            cur = pending
            pending = None
            t_play = cur["t_play"]
            m_dur = len(cur["ref16"]) / float(TARGET_SR)
            try:
                asr_ch, tts_ch = cap.channel_window(
                    t_play - 0.35, t_play + m_dur + 0.70)
                if asr_ch.size < 1600:
                    continue
                coef_asr = probe_leak(asr_ch, cur["ref16"])[0]
                coef_tts = probe_leak(tts_ch, cur["ref16"])[0]
            except Exception:                 # noqa: BLE001
                continue
            leak = (coef_asr >= leak_th and coef_tts >= tts_th
                    and coef_asr >= ratio_th * coef_tts)
            if coef_asr > 0.05 or leak:
                engine.log("info", f"分频守卫检查：coef_asr={coef_asr:.3f} "
                                   f"coef_tts={coef_tts:.3f}"
                                   + ("（疑似泄漏）" if leak else ""))
            if coef_tts < tts_th:
                continue                      # 译音声道未清晰检出 TTS：本次不判定
            if leak:
                streak += 1
                engine.log("warning",
                           f"分频守卫：ASR 声道检测到译音泄漏 coef_asr={coef_asr:.2f} "
                           f"coef_tts={coef_tts:.2f}（{streak}/2）")
                if streak >= 2:
                    sp = _capture_state.setdefault("split", {})
                    sp["leak_events"] = int(sp.get("leak_events", 0)) + 1
                    _degrade_to_mute(f"运行时守卫连续命中（asr={coef_asr:.2f} "
                                     f"tts={coef_tts:.2f}）")
                    return
            else:
                streak = 0

    def _tap_fallback(reason: str) -> None:
        """浏览器直采断流 → 回环兜底：按 pan 能力补防自激策略（不停会话）。"""
        nonlocal monitor_mode
        if not getattr(cap, "external_feed", False):
            return
        engine.log("warning", f"浏览器直采断流（{reason}），回退回环采集")
        if pan_channel:
            # TTS 仍只播译音声道 → 回退后按 split 语义隔离，再自检确认
            cap.channel_select = asr_ch_idx
            cap.start_device_fallback()
            monitor_mode = "split"
            _capture_state["monitor_mode"] = "split"
            _capture_state.setdefault("split", {}).update(
                {"asr_channel": split_asr_ch, "leak": False})
            try:
                asyncio.get_running_loop().create_task(_split_selfcheck())
            except RuntimeError:
                pass
        else:
            cap.channel_select = None
            cap.mute_check = lambda: (_voice_player is not None
                                      and bool(_voice_player.playing))
            cap.start_device_fallback()
            monitor_mode = "mute"
            _capture_state["monitor_mode"] = "mute"

    async def _tap_watchdog() -> None:
        """直采模式 8s 无数据（客户端建图失败/WS 未连）→ 回退回环兜底。"""
        t0 = time.time()
        while True:
            await asyncio.sleep(2.0)
            if not cap.running or not getattr(cap, "external_feed", False):
                return
            if cap.fed_blocks > 0:
                return                            # 直采正常，watchdog 结束
            if time.time() - t0 >= 8.0:
                _tap_fallback("8 秒无直采数据")
                return

    async def _run() -> None:
        global _capture_ctrl
        _capture_state.update({"running": True, "cues": 0, "started": time.time(),
                               "target": target, "error": "", "mode": mode,
                               "dub_mode": dub_mode if want_voice else "",
                               "voice_enabled": bool(want_voice),
                               "voice_provider": (voice_provider if want_voice
                                                  else ""),
                               "voice_ref_audio": "", "voice_ref_text": "",
                               "voice_ref_source": "config",
                               # 原文先显示：首原文/首译文分开记；source_updates 为原始假设数
                               "source_updates": 0, "translation_updates": 0,
                               "first_source_ms": None, "first_translation_ms": None,
                               "mt_latencies_ms": [], "source_times_ms": [],
                               # ★分频监听/压减/直采状态（2026-12-21）
                               "monitor_mode": monitor_mode,
                               "split": {"tts_channel": pan_channel or "",
                                         "asr_channel": (split_asr_ch
                                                         if monitor_mode == "split"
                                                         else ""),
                                         "available": False, "leak": False,
                                         "leak_events": 0, "selfcheck": {}},
                               "duck": {"enabled": duck_source != "off",
                                        "source": duck_source,
                                        "level": duck_level, "tap": tap_mode},
                               "tap": {"active": tap_mode},
                               "qa_keep_tts": os.environ.get("QA_KEEP_TTS", "").strip() == "1"})
        # speak_loop 始终创建（运行中可开启播报）；flusher 仅 sentence 门控档需要
        speak_task = asyncio.create_task(_speak_loop())
        flusher_task = asyncio.create_task(_dub_flusher()) if gate else None
        # 分频自检→守卫（split）；直采 watchdog（browser_tap）。降级路径见 _degrade_to_mute。
        selfcheck_task = guard_task = tap_task = None
        if monitor_mode == "split" and want_voice:
            if bool(cfg.get("voice.split_selfcheck", True)):
                selfcheck_task = asyncio.create_task(_split_selfcheck())
            if bool(cfg.get("voice.split_runtime_guard", True)):
                guard_task = asyncio.create_task(_split_guard())
        elif tap_mode:
            tap_task = asyncio.create_task(_tap_watchdog())
        # ── 两步字幕（★2026-12-21，参照上游 febilly/realtime-subtitle 的分步展示）：
        # ① 原文(ASR)一到立即 emit `source`——**不在 MT 后面排队**（旧实现把 source
        #    放在 `await translator.update` 之前但同一循环里，MT 慢时后续 source 全被
        #    阻塞，字幕整体变慢）；
        # ② 字幕单元(utterance_id)的待译中间版本合并为最新（同一单元未开始翻译的
        #    旧版本直接丢弃，final 必保留）；MT 在独立循环里按单元顺序流式修订
        #    （StreamRevise 持有上一版译文，避免整行重译闪烁），到达后 emit `cue`
        #    原位替换译文；source/cue 均带单调 `rev`，前端拒绝过期版本、迟到译文
        #    不覆盖更晚已采用的显示。
        import collections
        txq: "collections.deque[dict]" = collections.deque()
        cond = asyncio.Condition()
        asr_done = {"v": False}
        tx_cap = max(4, int(cfg.get("stream.pending_max", 8)))
        rev_state = {"n": 0}

        def _emit_source(u: dict) -> None:
            """ASR 一到立即上屏：只发原文、不等 MT（外语原文同样先显示）。"""
            t_start = round(max(0.0, u["elapsed"] - 2.5), 2)
            src_lat = max(0, int((u["t_wall"] - _capture_state["started"]) * 1000))
            _capture_state["source_updates"] = \
                _capture_state.get("source_updates", 0) + 1
            if _capture_state.get("first_source_ms") is None:
                _capture_state["first_source_ms"] = src_lat
            try:
                _capture_state.setdefault("source_times_ms", []).append(src_lat)
                if len(_capture_state["source_times_ms"]) > 400:
                    del _capture_state["source_times_ms"][:-400]
            except Exception:                   # noqa: BLE001
                pass
            engine._emit({
                "type": "source", "utterance_id": u["uid"], "rev": u["rev"],
                "t_start": t_start, "t_end": round(u["elapsed"], 2),
                "source": u["source"], "source_final": bool(u["final"]),
                "translation_pending": True,
                "asr_ms": u["asr_ms"], "latency_ms": src_lat,
                "source_kind": "system_audio", "t_wall": u["t_wall"],
            })

        async def _produce() -> None:
            try:
                gen = cap.scan_updates() if mode == "scan" else cap.stream_updates()
                async for upd in gen:
                    rev_state["n"] += 1
                    u = {"source": upd.source, "final": bool(upd.is_final),
                         "uid": upd.utterance_id, "asr_ms": upd.asr_ms,
                         "elapsed": time.time() - _capture_state["started"],
                         "t_wall": time.time(), "rev": rev_state["n"],
                         "final_reason": getattr(upd, "final_reason", ""),
                         "ref_audio": getattr(upd, "ref_audio", ""),
                         "ref_text": getattr(upd, "ref_text", "")}
                    # 一键克隆：首句原声参考在首个带参考的 final 到达时切换（当前说话人）
                    if u.get("ref_audio") and ref_state["source"] == "config":
                        ref_state.update({"audio": u["ref_audio"],
                                          "text": u.get("ref_text") or u["source"],
                                          "source": "first_utterance"})
                        _capture_state["voice_ref_audio"] = u["ref_audio"]
                        _capture_state["voice_ref_text"] = ref_state["text"]
                        _capture_state["voice_ref_source"] = "first_utterance"
                        engine.log("info",
                                   f"一键克隆参考：首句原声 {u['ref_audio']} "
                                   f"({len(ref_state['text'])}字)")
                    # ① 原文立即上屏（不等 MT / 不排队）
                    _emit_source(u)
                    # ② 翻译队列：同单元未开始的中间版本合并为最新；final 必保留
                    async with cond:
                        if (txq and txq[-1]["uid"] == u["uid"]
                                and not txq[-1]["final"]):
                            txq[-1] = u
                        else:
                            txq.append(u)
                        while len(txq) > tx_cap:
                            idx = next((i for i, x in enumerate(txq)
                                        if not x["final"]), None)
                            if idx is None:
                                break
                            del txq[idx]
                            _capture_state["mt_dropped"] = \
                                _capture_state.get("mt_dropped", 0) + 1
                        cond.notify_all()
            except asyncio.CancelledError:
                raise
            except Exception as e:                # noqa: BLE001
                _capture_state["error"] = f"ASR:{type(e).__name__}: {e}"
            finally:
                async with cond:
                    asr_done["v"] = True
                    cond.notify_all()

        prod = asyncio.create_task(_produce())
        skip_gate = float(cfg.get("stream.voice_backlog_skip_sec", 4.0))
        _capture_state["speak_skipped"] = 0
        _capture_state["speak_skipped_lag"] = 0

        def _after_translation(u: dict, res) -> None:
            """译文到达：发 cue（带 rev）+ 指标 + 播报门控/提交（与原文显示解耦）。"""
            trans_lat = max(0, int((time.time() - _capture_state["started"]) * 1000))
            if _capture_state.get("first_translation_ms") is None:
                _capture_state["first_translation_ms"] = trans_lat
            _capture_state["translation_updates"] = \
                _capture_state.get("translation_updates", 0) + 1
            try:
                _capture_state.setdefault("mt_latencies_ms", []).append(
                    int(res.latency_ms or 0))
                if len(_capture_state["mt_latencies_ms"]) > 400:
                    del _capture_state["mt_latencies_ms"][:-400]
            except Exception:                   # noqa: BLE001
                pass
            engine._emit({
                "type": "cue", "utterance_id": u["uid"], "rev": u["rev"],
                "t_start": round(max(0.0, u["elapsed"] - 2.5), 2),
                "t_end": round(u["elapsed"], 2),          # 以 ASR 完成时刻计，非 MT 后
                "source": res.source, "translation": res.translation,
                "is_final": res.is_final, "revised": res.revised,
                "erased_chars": res.erased_chars,
                "asr_ms": u["asr_ms"], "mt_ms": res.latency_ms,
                "source_kind": "system_audio",
                "source_final": bool(u["final"]), "translation_pending": False,
                "latency_ms": trans_lat,
            })
            _capture_state["cues"] += 1
            if not voice_state["enabled"]:
                return
            # 同传：定稿才播（草稿播了会反复重念）。
            # 字幕优先降级：积压高时 TTS 与 ASR 抢 GPU 会让滞后雪上加霜，
            # 此时跳过本句播报（社区实时工具「shed load, keep display live」的做法），
            # 计数可见——宁可少播一句，也不让字幕越拖越远。
            if res.is_final and res.translation.strip():
                if float(getattr(cap, "backlog_sec", 0.0) or 0.0) > skip_gate:
                    _capture_state["speak_skipped"] = \
                        _capture_state.get("speak_skipped", 0) + 1
                elif gate:
                    # 门控：缓冲整句，完整/停顿/超时三种条件之一才播报
                    now_t = time.time()
                    if not dub_buf:
                        dub_t["first"] = now_t
                        dub_meta["t_final"] = u["t_wall"]
                    dub_meta["reasons"].append(u["final_reason"] or "?")
                    dub_buf.append(res.translation.strip())
                    dub_t["last"] = now_t
                    joined = " ".join(dub_buf)
                    if _ends_sentence(joined) and (
                            len(joined) >= gate_min_chars
                            or now_t - dub_t["first"] >= gate_max_wait):
                        _dub_flush("complete")
                else:
                    lag_i = (float(getattr(_voice_player, "queued_sec", 0.0))
                             if _voice_player is not None else 0.0)
                    ev = {"t_final": u["t_wall"],
                          "final_reason": u["final_reason"],
                          "t_flush": time.time(), "reason": "immediate",
                          "chars": len(res.translation.strip()),
                          "text": res.translation.strip()[:500],
                          "player_lag_sec": round(lag_i, 2)}
                    if dub_lag_max > 0 and lag_i > dub_lag_max:
                        ev["skipped_lag"] = True
                        _capture_state["speak_skipped_lag"] = (
                            _capture_state.get("speak_skipped_lag", 0) + 1)
                    else:
                        _speak_submit(res.translation, ev)
                    _dub_events.append(ev)

        try:
            while True:
                async with cond:
                    while not txq and not asr_done["v"]:
                        await cond.wait()
                    if not txq and asr_done["v"]:
                        break
                    u = txq.popleft()
                res = await translator.update(u["source"], final=u["final"])
                _after_translation(u, res)
        except asyncio.CancelledError:
            pass
        except Exception as e:                    # noqa: BLE001
            _capture_state["error"] = f"{type(e).__name__}: {e}"
            engine._emit({"type": "capture_error", "error": _capture_state["error"]})
        finally:
            if gate and voice_state["enabled"]:
                _dub_flush("end")          # 收尾：缓冲里没播完的也要播出
            prod.cancel()
            cap.stop()
            if speak_task is not None:
                speak_task.cancel()
            if flusher_task is not None:
                flusher_task.cancel()
            for _t in (selfcheck_task, guard_task, tap_task):
                if _t is not None:
                    _t.cancel()
            _capture_state["running"] = False
            _capture_state["dropped"] = cap.dropped
            _capture_ctrl = None
            if want_voice or _capture_state.get("voice_enabled"):
                # 兜底解除前端压减（播放中停止采集时 on_done 不会再来）
                try:
                    engine._emit({"type": "voice_play", "playing": False,
                                  "stopped": True})
                except Exception:           # noqa: BLE001
                    pass

    _capture_task = asyncio.create_task(_run())
    global _capture_obj
    _capture_obj = cap
    _tap_fallback_fn = _tap_fallback if tap_mode else None
    _capture_ctrl = _set_voice_enabled
    clone_note = ""
    if want_voice:
        clone_note = ("克隆音色：自动取首句原声作参考（首句过短时先用默认参考，较长句后切换）"
                      if voice_provider == "audio8_tts"
                      else f"当前档位 {voice_provider} 不做声线克隆")
    return JSONResponse({"ok": True, "target": target,
                         "device_id": capture_device,
                         "chunk_sec": float(body.get("chunk_sec")
                                           or cfg.get("stream.capture_chunk_sec", 3.0)),
                         "voice": want_voice, "voice_device": voice_device,
                         "voice_enabled": bool(want_voice),
                         "mute_on_play": mute_on_play, "interp_note": interp_note,
                         "clone_note": clone_note,
                         # ★分频监听/压减/直采回显（2026-12-21）
                         "monitor_mode": monitor_mode,
                         "split_channel": ({"tts": split_tts_ch,
                                            "asr": split_asr_ch}
                                           if pan_channel else None),
                         "split_selfcheck_pending": bool(
                             monitor_mode == "split" and want_voice
                             and cfg.get("voice.split_selfcheck", True)),
                         "browser_tap": tap_mode,
                         "duck": {"enabled": duck_source != "off",
                                  "source": duck_source, "level": duck_level},
                          "capture_name": capture_name, "voice_name": voice_name,
                          "capture_auto": capture_auto, "voice_auto": voice_auto,
                          "endpoint_mode": ("auto" if (capture_auto and
                                                       (not want_voice or voice_auto))
                                            else "manual"),
                          "auto_mode": auto_mode, "auto_reason": auto_reason,
                         "mode": mode,
                         "dub_mode": dub_mode if want_voice else "",
                         "preset": preset,
                         "tts_provider": voice_provider if want_voice else "",
                        "note": interp_note or "选「声音真正从哪出」的设备（耳机/扬声器都可回环）；"
                                 "WASAPI 独占模式采不到声音，请用共享模式"})


@app.post("/api/capture/stop")
async def api_capture_stop():
    global _capture_task, _capture_obj, _voice_player, _tap_fallback_fn, _capture_ctrl
    _tap_fallback_fn = None
    _capture_ctrl = None
    if _voice_player:
        _voice_player.stop()
        _voice_player = None
    if _capture_task and not _capture_task.done():
        _capture_task.cancel()
        _capture_state["running"] = False
        _capture_obj = None
        return JSONResponse({"ok": True, "stopped": True})
    _capture_obj = None
    return JSONResponse({"ok": True, "stopped": False})


@app.post("/api/capture/voice")
async def api_capture_voice(request: Request):
    """★2026-12-21 运行中切换译音播报（前端「开启译音播报」勾选框）：

    关闭 = 立即停播（切当前声音+清队列）、丢弃待播门控缓冲、不再对后续定稿合成，
           并卸载 GPU TTS 释放显存（ASR 保留，字幕不受影响）；
    开启 = 按启动时的预设重新加载 TTS 引擎与播放器，对后续定稿恢复播报
           （不重播关闭前被截断的句子）。
    """
    body = await _body(request)
    if _capture_ctrl is None or not (_capture_task and not _capture_task.done()):
        return JSONResponse({"ok": False,
                             "error": "没有正在运行的采集任务（先开始实时字幕）"},
                            status_code=409)
    enabled = bool(body.get("enabled", True))
    try:
        res = await _capture_ctrl(enabled)
    except Exception as e:                      # noqa: BLE001
        logger.warning("切换译音播报失败: %s", e)
        return JSONResponse({"ok": False,
                             "error": f"{type(e).__name__}: {e}"}, status_code=500)
    return JSONResponse(res)


@app.post("/api/capture/test")
async def api_capture_test(request: Request):
    """测试某个回环设备：能否打开、什么格式、当前有没有声音。"""
    from orchestrator.capture import probe_device

    body = await _body(request)
    res = await asyncio.to_thread(probe_device, body.get("device_id", ""),
                                  float(body.get("seconds", 0.8)))
    return JSONResponse(res)


@app.get("/api/presets")
async def api_presets():
    """一键预设列表（前端「同传档位」按钮渲染用）。"""
    presets = cfg.get("presets", {}) or {}
    out = []
    if isinstance(presets, dict):
        for pid, p in presets.items():
            if not isinstance(p, dict):
                continue
            out.append({"id": pid,
                        "label": str(p.get("label", pid)),
                        "desc": str(p.get("desc", "")),
                        "voice": bool(p.get("voice", False)),
                        "dub_mode": str(p.get("dub_mode", "")),
                        "tts_provider": str(p.get("tts_provider", ""))})
    return JSONResponse({"ok": True, "presets": out,
                         "active_tts": getattr(engine.tts, "primary", "")
                         if engine.tts else ""})


@app.get("/api/capture/status")
async def api_capture_status():
    lvl = float(getattr(_capture_obj, "level", 0.0) or 0.0)
    vp = _voice_player
    # dub_events 是 deque（不可直接 JSON 化），单独序列化最近 100 条
    st = {k: v for k, v in _capture_state.items() if k != "dub_events"}
    evs = _capture_state.get("dub_events")
    dub_events = [{k: (round(v, 3) if isinstance(v, float) else v)
                   for k, v in dict(ev).items()}
                  for ev in (list(evs)[-1000:] if evs is not None else [])]
    return JSONResponse({**st, "dub_events": dub_events,
                         "level": round(lvl, 3),
                         "device_name": getattr(_capture_obj, "device_name", ""),
                         "record_format": getattr(_capture_obj, "record_format", ""),
                         "last_error": getattr(_capture_obj, "last_error", ""),
                         "dropped": getattr(_capture_obj, "dropped", 0),
                         "muted_chunks": getattr(_capture_obj, "muted_chunks", 0),
                         "backlog_sec": float(getattr(_capture_obj, "backlog_sec", 0.0) or 0.0),
                         "mode": getattr(_capture_obj, "mode_label",
                                         _capture_state.get("mode", "")),
                         # ★分频监听/压减/直采（2026-12-21）：隐藏失败必须可见
                         "monitor_mode": _capture_state.get("monitor_mode", ""),
                         "split": {**(_capture_state.get("split") or {}),
                                   "available": bool(getattr(_capture_obj,
                                                             "split_available", False))},
                         "tap": {"active": bool(getattr(_capture_obj,
                                                        "external_feed", False)),
                                 "fed_blocks": int(getattr(_capture_obj,
                                                           "fed_blocks", 0) or 0),
                                 "lost": bool(getattr(_capture_obj,
                                                      "tap_lost", False))},
                         "duck": _capture_state.get("duck") or {"enabled": False},
                         # ★2026-12-21 运行中播报开关状态
                         "voice_enabled": bool(_capture_state.get("voice_enabled", False)),
                         "voice_provider": _capture_state.get("voice_provider", ""),
                         # scan 模式内部计数（验收/排障可见）
                         "scan": dict(getattr(_capture_obj, "scan_stats", {}) or {}),
                         # 播报真实结果必须可见（验收教训：只数合成文件会把
                         # 「文件生成了但一句没播出去」误判成功）
                         "voice": None if vp is None else {
                             "spoken": int(getattr(vp, "spoken", 0) or 0),
                             "play_dropped": int(getattr(vp, "dropped", 0) or 0),
                             "playing": bool(getattr(vp, "playing", None)),
                             # 播放滞后秒数（滞后治理决策量，验收要看）
                             "queued_sec": float(getattr(vp, "queued_sec", 0.0) or 0.0),
                             "device": getattr(vp, "device_id", "") or "(默认)",
                             "mode": getattr(vp, "mode", ""),
                             "player_alive": bool(vp.status().get("player_alive")),
                             "last_error": getattr(vp, "last_error", "")},
                         "running": bool(_capture_task and not _capture_task.done())})


# ---------------------------------------------------------------- 桌面浮层
_overlay_proc = None
_overlay_started_at = 0.0


@app.post("/api/overlay/start")
async def api_overlay_start(request: Request):
    global _overlay_proc, _overlay_started_at
    body = await _body(request)
    if _overlay_proc is not None and _overlay_proc.poll() is None:
        return JSONResponse({"ok": True, "already": True, "pid": _overlay_proc.pid})
    # 防抖：2s 内重复 start 不再拉起第二个窗口（实测出现过同一次操作拉起两个浮窗）
    if time.time() - _overlay_started_at < 2.0:
        return JSONResponse({"ok": True, "already": True,
                             "hint": "刚刚启动过，忽略重复请求"})
    import subprocess
    import sys as _sys
    script = Path(__file__).resolve().parent.parent / "tools" / "overlay.py"
    if not script.is_file():
        return JSONResponse({"ok": False, "error": f"找不到 {script}"}, status_code=500)
    cmd = [_sys.executable, "-X", "utf8", str(script),
           "--font", str(int(cfg.get("overlay.font", 22))),
           "--opacity", str(float(cfg.get("overlay.opacity", 0.82))),
           "--x-ratio", str(float(cfg.get("overlay.x_ratio", 0.5))),
           "--y-ratio", str(float(cfg.get("overlay.y_ratio", 0.82)))]
    if not cfg.get("overlay.show_source", True):
        cmd.append("--no-source")
    if cfg.get("overlay.unlocked", False):
        cmd.append("--unlocked")
    # 子进程输出必须落盘：否则浮窗崩了只能看到"进程不见了"，没法定位
    log_dir = Path(cfg.get("app.log_dir") or (Path(cfg.get("app.output_dir")).parent / "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    ov_log = open(log_dir / "overlay.log", "a", encoding="utf-8")
    ov_log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd[1:])} ===\n")
    ov_log.flush()
    _overlay_proc = subprocess.Popen(cmd, cwd=str(Path(script).parent.parent),
                                     stdout=ov_log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
    _overlay_started_at = time.time()
    engine.log("info", f"桌面浮层已启动 pid={_overlay_proc.pid}（日志 logs/overlay.log）")
    return JSONResponse({"ok": True, "pid": _overlay_proc.pid})


@app.post("/api/overlay/stop")
async def api_overlay_stop():
    global _overlay_proc
    if _overlay_proc is not None and _overlay_proc.poll() is None:
        _overlay_proc.terminate()
        _overlay_proc = None
        return JSONResponse({"ok": True, "stopped": True})
    _overlay_proc = None
    return JSONResponse({"ok": True, "stopped": False})


@app.get("/api/overlay/status")
async def api_overlay_status():
    running = _overlay_proc is not None and _overlay_proc.poll() is None
    return JSONResponse({"running": running,
                         "pid": _overlay_proc.pid if running else None})


@app.post("/api/overlay/config")
async def api_overlay_config(request: Request):
    """运行中调整浮窗（字号/透明度/位置/是否显示原文/是否解锁拖动）——即时生效。

    与之前不同：**只覆盖本次传入的字段**，其余沿用已保存值；并且持久化到
    config.yaml —— 浮窗拖动/滚轮调字号后位置和字号能跨重启保留。
    """
    body = await _body(request)
    cur = {
        "font": int(cfg.get("overlay.font", 22)),
        "opacity": float(cfg.get("overlay.opacity", 0.82)),
        "x_ratio": float(cfg.get("overlay.x_ratio", 0.5)),
        "y_ratio": float(cfg.get("overlay.y_ratio", 0.82)),
        "show_source": bool(cfg.get("overlay.show_source", True)),
        "unlocked": bool(cfg.get("overlay.unlocked", False)),
    }
    for k in list(cur):
        if k in body and body[k] is not None:
            cur[k] = body[k]
    cur["font"] = max(10, min(72, int(cur["font"])))
    cur["opacity"] = max(0.2, min(1.0, float(cur["opacity"])))
    cur["x_ratio"] = max(0.0, min(1.0, float(cur["x_ratio"])))
    cur["y_ratio"] = max(0.05, min(0.95, float(cur["y_ratio"])))
    cur["show_source"] = bool(cur["show_source"])
    cur["unlocked"] = bool(cur["unlocked"])
    for k, v in cur.items():
        cfg.set(f"overlay.{k}", v)
    try:
        cfg.save()
    except Exception:                             # noqa: BLE001
        pass
    cfg_ev = {"type": "overlay_cfg", **cur}
    engine._emit(cfg_ev)
    if _overlay_proc is None or _overlay_proc.poll() is not None:
        return JSONResponse({"ok": True, "applied": False,
                             "config": cfg_ev,
                             "note": "浮窗未启动，已记录参数"})
    return JSONResponse({"ok": True, "applied": True, "config": cfg_ev})


# ---------------------------------------------------------------- WebSocket
@app.websocket("/ws")
async def ws_monitor(ws: WebSocket):
    await ws.accept()
    q = engine.subscribe()
    hz = float(cfg.get("workbench.monitor_hz", 2))
    interval = max(0.2, 1.0 / hz)
    try:
        last_push = 0.0
        while True:
            # 1) 事件优先（低延迟）
            try:
                ev = q.get_nowait()
                await ws.send_text(json.dumps({"type": "event", **ev},
                                              ensure_ascii=False))
            except asyncio.QueueEmpty:
                pass
            # 2) 资源快照：读后台采样器的缓存，绝不在这里同步调 nvidia-smi
            now = time.time()
            if now - last_push >= interval:
                last_push = now
                snap = engine.monitor.last
                if not snap:
                    continue
                gpus = snap.get("gpu", {}).get("gpus") or []
                payload = {
                    "type": "monitor",
                    "ts": snap["ts"],
                    "gpu": gpus[0] if gpus else {},
                    "gpu_processes": snap.get("gpu", {}).get("processes", []),
                    "peak_gpu_mib": snap["peak_gpu_mib"],
                    "sys": snap.get("sys", {}),
                    "resident_models": snap.get("resident_models", []),
                    "task": engine.task,
                    "metrics": engine.metrics(),
                    "tts": engine.tts.capabilities() if engine.tts else {},
                    "tts_chain": engine.tts.provider_names() if engine.tts else [],
                    "asr": {"provider": engine.asr.name if engine.asr else "",
                            "loaded": engine.asr_loaded},
                    "status": engine.status,
                    "restart_required": cfg.restart_required,
                }
                await ws.send_text(json.dumps(payload, ensure_ascii=False))
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        pass
    except Exception as e:                        # noqa: BLE001
        logger.info("WS 关闭: %s", e)
    finally:
        engine.unsubscribe(q)


@app.websocket("/ws/capture_in")
async def ws_capture_in(ws: WebSocket):
    """★浏览器直采上行（B1 页内视频压减，2026-12-21）。

    协议：首帧文本 JSON `{"type":"hello","sample_rate":48000,"channels":1}`
    → 服务端回 `{"type":"ready"}`；其后二进制帧 = Float32LE 单声道 PCM
    （建议 ~100ms/帧），注入当前 external_feed 采集（feed_external）。
    断开 → `_tap_fallback_fn`（回退回环 + 防自激策略），采集会话不中断。
    """
    await ws.accept()
    sr = 48000
    warned = False
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                cap_obj = _capture_obj
                if cap_obj is None or not getattr(cap_obj, "external_feed", False):
                    if not warned:
                        warned = True
                        await ws.send_text(json.dumps(
                            {"type": "error",
                             "error": "当前采集不在浏览器直采模式，帧被忽略"},
                            ensure_ascii=False))
                    continue
                warned = False
                try:
                    import numpy as np
                    pcm = np.frombuffer(data, dtype="<f4")
                    cap_obj.feed_external(pcm, sr)
                except Exception as e:            # noqa: BLE001
                    logger.warning("capture_in 帧处理失败: %s", e)
                continue
            txt = msg.get("text")
            if txt:
                try:
                    ctrl = json.loads(txt)
                except Exception:                 # noqa: BLE001
                    continue
                if ctrl.get("type") == "hello":
                    try:
                        sr = int(ctrl.get("sample_rate") or 48000)
                    except (TypeError, ValueError):
                        sr = 48000
                    await ws.send_text(json.dumps({"type": "ready",
                                                   "sample_rate": sr}))
    except WebSocketDisconnect:
        pass
    except Exception as e:                        # noqa: BLE001
        logger.info("capture_in WS 关闭: %s", e)
    finally:
        # 直采断流 → 回环兜底（仅当采集仍在跑且仍是直采模式；幂等）
        try:
            if _tap_fallback_fn is not None:
                _tap_fallback_fn("浏览器直采 WS 断开")
        except Exception as e:                    # noqa: BLE001
            logger.warning("直采回退失败: %s", e)


# ---------------------------------------------------------------- 静态
out_dir = Path(cfg.get("app.output_dir"))
out_dir.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(out_dir)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC / "index.html"))


def main() -> None:
    import uvicorn
    host = cfg.get("workbench.host", "127.0.0.1")
    port = int(cfg.get("workbench.port", 8770))
    print(f"工作台: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
