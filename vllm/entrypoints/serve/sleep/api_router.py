# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response

import vllm.envs as envs
from vllm.engine.protocol import EngineClient
from vllm.logger import init_logger

logger = init_logger(__name__)


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


router = APIRouter()


@router.post("/sleep")
async def sleep(raw_request: Request):
    # get POST params
    level = raw_request.query_params.get("level", "1")
    mode = raw_request.query_params.get("mode", "abort")
    await engine_client(raw_request).sleep(int(level), mode)
    # FIXME: in v0 with frontend multiprocessing, the sleep command
    # is sent but does not finish yet when we return a response.
    return Response(status_code=200)


@router.post("/wake_up")
async def wake_up(raw_request: Request):
    tags = raw_request.query_params.getlist("tags")
    if tags == []:
        # set to None to wake up all tags if no tags are provided
        tags = None

    # Parse JSON body for level-3 wake-up params
    wake_up_kwargs: dict = {}
    content_type = raw_request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await raw_request.json()
        for key in (
            "model",
            "max_model_len",
            "gpu_memory_utilization",
            "dtype",
            "trust_remote_code",
            "served_model_name",
            "quantization",
        ):
            if key in body:
                wake_up_kwargs[key] = body[key]

    logger.info("wake up the engine with tags: %s, kwargs: %s", tags, wake_up_kwargs)
    await engine_client(raw_request).wake_up(tags, **wake_up_kwargs)

    # After a level-3 wake-up, update the served model list so that
    # /v1/models reflects the new model.
    if "model" in wake_up_kwargs:
        state = raw_request.app.state
        if hasattr(state, "openai_serving_models"):
            from vllm.entrypoints.openai.models.protocol import BaseModelPath

            new_model = wake_up_kwargs["model"]
            served_names = wake_up_kwargs.get("served_model_name") or [new_model]
            if isinstance(served_names, str):
                served_names = [served_names]
            state.openai_serving_models.base_model_paths = [
                BaseModelPath(name=name, model_path=new_model)
                for name in served_names
            ]

    # FIXME: in v0 with frontend multiprocessing, the wake-up command
    # is sent but does not finish yet when we return a response.
    return Response(status_code=200)


@router.get("/is_sleeping")
async def is_sleeping(raw_request: Request):
    logger.info("check whether the engine is sleeping")
    is_sleeping = await engine_client(raw_request).is_sleeping()
    return JSONResponse(content={"is_sleeping": is_sleeping})


def attach_router(app: FastAPI):
    if not envs.VLLM_SERVER_DEV_MODE:
        return

    app.include_router(router)
