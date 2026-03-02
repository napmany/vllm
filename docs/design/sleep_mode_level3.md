# Sleep Mode Level 3: Hot-Swap Model Switching

## 1. Overview & Motivation

### Current Sleep Levels

vLLM's sleep mode allows the server to release GPU resources when idle and reclaim them on demand. Today there are three levels:

| Level | Behavior | Wake-up Capability |
|-------|----------|--------------------|
| **0** | Pause scheduling only. No GPU memory changes. | Resume same model instantly. |
| **1** | Offload weights to CPU, discard KV cache. | Restore same model (weights from CPU). |
| **2** | Discard all GPU memory (weights + KV cache). Save buffers to CPU. | Reload same model from disk (`reload_weights`). Enables RLHF weight-update workflows. |

### The Problem

Switching to a **completely different model** today requires:

1. Stop the vLLM server process.
2. Start a new server process with the new model.
3. Wait for CUDA context creation, NCCL initialization, model loading, KV cache profiling, and CUDA graph capture.

Steps 1-3 take tens of seconds to minutes, during which the endpoint is unavailable. For use cases like multi-tenant GPU sharing, A/B model testing, or dynamic model routing, this downtime is unacceptable.

### Proposed Solution: Level 3

**Sleep Level 3** discards everything except the CUDA infrastructure (CUDA context, NCCL communicators, ZMQ sockets, process tree). On wake-up, the server loads a **completely different model**, rebuilds the scheduler and KV cache, and resumes serving — all without restarting the process.

| Level | What is Preserved | What is Discarded | Wake-up Target |
|-------|-------------------|-------------------|----------------|
| **3** | CUDA context, NCCL groups, process tree, ZMQ IPC, HTTP server | Weights, KV cache, buffers, CUDA graphs, scheduler state, tokenizer, front-end caches | Any compatible model |

### Goals

- **Hot-swap models** via a single API call (`POST /wake_up` with a `model` parameter).
- **Preserve expensive infrastructure**: CUDA context (~2s), NCCL init (~5s on multi-GPU), process spawn.
- **Support reconfiguration**: the new model may have different `max_model_len`, `dtype`, `gpu_memory_utilization`, `quantization`, and `served_model_name`.
- **Work for both online (API server) and offline (`LLM` class) usage**.

### Non-Goals (v1)

- Switching between different parallelism strategies (e.g. TP=2 to TP=4).
- Changing the number of GPUs or worker processes.
- Switching between fundamentally different model runner types (e.g. `generate` to `pooling`).
- Preserving in-flight requests across the model switch.

---

## 2. User-Facing API

### 2.1 HTTP API (Online Serving)

#### Sleep

```http
POST /sleep?level=3
```

Identical to existing sleep levels. Level 3 discards all GPU state including CUDA graphs and does NOT save buffers to CPU (unlike Level 2 which saves `named_buffers()`).

#### Wake Up

```http
POST /wake_up
Content-Type: application/json

{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.90,
    "dtype": "auto",
    "trust_remote_code": false,
    "served_model_name": "llama-8b",
    "quantization": null
}
```

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `model` | `str` | **Yes** (at level 3) | — | HuggingFace model name or local path. |
| `max_model_len` | `int \| null` | No | From new model's config | Maximum sequence length. |
| `gpu_memory_utilization` | `float \| null` | No | Original server value | Fraction of GPU memory for the engine. |
| `dtype` | `str \| null` | No | `"auto"` | Model dtype (`auto`, `float16`, `bfloat16`, `float32`). |
| `trust_remote_code` | `bool \| null` | No | Original server value | Whether to trust remote code in HF repos. |
| `served_model_name` | `str \| list[str] \| null` | No | Value of `model` | Name(s) exposed via `/v1/models`. |
| `quantization` | `str \| null` | No | `null` | Quantization method (e.g. `"awq"`, `"gptq"`, `"fp8"`). |

If the engine is NOT at sleep level 3, the existing `wake_up` behavior is preserved (no JSON body required, `tags` query param still works). The JSON body is only processed when the engine was put to sleep at level 3.

#### Is Sleeping

```http
GET /is_sleeping
```

Returns `{"is_sleeping": true}` while at any sleep level.

### 2.2 Python API (Offline `LLM` Class)

```python
from vllm import LLM, SamplingParams

# Initial model
llm = LLM("facebook/opt-125m", enable_sleep_mode=True)
output1 = llm.generate("Hello", SamplingParams(max_tokens=10))

# Put to deep sleep level 3
llm.sleep(level=3)

# Wake up with a completely different model
llm.wake_up(model="meta-llama/Llama-3.1-8B-Instruct",
            max_model_len=4096,
            dtype="bfloat16")

output2 = llm.generate("Hello", SamplingParams(max_tokens=10))
```

**Updated signatures:**

```python
class LLM:
    def sleep(self, level: int = 1) -> None: ...

    def wake_up(
        self,
        tags: list[str] | None = None,
        *,
        # Level 3 parameters (ignored for levels 0-2)
        model: str | None = None,
        max_model_len: int | None = None,
        gpu_memory_utilization: float | None = None,
        dtype: str | None = None,
        trust_remote_code: bool | None = None,
        served_model_name: str | list[str] | None = None,
        quantization: str | None = None,
    ) -> None: ...
```

### 2.3 `EngineClient` Protocol Extension

```python
class EngineClient(ABC):
    @abstractmethod
    async def sleep(self, level: int = 1) -> None: ...

    @abstractmethod
    async def wake_up(
        self,
        tags: list[str] | None = None,
        *,
        model: str | None = None,
        max_model_len: int | None = None,
        gpu_memory_utilization: float | None = None,
        dtype: str | None = None,
        trust_remote_code: bool | None = None,
        served_model_name: str | list[str] | None = None,
        quantization: str | None = None,
    ) -> None: ...
```

---

## 3. Architecture: What is Preserved vs. Rebuilt

### 3.1 Preserved (Across Model Switches)

These are the "expensive" resources that take seconds to create and are model-independent:

| Resource | Location | Why Preserved |
|----------|----------|---------------|
| CUDA context | Per-GPU | ~2s to create. Shared across all models. |
| NCCL communicators | `vllm/distributed/` | ~5s on multi-GPU. Topology-dependent, not model-dependent. |
| Worker processes | `vllm/v1/executor/` | Process spawn + CUDA init is expensive. |
| ZMQ sockets (IPC) | `vllm/v1/engine/core_client.py` | Inter-process communication channels. |
| HTTP server (FastAPI) | `vllm/entrypoints/openai/api_server.py` | Listening socket, middleware, routing. |
| `CuMemAllocator` singleton | `vllm/device_allocator/cumem.py` | The allocator itself survives; only its tracked allocations are released. |

### 3.2 Discarded on `sleep(level=3)`

| Resource | Location | Why Discarded |
|----------|----------|---------------|
| Model weights | GPU (via `CuMemAllocator` pool) | Different architecture = different weights. |
| KV cache blocks | GPU (via `CuMemAllocator` pool, tag `"kv_cache"`) | Different head dim, num layers, etc. |
| Model buffers | GPU | Not saved to CPU (unlike level 2). |
| CUDA graphs | `torch.cuda.CUDAGraph` objects | Captured for old model's batch shapes. |
| Compiled model | `torch.compile` artifacts | Architecture-specific. |

### 3.3 Rebuilt on `wake_up` (Level 3)

| Component | Location | Rebuild Action |
|-----------|----------|----------------|
| `VllmConfig` | `vllm/config/` | Create new `ModelConfig` + `CacheConfig`, compose into `VllmConfig`. |
| `ModelRunner` | `vllm/v1/worker/gpu_model_runner.py` | Reconstruct with new config, load new model weights. |
| KV cache | `vllm/v1/engine/core.py` → `_initialize_kv_caches` | Re-profile memory, allocate new blocks. |
| Scheduler | `vllm/v1/core/sched/scheduler.py` | New instance with new `KVCacheConfig`. |
| CUDA graphs | `gpu_model_runner.py` | Re-capture for new model. |
| Tokenizer | `vllm/renderers/` | Load tokenizer for new model. |
| Front-end state | `async_llm.py`, `llm_engine.py` | Rebuild `InputProcessor`, `OutputProcessor`, `renderer`. |
| OpenAI model list | `vllm/entrypoints/openai/models/serving.py` | Update `base_model_paths`. |

---

## 4. Implementation Guide

This section describes the changes needed in each layer, from top (API) to bottom (GPU worker).

### 4.1 Data Model: `WakeUpParams`

**File: `vllm/v1/engine/__init__.py`** (new dataclass)

```python
@dataclass
class WakeUpParams:
    """Parameters for waking up with a new model (level 3)."""
    model: str
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    dtype: str | None = None
    trust_remote_code: bool | None = None
    served_model_name: str | list[str] | None = None
    quantization: str | None = None
```

This dataclass is serialized over ZMQ (multiprocess mode) and threaded through every layer.

### 4.2 REST API Layer

**File: `vllm/entrypoints/serve/sleep/api_router.py`**

Changes to the `/sleep` endpoint: none (level is already a parameter).

Changes to the `/wake_up` endpoint:

```python
@router.post("/wake_up")
async def wake_up(raw_request: Request):
    tags = raw_request.query_params.getlist("tags")
    if tags == []:
        tags = None

    # Parse JSON body for level-3 wake-up params
    model = None
    wake_up_kwargs = {}
    content_type = raw_request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await raw_request.json()
        model = body.get("model")
        for key in ("max_model_len", "gpu_memory_utilization", "dtype",
                     "trust_remote_code", "served_model_name", "quantization"):
            if key in body:
                wake_up_kwargs[key] = body[key]

    await engine_client(raw_request).wake_up(
        tags, model=model, **wake_up_kwargs
    )
    return Response(status_code=200)
```

### 4.3 `EngineClient` Protocol

**File: `vllm/engine/protocol.py`**

Update the abstract `wake_up` signature to accept the new keyword arguments:

```python
@abstractmethod
async def wake_up(
    self,
    tags: list[str] | None = None,
    *,
    model: str | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    dtype: str | None = None,
    trust_remote_code: bool | None = None,
    served_model_name: str | list[str] | None = None,
    quantization: str | None = None,
) -> None:
    """Wake up the engine. For level 3, provide model parameters."""
    ...
```

### 4.4 Offline `LLM` API

**File: `vllm/entrypoints/llm.py`**

```python
def wake_up(
    self,
    tags: list[str] | None = None,
    *,
    model: str | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    dtype: str | None = None,
    trust_remote_code: bool | None = None,
    served_model_name: str | list[str] | None = None,
    quantization: str | None = None,
) -> None:
    wake_up_params = None
    if model is not None:
        wake_up_params = WakeUpParams(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            served_model_name=served_model_name,
            quantization=quantization,
        )
    self.llm_engine.wake_up(tags, wake_up_params=wake_up_params)

    if wake_up_params is not None:
        # Refresh front-end state after model switch
        self._refresh_after_model_switch()
```

After a level-3 wake-up, the `LLM` object must refresh its cached references:

```python
def _refresh_after_model_switch(self):
    """Refresh front-end caches after a level-3 model switch."""
    self.model_config = self.llm_engine.model_config
    self.renderer = self.llm_engine.renderer
    self.io_processor = self.llm_engine.io_processor
    self.input_processor = self.llm_engine.input_processor
    self._cached_repr = None  # Invalidate cached __repr__
```

### 4.5 `AsyncLLM` (Async Engine)

**File: `vllm/v1/engine/async_llm.py`**

```python
async def wake_up(
    self,
    tags: list[str] | None = None,
    *,
    model: str | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    dtype: str | None = None,
    trust_remote_code: bool | None = None,
    served_model_name: str | list[str] | None = None,
    quantization: str | None = None,
) -> None:
    wake_up_params = None
    if model is not None:
        wake_up_params = WakeUpParams(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            served_model_name=served_model_name,
            quantization=quantization,
        )

    await self.engine_core.wake_up_async(tags, wake_up_params=wake_up_params)

    if wake_up_params is not None:
        # Rebuild front-end state (tokenizer, renderer, etc.)
        await self._rebuild_frontend(wake_up_params)

    if self.logger_manager is not None:
        self.logger_manager.record_sleep_state(0, 0)
```

The `_rebuild_frontend` method reloads the tokenizer, recreates the renderer and processors:

```python
async def _rebuild_frontend(self, params: WakeUpParams):
    """Rebuild front-end components after model switch."""
    # The engine core has already updated vllm_config
    self.model_config = self.vllm_config.model_config
    self.renderer = renderer_from_config(self.vllm_config)
    self.io_processor = get_io_processor(
        self.vllm_config, self.model_config.io_processor_plugin
    )
    self.input_processor = InputProcessor(self.vllm_config, self.renderer)
    self.output_processor = OutputProcessor(
        self.renderer.tokenizer,
        log_stats=self.log_stats,
        ...
    )
```

### 4.6 `EngineCoreClient` (IPC Layer)

**File: `vllm/v1/engine/core_client.py`**

For `InprocClient`:

```python
def wake_up(self, tags=None, wake_up_params=None):
    self.engine_core.wake_up(tags, wake_up_params=wake_up_params)
```

For `SyncMPClient` / `AsyncMPClient`:

```python
def wake_up(self, tags=None, wake_up_params=None):
    self.call_utility("wake_up", tags, wake_up_params)

async def wake_up_async(self, tags=None, wake_up_params=None):
    await self.call_utility_async("wake_up", tags, wake_up_params)
```

`WakeUpParams` must be registered with the `MsgpackEncoder`/`MsgpackDecoder` for ZMQ serialization.

### 4.7 `EngineCore` (Orchestration)

**File: `vllm/v1/engine/core.py`**

This is the heart of the level-3 implementation. The `EngineCore` must:

1. Validate the request.
2. Build a new `VllmConfig`.
3. Rebuild the model on the existing executor.
4. Re-profile memory and reinitialize KV caches.
5. Rebuild the scheduler.

```python
def sleep(self, level: int = 1):
    if level == 0:
        self.pause_scheduler()
    elif level == 3:
        # Level 3: discard everything, including buffers and CUDA graphs
        self.model_executor.sleep(level)
        self._sleep_level = 3
    else:
        self.model_executor.sleep(level)
        self._sleep_level = level

def wake_up(self, tags=None, wake_up_params=None):
    if wake_up_params is not None and self._sleep_level == 3:
        self._wake_up_level3(wake_up_params)
        return

    # Existing logic for levels 0-2
    if tags is not None and "scheduling" in tags:
        self.resume_scheduler()
        remaining_tags = [t for t in tags if t != "scheduling"]
        if remaining_tags:
            self.model_executor.wake_up(remaining_tags)
    else:
        self.resume_scheduler()
        self.model_executor.wake_up(tags)

def _wake_up_level3(self, params: WakeUpParams):
    """Full model switch: rebuild config, model, KV cache, scheduler."""

    # 1. Build new VllmConfig
    new_vllm_config = self._build_new_config(params)

    # 2. Update stored config
    self.vllm_config = new_vllm_config

    # 3. Rebuild model on workers (wake up memory, load new model)
    self.model_executor.wake_up_level3(new_vllm_config)

    # 4. Re-profile memory and initialize KV caches
    num_gpu_blocks, num_cpu_blocks, kv_cache_config = (
        self._initialize_kv_caches(new_vllm_config)
    )
    new_vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks
    new_vllm_config.cache_config.num_cpu_blocks = num_cpu_blocks
    self.collective_rpc("initialize_cache",
                        args=(num_gpu_blocks, num_cpu_blocks))

    # 5. Rebuild scheduler
    Scheduler = new_vllm_config.scheduler_config.get_scheduler_cls()
    scheduler_block_size = (
        new_vllm_config.cache_config.block_size
        * new_vllm_config.parallel_config.decode_context_parallel_size
        * new_vllm_config.parallel_config.prefill_context_parallel_size
    )
    self.scheduler = Scheduler(
        vllm_config=new_vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=self.structured_output_manager,
        include_finished_set=...,
        log_stats=self.log_stats,
        block_size=scheduler_block_size,
    )

    # 6. Reset prefix caching
    if new_vllm_config.cache_config.enable_prefix_caching:
        caching_hash_fn = get_hash_fn_by_name(
            new_vllm_config.cache_config.prefix_caching_hash_algo
        )
        init_none_hash(caching_hash_fn)
        self.request_block_hasher = get_request_block_hasher(
            scheduler_block_size, caching_hash_fn
        )

    # 7. Reset multimodal cache
    self.mm_receiver_cache = (
        self.mm_registry.engine_receiver_cache_from_config(new_vllm_config)
    )

    # 8. Rebuild structured output manager
    self.structured_output_manager = StructuredOutputManager(new_vllm_config)

    self._sleep_level = 0
```

#### Config Construction

```python
def _build_new_config(self, params: WakeUpParams) -> VllmConfig:
    """Build a new VllmConfig from wake-up parameters,
    inheriting unchanged settings from the current config."""
    old = self.vllm_config

    new_model_config = ModelConfig(
        model=params.model,
        dtype=params.dtype or old.model_config.dtype,
        max_model_len=params.max_model_len,  # None → auto-detect
        trust_remote_code=(
            params.trust_remote_code
            if params.trust_remote_code is not None
            else old.model_config.trust_remote_code
        ),
        served_model_name=params.served_model_name,
        quantization=params.quantization,
        enable_sleep_mode=True,
        # Inherit from original config
        tokenizer_mode=old.model_config.tokenizer_mode,
        seed=old.model_config.seed,
    )

    new_cache_config = replace(
        old.cache_config,
        gpu_memory_utilization=(
            params.gpu_memory_utilization
            or old.cache_config.gpu_memory_utilization
        ),
        # Reset block counts — will be re-profiled
        num_gpu_blocks=None,
        num_cpu_blocks=None,
    )

    return replace(
        old,
        model_config=new_model_config,
        cache_config=new_cache_config,
    )
```

### 4.8 Executor

**File: `vllm/v1/executor/abstract.py`**

Add a new method for level-3 wake-up:

```python
def sleep(self, level: int = 1):
    if self.is_sleeping:
        logger.warning("Executor is already sleeping.")
        return
    time_before = time.perf_counter()
    self.collective_rpc("sleep", kwargs=dict(level=level))
    self.sleeping_tags = {"weights", "kv_cache"}
    self.is_sleeping = True
    self._sleep_level = level
    logger.info("Fell asleep (level %d) in %.3fs.",
                level, time.perf_counter() - time_before)

def wake_up_level3(self, new_vllm_config: VllmConfig):
    """Level 3 wake-up: reconfigure workers with new model."""
    assert self.is_sleeping and self._sleep_level == 3

    time_before = time.perf_counter()

    # 1. Wake up GPU memory (allocate empty pages)
    self.collective_rpc("wake_up", kwargs=dict(tags=None))

    # 2. Update worker configs
    self.collective_rpc("update_vllm_config",
                        kwargs=dict(vllm_config=new_vllm_config))

    # 3. Reload model (new architecture + weights)
    self.collective_rpc("load_model_level3")

    # Update executor's own config references
    self.vllm_config = new_vllm_config
    self.model_config = new_vllm_config.model_config
    self.cache_config = new_vllm_config.cache_config

    self.sleeping_tags.clear()
    self.is_sleeping = False
    self._sleep_level = 0

    logger.info("Level 3 wake-up completed in %.3fs.",
                time.perf_counter() - time_before)
```

### 4.9 GPU Worker

**File: `vllm/v1/worker/gpu_worker.py`**

#### Sleep Level 3

```python
def sleep(self, level: int = 1) -> None:
    from vllm.device_allocator.cumem import CuMemAllocator

    free_bytes_before = torch.cuda.mem_get_info()[0]

    if level == 2:
        # Save buffers to CPU (existing behavior)
        model = self.model_runner.model
        self._sleep_saved_buffers = {
            name: buffer.cpu().clone()
            for name, buffer in model.named_buffers()
        }
    # Level 3: do NOT save buffers (model is being replaced)

    allocator = CuMemAllocator.get_instance()
    if level == 1:
        allocator.sleep(offload_tags=("weights",))
    else:
        # Level 2 and 3: discard everything
        allocator.sleep(offload_tags=tuple())

    free_bytes_after, total = torch.cuda.mem_get_info()
    freed = free_bytes_after - free_bytes_before
    logger.info("Sleep level %d freed %s GiB.", level, format_gib(freed))
```

#### Level 3 Model Reload

```python
def update_vllm_config(self, vllm_config: VllmConfig) -> None:
    """Update config references for level-3 model switch."""
    self.vllm_config = vllm_config
    self.model_config = vllm_config.model_config
    self.cache_config = vllm_config.cache_config
    self.load_config = vllm_config.load_config

def load_model_level3(self) -> None:
    """Destroy old ModelRunner and create a new one for a different model."""
    # 1. Destroy old model runner (releases Python references)
    del self.model_runner
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Create new model runner with updated config
    self.model_runner = self._create_model_runner()

    # 3. Load model weights into CuMemAllocator pool
    with (
        self._maybe_get_memory_pool_context(tag="weights"),
        set_current_vllm_config(self.vllm_config),
    ):
        self.model_runner.load_model()
```

### 4.10 `CuMemAllocator`

**File: `vllm/device_allocator/cumem.py`**

No changes needed. Level 3 calls `allocator.sleep(offload_tags=tuple())` which discards all tracked allocations. On wake-up, `allocator.wake_up(tags=None)` reallocates empty GPU pages for all tracked pointers. The new model's `load_model()` will allocate into the pool via `use_memory_pool(tag="weights")`.

---

## 5. Control Flow

### 5.1 Level 3 Sleep Request Trace

```
User: POST /sleep?level=3
  │
  ├─▷ api_router.sleep()
  │     └─▷ engine_client.sleep(level=3)
  │           └─▷ AsyncLLM.sleep(level=3)
  │                 ├─▷ reset_prefix_cache()
  │                 └─▷ engine_core.sleep_async(level=3)
  │                       └─▷ [ZMQ] EngineCore.sleep(level=3)
  │                             └─▷ executor.sleep(level=3)
  │                                   └─▷ [collective_rpc] worker.sleep(level=3)
  │                                         ├─ CuMemAllocator.sleep(offload_tags=())
  │                                         │   ├─ unmap_and_release all allocations
  │                                         │   ├─ gc.collect()
  │                                         │   └─ torch.cuda.empty_cache()
  │                                         └─ (buffers NOT saved to CPU)
  │
  └─ Response: 200 OK
```

### 5.2 Level 3 Wake-Up Request Trace

```
User: POST /wake_up  {"model": "new-model", ...}
  │
  ├─▷ api_router.wake_up()
  │     └─▷ engine_client.wake_up(model="new-model", ...)
  │           └─▷ AsyncLLM.wake_up(model="new-model", ...)
  │                 ├─▷ engine_core.wake_up_async(wake_up_params=WakeUpParams(...))
  │                 │     └─▷ [ZMQ] EngineCore._wake_up_level3(params)
  │                 │           │
  │                 │           ├─ 1. _build_new_config(params) → new_vllm_config
  │                 │           │
  │                 │           ├─ 2. executor.wake_up_level3(new_vllm_config)
  │                 │           │     ├─ [collective_rpc] worker.wake_up(tags=None)
  │                 │           │     │     └─ CuMemAllocator.wake_up() → allocate empty pages
  │                 │           │     ├─ [collective_rpc] worker.update_vllm_config(new_config)
  │                 │           │     └─ [collective_rpc] worker.load_model_level3()
  │                 │           │           ├─ del old model_runner
  │                 │           │           ├─ create new ModelRunner
  │                 │           │           └─ load_model() (weights from HF/disk)
  │                 │           │
  │                 │           ├─ 3. _initialize_kv_caches(new_vllm_config)
  │                 │           │     ├─ get_kv_cache_specs()
  │                 │           │     ├─ determine_available_memory()
  │                 │           │     └─ get_kv_cache_configs()
  │                 │           │
  │                 │           ├─ 4. [collective_rpc] initialize_cache(blocks)
  │                 │           │
  │                 │           ├─ 5. Rebuild Scheduler
  │                 │           │
  │                 │           └─ 6. Rebuild structured output manager, prefix cache
  │                 │
  │                 └─▷ _rebuild_frontend(params)
  │                       ├─ Reload tokenizer
  │                       ├─ Rebuild renderer
  │                       ├─ Rebuild InputProcessor
  │                       └─ Rebuild OutputProcessor
  │
  └─ Response: 200 OK
```

### 5.3 Offline Python Flow

```python
llm.sleep(level=3)
  └─▷ llm_engine.sleep(level=3)
        └─▷ engine_core.sleep(level=3)  # InprocClient, direct call
              └─▷ executor.sleep(level=3)
                    └─▷ worker.sleep(level=3)

llm.wake_up(model="new-model", max_model_len=4096)
  └─▷ llm_engine.wake_up(wake_up_params=WakeUpParams(...))
        └─▷ engine_core.wake_up(wake_up_params=...)
              └─▷ EngineCore._wake_up_level3(params)
                    # ... same as above
  └─▷ llm._refresh_after_model_switch()
        ├─ Refresh model_config
        ├─ Refresh renderer
        └─ Refresh input_processor
```

---

## 6. Config Management

### 6.1 Config Inheritance Rules

When building a new `VllmConfig` for the replacement model, parameters fall into three categories:

**Category A: User-specified in wake-up call** — always used.
- `model`, `max_model_len`, `gpu_memory_utilization`, `dtype`, `served_model_name`, `quantization`

**Category B: Inherited from original server config** — used when not specified in wake-up.
- `trust_remote_code`, `tokenizer_mode`, `seed`, `gpu_memory_utilization`
- All of `ParallelConfig` (TP, PP, DP sizes)
- All of `SchedulerConfig` (max_num_seqs, max_num_batched_tokens, etc.)
- All of `DeviceConfig`
- All of `ObservabilityConfig`

**Category C: Auto-derived from new model** — always recomputed.
- `hf_config` (downloaded from HuggingFace for the new model)
- `max_model_len` (if not specified, derived from new model's config)
- `num_gpu_blocks` / `num_cpu_blocks` (re-profiled)

### 6.2 Config Validation

The new `VllmConfig.__post_init__()` runs full validation:

- Model architecture compatibility with current parallelism settings.
- Quantization method supported on current hardware.
- `max_model_len` fits within profiled KV cache budget.

If validation fails, the engine remains in sleep level 3 and returns an error. The caller can retry with different parameters.

### 6.3 Config Propagation

After the engine core builds the new config:

1. **Workers** receive it via `collective_rpc("update_vllm_config", ...)`.
2. **Engine core** updates `self.vllm_config`.
3. **LLMEngine/AsyncLLM** updates `self.vllm_config` and `self.model_config`.
4. **API server** reads from `engine_client.vllm_config` (always up-to-date reference).

---

## 7. Front-End State Rebuild

After the engine core completes level-3 wake-up, the front-end layers must also be updated.

### 7.1 What Must Be Rebuilt

| Component | Why | Where |
|-----------|-----|-------|
| Tokenizer | Different model = different tokenizer | `renderer_from_config()` |
| Renderer | Tokenizer + chat template change | `renderer_from_config()` |
| `InputProcessor` | Depends on model config + tokenizer | `InputProcessor(vllm_config, renderer)` |
| `OutputProcessor` | Depends on tokenizer | `OutputProcessor(tokenizer, ...)` |
| `IOProcessor` | Model-specific I/O plugin | `get_io_processor(vllm_config, ...)` |
| `OpenAIServingModels` | Model name list changes | Update `base_model_paths` |
| Multimodal registry cache | Model-specific MM config | `mm_registry.engine_receiver_cache_from_config()` |
| Structured output manager | Grammar/JSON schema config | `StructuredOutputManager(vllm_config)` |

### 7.2 `OpenAIServingModels` Update

**File: `vllm/entrypoints/openai/models/serving.py`**

The API server stores `base_model_paths` as a list of `BaseModelPath(name, model_path)`. After a level-3 switch, the server-level code must call:

```python
# In the wake_up handler or a callback
new_model_name = params.served_model_name or [params.model]
if isinstance(new_model_name, str):
    new_model_name = [new_model_name]
state.openai_serving_models.base_model_paths = [
    BaseModelPath(name=name, model_path=params.model)
    for name in new_model_name
]
```

This ensures `/v1/models` returns the new model name and the chat completion endpoint accepts the new model name.

### 7.3 `app.state` Update (API Server)

**File: `vllm/entrypoints/openai/api_server.py`**

After wake-up, update `state.vllm_config` so middleware and other components see the new config:

```python
state.vllm_config = engine_client.vllm_config
```

---

## 8. Error Handling

### 8.1 Error Categories

| Error | When | Recovery |
|-------|------|----------|
| **Model not found** | HF download fails, path doesn't exist | Stay in sleep level 3. Return 404. User retries. |
| **OOM during load** | New model too large for GPU(s) | Stay in sleep level 3. Free partial allocations. Return 507. |
| **Config validation failure** | Incompatible TP size, unsupported quantization | Stay in sleep level 3. Return 400 with details. |
| **Timeout** | Model download or loading takes too long | Configurable timeout. Stay in sleep level 3. Return 504. |
| **Worker crash** | Segfault in CUDA kernel during load | Worker process restart (if using MP executor). Engine unhealthy. |

### 8.2 Atomicity

Level-3 wake-up is **not atomic**. If it fails mid-way:

- The engine remains in a sleeping state (`is_sleeping = True`).
- GPU memory that was partially allocated is released.
- The caller can retry with different parameters or fall back to a server restart.

A future improvement could add rollback support (re-sleep on failure), but for v1 the "stay sleeping, let caller retry" approach is simpler and sufficient.

### 8.3 Request Draining

Before `sleep(level=3)` is called, the caller **must** ensure no requests are in flight. The implementation should:

1. Check `scheduler.has_running_requests()` and reject the sleep call if true.
2. Alternatively, automatically call `pause_generation(mode="abort")` before sleeping.

```python
def sleep(self, level: int = 1):
    if level >= 3:
        if self.scheduler.has_running_requests():
            raise RuntimeError(
                "Cannot sleep at level 3 with in-flight requests. "
                "Call pause_generation() first."
            )
    # ... existing logic
```

---

## 9. Testing Strategy

### 9.1 Unit Tests

**File: `tests/basic_correctness/test_cumem.py`** — extend existing test file.

```python
@create_new_process_for_each_test()
def test_sleep_level3_model_switch():
    """Test switching from one model to a completely different model."""
    model_a = "hmellor/tiny-random-LlamaForCausalLM"
    model_b = "facebook/opt-125m"

    llm = LLM(model_a, enable_sleep_mode=True)
    prompt = "Hello world"
    sampling_params = SamplingParams(temperature=0, max_tokens=5)

    # Generate with model A
    output_a = llm.generate(prompt, sampling_params)
    assert len(output_a[0].outputs[0].text) > 0

    # Sleep level 3
    llm.sleep(level=3)
    free_after_sleep, total = torch.cuda.mem_get_info()
    used = total - free_after_sleep
    assert used < 3 * GiB_bytes  # Minimal GPU usage

    # Wake up with model B
    llm.wake_up(model=model_b)
    output_b = llm.generate(prompt, sampling_params)
    assert len(output_b[0].outputs[0].text) > 0

    # Outputs should differ (different models)
    assert output_a[0].outputs[0].text != output_b[0].outputs[0].text

@create_new_process_for_each_test()
def test_sleep_level3_same_model():
    """Test level 3 sleep/wake with same model gives same results."""
    model = "hmellor/tiny-random-LlamaForCausalLM"
    llm = LLM(model, enable_sleep_mode=True)
    prompt = "Test prompt"
    sampling_params = SamplingParams(temperature=0, max_tokens=5)

    output1 = llm.generate(prompt, sampling_params)
    llm.sleep(level=3)
    llm.wake_up(model=model)
    output2 = llm.generate(prompt, sampling_params)

    assert output1[0].outputs[0].text == output2[0].outputs[0].text

@create_new_process_for_each_test()
def test_sleep_level3_with_params():
    """Test level 3 with explicit max_model_len and dtype."""
    model = "hmellor/tiny-random-LlamaForCausalLM"
    llm = LLM(model, enable_sleep_mode=True)
    llm.sleep(level=3)
    llm.wake_up(
        model=model,
        max_model_len=512,
        dtype="float16",
    )
    output = llm.generate("Hi", SamplingParams(max_tokens=5))
    assert len(output[0].outputs[0].text) > 0

@create_new_process_for_each_test()
def test_sleep_level3_error_recovery():
    """Test that a failed wake-up keeps the engine in sleep state."""
    model = "hmellor/tiny-random-LlamaForCausalLM"
    llm = LLM(model, enable_sleep_mode=True)
    llm.sleep(level=3)

    # Try to wake up with a model that doesn't exist
    with pytest.raises(Exception):
        llm.wake_up(model="nonexistent/model-that-does-not-exist")

    # Engine should still be sleeping
    # A valid wake-up should still work
    llm.wake_up(model=model)
    output = llm.generate("Hi", SamplingParams(max_tokens=5))
    assert len(output[0].outputs[0].text) > 0
```

### 9.2 Integration Tests (API Server)

**File: `tests/entrypoints/instrumentator/test_sleep.py`** — extend.

```python
def test_sleep_level3_api():
    args = [
        "--dtype", "bfloat16",
        "--max-model-len", "512",
        "--enable-sleep-mode",
    ]

    with RemoteOpenAIServer(
        "hmellor/tiny-random-LlamaForCausalLM",
        args,
        env_dict={"VLLM_SERVER_DEV_MODE": "1", "CUDA_VISIBLE_DEVICES": "0"},
    ) as server:
        # Generate with initial model
        resp = requests.post(
            server.url_for("v1/completions"),
            json={"model": "hmellor/tiny-random-LlamaForCausalLM",
                  "prompt": "Hello", "max_tokens": 5},
        )
        assert resp.status_code == 200

        # Sleep level 3
        resp = requests.post(server.url_for("sleep"),
                             params={"level": "3"})
        assert resp.status_code == 200

        # Check sleeping
        resp = requests.get(server.url_for("is_sleeping"))
        assert resp.json()["is_sleeping"] is True

        # Wake up with new model
        resp = requests.post(
            server.url_for("wake_up"),
            json={"model": "facebook/opt-125m",
                  "served_model_name": "opt-125m"},
        )
        assert resp.status_code == 200

        # Check not sleeping
        resp = requests.get(server.url_for("is_sleeping"))
        assert resp.json()["is_sleeping"] is False

        # Verify /v1/models returns new model name
        resp = requests.get(server.url_for("v1/models"))
        model_ids = [m["id"] for m in resp.json()["data"]]
        assert "opt-125m" in model_ids

        # Generate with new model
        resp = requests.post(
            server.url_for("v1/completions"),
            json={"model": "opt-125m",
                  "prompt": "Hello", "max_tokens": 5},
        )
        assert resp.status_code == 200
```

### 9.3 Async Engine Tests

**File: `tests/basic_correctness/test_cumem.py`** — extend.

```python
@create_new_process_for_each_test()
def test_sleep_level3_async():
    async def test():
        model_a = "hmellor/tiny-random-LlamaForCausalLM"
        model_b = "facebook/opt-125m"
        engine_args = AsyncEngineArgs(model=model_a, enable_sleep_mode=True)
        llm = AsyncLLMEngine.from_engine_args(engine_args)
        sampling_params = SamplingParams(temperature=0, max_tokens=5)

        outputs = llm.generate("Hi", sampling_params, request_id="req1")
        async for output in outputs:
            pass

        await llm.sleep(level=3)
        await llm.wake_up(model=model_b)

        outputs2 = llm.generate("Hi", sampling_params, request_id="req2")
        async for output2 in outputs2:
            pass

        assert output.outputs[0].text != output2.outputs[0].text

    asyncio.run(test())
```

### 9.4 Test Matrix

| Test | Models | Executor | Validates |
|------|--------|----------|-----------|
| `test_sleep_level3_model_switch` | Llama → OPT | InprocClient | Basic model switch |
| `test_sleep_level3_same_model` | Llama → Llama | InprocClient | Determinism after reload |
| `test_sleep_level3_with_params` | Llama → Llama | InprocClient | `max_model_len`, `dtype` overrides |
| `test_sleep_level3_error_recovery` | Llama → invalid → Llama | InprocClient | Error resilience |
| `test_sleep_level3_api` | Llama → OPT | MP (API server) | Full HTTP + model name update |
| `test_sleep_level3_async` | Llama → OPT | MP (async engine) | Async path |

### 9.5 Manual Integration Tests (curl)

These mirror the existing level-1 sleep manual tests but exercise the level-3 hot-swap path end-to-end via the HTTP API.

#### Test 1: Same-model sleep/wake (sanity check)

```bash
# 1. Start server with model A
VLLM_SERVER_DEV_MODE=1 uv run python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --enable-sleep-mode --trust-remote-code \
  --max-model-len 4000 --gpu-memory-utilization 0.30 --port 8001

# 2. Generate with model A
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Say hello in French"}], "max_tokens": 20}'

# 3. Sleep at level 3
curl -X POST 'http://localhost:8001/sleep?level=3'

# 4. Confirm sleeping
curl http://localhost:8001/is_sleeping
# Expected: {"is_sleeping": true}

# 5. Wake up with the SAME model (level-3 reload)
curl -X POST http://localhost:8001/wake_up \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B"}'

# 6. Confirm awake
curl http://localhost:8001/is_sleeping
# Expected: {"is_sleeping": false}

# 7. Generate again — should work identically
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Say hello in French"}], "max_tokens": 20}'
```

#### Test 2: Hot-swap to a different model

```bash
# 1. Start server with Qwen3-0.6B (same as above, or reuse)
VLLM_SERVER_DEV_MODE=1 uv run python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --enable-sleep-mode --trust-remote-code \
  --max-model-len 4000 --gpu-memory-utilization 0.30 --port 8001

# 2. Generate with model A
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "What is 2+2?"}], "max_tokens": 10}'

# 3. Sleep at level 3
curl -X POST 'http://localhost:8001/sleep?level=3'

# 4. Wake up with Qwen3-4B
curl -X POST http://localhost:8001/wake_up \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-4B", "served_model_name": "Qwen/Qwen3-4B", "trust_remote_code": true, "gpu_memory_utilization": 0.50, "max_model_len": 4000}'

# 5. Verify /v1/models shows the new model
curl http://localhost:8001/v1/models
# Expected: "id": "Qwen/Qwen3-4B"

# 6. Generate with the new model
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-4B", "messages": [{"role": "user", "content": "What is 2+2?"}], "max_tokens": 10}'

# 7. (Optional) Switch back to the original model
curl -X POST 'http://localhost:8001/sleep?level=3'
curl -X POST http://localhost:8001/wake_up \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "served_model_name": "Qwen/Qwen3-0.6B", "trust_remote_code": true, "gpu_memory_utilization": 0.30, "max_model_len": 4000}'

curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "What is 2+2?"}], "max_tokens": 10}'
```

#### Test 3: Error recovery (invalid model)

```bash
# (Server already running from Test 1 or 2)

# 1. Sleep at level 3
curl -X POST 'http://localhost:8001/sleep?level=3'

# 2. Try waking with a nonexistent model — should return error
curl -X POST http://localhost:8001/wake_up \
  -H "Content-Type: application/json" \
  -d '{"model": "nonexistent/model-12345"}'
# Expected: 500 error

# 3. Engine should still be in level-3 sleep — retry with valid model
curl -X POST http://localhost:8001/wake_up \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "trust_remote_code": true, "gpu_memory_utilization": 0.30, "max_model_len": 4000}'

# 4. Generate — should work
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "test"}], "max_tokens": 5}'
```

---

## 10. Limitations & Risks

### 10.1 Known Limitations

1. **Parallelism cannot change**: TP, PP, and DP sizes are fixed at server startup and shared across model switches. If the new model requires different parallelism, a server restart is needed.

2. **Runner type cannot change**: Switching between `generate` and `pooling` runner types is not supported. The worker process structure is tied to the runner type.

3. **LoRA adapters are lost**: All loaded LoRA adapters are discarded during level-3 sleep. They must be reloaded after wake-up if the new model supports them.

4. **Not atomic**: A failed level-3 wake-up leaves the engine in sleep state. There is no automatic rollback to the previous model.

5. **Multi-modal registry**: If switching between a text-only model and a multi-modal model, the multi-modal processing pipeline changes significantly. This path needs careful testing.

6. **CUDA graph warmup time**: After wake-up, the first few requests may be slower as CUDA graphs are lazily captured for the new model.

7. **Single instance per process**: The `CuMemAllocator` singleton constraint means only one vLLM engine per process can use sleep mode.

### 10.2 Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Memory leak across switches | GPU memory slowly consumed | Track allocator state; assert all old allocations freed before new load. |
| NCCL state corruption | Workers desync on multi-GPU | Use barrier synchronization in `collective_rpc` before and after model switch. |
| Tokenizer cache stale | Wrong tokens for new model | Clear all tokenizer caches in renderer rebuild. |
| HuggingFace download latency | Wake-up takes minutes for large models | Document expectation; suggest pre-downloading models. Support `model` as local path. |
| Config field drift | New vLLM versions add config fields not handled by level-3 | Use `dataclasses.replace()` to copy all fields, only override what's specified. |

### 10.3 Future Improvements

- **Pre-download support**: Accept a `POST /prepare_model` endpoint that downloads weights in the background while the current model is still serving.
- **Rollback**: On failure, attempt to reload the previous model.
- **Warm cache**: If the same model is reloaded, skip weight download and use cached files.
- **Parallelism reconfiguration**: Allow changing TP/PP sizes during level-3 switch (requires worker process management).
- **Metrics**: Add model-switch-specific metrics (switch latency, number of switches, current model name).

---

## Appendix A: File Change Summary

| File | Change Type | Description |
|------|-------------|-------------|
| `vllm/v1/engine/__init__.py` | Add | `WakeUpParams` dataclass |
| `vllm/entrypoints/serve/sleep/api_router.py` | Modify | Parse JSON body in `/wake_up` |
| `vllm/engine/protocol.py` | Modify | Add kwargs to `wake_up` signature |
| `vllm/entrypoints/llm.py` | Modify | Add kwargs to `wake_up`, add `_refresh_after_model_switch` |
| `vllm/v1/engine/async_llm.py` | Modify | Add kwargs to `wake_up`, add `_rebuild_frontend` |
| `vllm/v1/engine/llm_engine.py` | Modify | Pass `wake_up_params` through |
| `vllm/v1/engine/core_client.py` | Modify | Pass `wake_up_params` through IPC |
| `vllm/v1/engine/core.py` | Modify | Add `_wake_up_level3`, `_build_new_config`, track `_sleep_level` |
| `vllm/v1/executor/abstract.py` | Modify | Add `wake_up_level3`, track `_sleep_level` |
| `vllm/v1/worker/gpu_worker.py` | Modify | Add `update_vllm_config`, `load_model_level3`, update `sleep` for level 3 |
| `vllm/v1/metrics/loggers.py` | Modify | Add level-3 sleep state metric |
| `tests/basic_correctness/test_cumem.py` | Modify | Add level-3 tests |
| `tests/entrypoints/instrumentator/test_sleep.py` | Modify | Add API-level level-3 tests |

## Appendix B: Sequence Diagram (Multiprocess Mode)

```
┌──────────┐    ┌─────────────┐    ┌────────────┐    ┌──────────┐    ┌───────────┐
│ API      │    │ AsyncLLM    │    │ EngineCore │    │ Executor │    │ GPUWorker │
│ Router   │    │             │    │ (separate  │    │          │    │ (per GPU) │
│          │    │             │    │  process)  │    │          │    │           │
└────┬─────┘    └──────┬──────┘    └─────┬──────┘    └────┬─────┘    └─────┬─────┘
     │                 │                 │                │                │
     │ POST /sleep?level=3              │                │                │
     ├────────────────▷│                 │                │                │
     │                 │ sleep_async(3)  │                │                │
     │                 ├────────────────▷│                │                │
     │                 │                 │ sleep(3)       │                │
     │                 │                 ├───────────────▷│                │
     │                 │                 │                │ collective_rpc │
     │                 │                 │                │ sleep(level=3) │
     │                 │                 │                ├───────────────▷│
     │                 │                 │                │                │ CuMemAllocator
     │                 │                 │                │                │ .sleep(offload=())
     │                 │                 │                │◁───────────────┤
     │                 │                 │◁───────────────┤                │
     │                 │◁────────────────┤                │                │
     │◁────────────────┤                 │                │                │
     │  200 OK         │                 │                │                │
     │                 │                 │                │                │
     │ POST /wake_up {"model":"new"}    │                │                │
     ├────────────────▷│                 │                │                │
     │                 │ wake_up_async   │                │                │
     │                 │ (params=...)    │                │                │
     │                 ├────────────────▷│                │                │
     │                 │                 │                │                │
     │                 │                 │─ _build_new_config()            │
     │                 │                 │                │                │
     │                 │                 │ wake_up_level3 │                │
     │                 │                 ├───────────────▷│                │
     │                 │                 │                │ wake_up(None)  │
     │                 │                 │                ├───────────────▷│
     │                 │                 │                │ update_config  │
     │                 │                 │                ├───────────────▷│
     │                 │                 │                │ load_model_l3  │
     │                 │                 │                ├───────────────▷│
     │                 │                 │                │◁───────────────┤
     │                 │                 │◁───────────────┤                │
     │                 │                 │                │                │
     │                 │                 │─ _initialize_kv_caches()       │
     │                 │                 │                │                │
     │                 │                 │ initialize_cache               │
     │                 │                 ├───────────────▷│───────────────▷│
     │                 │                 │                │                │
     │                 │                 │─ rebuild Scheduler              │
     │                 │                 │                │                │
     │                 │◁────────────────┤                │                │
     │                 │                 │                │                │
     │                 │─ _rebuild_frontend()             │                │
     │                 │  (tokenizer, renderer, etc.)     │                │
     │                 │                 │                │                │
     │◁────────────────┤                 │                │                │
     │  200 OK         │                 │                │                │
```
