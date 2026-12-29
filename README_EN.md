# ai-core

[中文](README.md) | English

An open-source AI foundation library for any Go application or agent framework, with unified model, tool, memory, streaming, and media abstractions.

> Release candidate **v0.3.1** ([changes](CHANGELOG.md)) requires Go **1.27.5** and Toolkit **v0.3.9**. The maintainer will create the tag manually after release verification. This candidate has not been published.

## Features

- **Unified LLM Interface** — One API, multiple providers (OpenAI, Anthropic, DeepSeek, Gemini, Qwen, Doubao, ERNIE, Ollama)
- **Middleware Pipeline** — Composable provider decorators: retry (with non-retryable error detection), rate limiting, timeout, callbacks, caching (with singleflight to prevent thundering herd, including semantic cache)
- **Streaming** — Unified SSE streaming with both callback and channel modes; generic `StreamReader` quartet (Concat/Merge/Copy + Close contract) and gRPC frame parsing; Buffer/Timeout/Copy keep Merge's per-source `SourceEOF` non-terminal
- **Tool System** — Type-safe tool definitions with automatic JSON Schema generation from Go structs
- **Memory System** *(Experimental)* — Multiple memory strategies (buffer, summary, vector retrieval, multi-layer, entity memory), entries support provenance lineage and multimodal content. This interface is experimental and may change in future versions
- **Media Generation** — Dedicated media subdomain (image / video / voice / voice chat) with a unified Submit→Poll async task model plus synchronous wrappers
- **Capability Catalog** — `catalog` registers Provider / Model / Modality / Feature rows for model selection, operational display, and conformance checks
- **Production Upstream Transport** — `transport` centralizes HTTP clients, timeouts, diagnostics, safe headers, bounded error bodies, RequestID / Retry-After extraction, and SSRF/network policy
- **Smart Routing** — Multi-provider router with round-robin, weighted, least-latency, fallback strategies; task-aware intelligent routing
- **Cancelable Token Counting** — Optional `ContextTokenCounter` supports cancellation and deadlines while the compatibility helper preserves legacy providers
- **Usage Tracking** — Token consumption statistics and cost estimation (atomic cumulative counter, consistent after pruning) with request tracing
- **Structured Output** — ResponseFormat supporting JSON mode and JSON Schema constraints (including the JSON Schema 2020-12 dialect); `minimum`/`maximum` and enums preserve numeric literals, and explicit empty `enum`/`anyOf` constraints are not dropped

## Installation

```bash
go get github.com/hexagon-codes/ai-core@v0.3.1
```

Use this command after the tag is published and verified through the public Go module proxy. Upgrade the consuming application's toolchain to Go 1.27.5 or later first.

## v0.3.1 Candidate Changes

- Pin Toolkit to the latest published tag, `v0.3.9`, and require Go `1.27.5`. Verified on 2026-12-30, the remote `main` branch and this tag both point to `ef2bb26194322601ea25366c163bec443577291f`. Go resolves both `@latest` and `@main` to this version.
- Resolve release dependencies from `go.mod` and `go.sum` with `GOWORK=off`. Toolkit's Redis deadline and cache refill fixes do not automatically enable new ai-core features. See [compatibility details](COMPATIBILITY.md) for the integration scope.
- Provide OpenAI Images, Gemini Image, Seedream, Grok and Qwen Image adapters with per-instance HTTP clients, endpoints and timeouts.
- Add Grok, Runway, Hailuo, Wan, HappyHorse and Gemini Omni video adapters. Seedance uses the Ark SDK for official endpoints. Media creation sends once and preserves the original task reference for polling.
- Distinguish unknown prices from confirmed free models and freeze pricing for each routing decision. Automatic model mapping preserves explicit selections.
- Add Qdrant named vectors, payload indexes and batch existence queries. See the [compatibility policy](COMPATIBILITY.md) for behavior and compatibility details.

## Quick Start

### Basic Completion

```go
package main

import (
    "context"
    "fmt"
    "os"

    "github.com/hexagon-codes/ai-core/llm"
    "github.com/hexagon-codes/ai-core/llm/openai"
)

func main() {
    provider := openai.New(os.Getenv("OPENAI_API_KEY"))

    resp, err := provider.Complete(context.Background(), llm.CompletionRequest{
        Model: "gpt-4o",
        Messages: []llm.Message{
            {Role: llm.RoleUser, Content: "Hello!"},
        },
    })
    if err != nil {
        panic(err)
    }
    fmt.Println(resp.Content)
}
```

### Streaming

```go
stream, err := provider.Stream(ctx, llm.CompletionRequest{
    Model: "gpt-4o",
    Messages: llm.NewMessages("You are an assistant", "Tell me a joke"),
})
if err != nil {
    panic(err)
}
defer stream.Close()

for chunk := range stream.Chunks() {
    fmt.Print(chunk.Content)
}
if result := stream.Result(); result != nil {
    fmt.Printf("\nTokens: input=%d output=%d total=%d\n",
        result.Usage.PromptTokens, result.Usage.CompletionTokens, result.Usage.TotalTokens)
}
```

For OpenAI-compatible SSE responses containing `usage`, `chunk.Usage` is a cumulative snapshot for that request; nil means the frame does not report usage. `stream.Result().Usage` retains the last reported snapshot. Repeated snapshots are not added together, later frames without usage do not clear it, and statistics frames with empty `choices` still update the result. If the upstream reports no usage, the result stays at zero without estimation. Callers accumulate the results of separate model calls themselves.

### Tool Calling

```go
import "github.com/hexagon-codes/ai-core/tool"

type WeatherInput struct {
    City string `json:"city" desc:"City name" required:"true"`
}

weatherTool := tool.NewFunc("get_weather", "Get city weather",
    func(ctx context.Context, input WeatherInput) (string, error) {
        return fmt.Sprintf("%s: Sunny, 25°C", input.City), nil
    },
)

// Convert to LLM tool definition
toolDef := llm.NewToolDefinition(
    weatherTool.Name(),
    weatherTool.Description(),
    weatherTool.Schema(),
)

resp, _ := provider.Complete(ctx, llm.CompletionRequest{
    Model:    "gpt-4o",
    Messages: []llm.Message{{Role: llm.RoleUser, Content: "What's the weather in Beijing?"}},
    Tools:    []llm.ToolDefinition{toolDef},
})

if resp.HasToolCalls() {
    for _, tc := range resp.ToolCalls {
        args, _ := tool.ParseArgs(tc.Arguments)
        result, _ := weatherTool.Execute(ctx, args)
        fmt.Println(result)
    }
}
```

### Middleware

```go
import (
    "github.com/hexagon-codes/ai-core/llm"
    "github.com/hexagon-codes/ai-core/llm/cache"
)

// Chain multiple middleware: retry → rate limit → cache
enhanced := llm.Chain(provider,
    llm.WithRetry(3, time.Second),       // Exponential backoff retry (skips 401/403 etc.)
    llm.WithRateLimit(10),               // 10 QPS token bucket rate limiting
    llm.WithTimeout(30 * time.Second),   // Request timeout (does not affect Stream)
    llm.WithCache(cache.NewMemoryCache(), nil), // LRU in-memory cache (singleflight to prevent thundering herd)
)

resp, _ := enhanced.Complete(ctx, req)
```

### Multi-Provider Routing

```go
import (
    "github.com/hexagon-codes/ai-core/llm/router"
    "github.com/hexagon-codes/ai-core/llm/openai"
    "github.com/hexagon-codes/ai-core/llm/deepseek"
)

r := router.NewBuilder().
    Add("openai", openai.New(openaiKey)).
    Add("deepseek", deepseek.New(deepseekKey)).
    Strategy(router.StrategyLeastLatency).
    Fallback("deepseek").
    EnableHealthCheck().
    Build()

// Use router (automatically selects optimal provider)
resp, _ := r.Complete(ctx, req)
```

Use the compatibility entry point when token counting must observe cancellation or a deadline:

```go
tokens, err := llm.CountTokensContext(ctx, r, req.Messages)
```

This entry point prefers the optional `llm.ContextTokenCounter`. Existing providers remain source-compatible, but the helper cannot forcibly cancel a legacy synchronous call after it starts. Router health checks skip legacy-only providers and preserve their current health state.

### OpenAI-Compatible Providers

```go
import (
    "fmt"

    "github.com/hexagon-codes/ai-core/llm"
    "github.com/hexagon-codes/ai-core/llm/compatible"
)

// When apiKey is empty, the profile's environment variable is used,
// for example OPENROUTER_API_KEY.
provider, err := compatible.NewProfile(compatible.ProfileOpenRouter, "")
if err != nil {
    panic(err)
}

resp, err := provider.Complete(ctx, llm.CompletionRequest{
    Model: "openai/gpt-4o-mini",
    Messages: []llm.Message{
        {Role: llm.RoleUser, Content: "Explain RAG in three sentences"},
    },
})
if err != nil {
    panic(err)
}
fmt.Println(resp.Content)
```

Built-in profiles include `openrouter`, `groq`, `together`, `perplexity`, `xai`, `mistral`, `fireworks`, `deepinfra`, `siliconflow-cn`, `moonshot-cn`, `baichuan-cn`, `stepfun-cn`, `modelark-cn`, `modelark-global`, `doubao-cn`, and `doubao-global`. Private compatible gateways can use `compatible.New()` with `WithBaseURL()` and `WithModel()`.

### Media Async Tasks

```go
import (
    "fmt"
    "os"
    "time"

    "github.com/hexagon-codes/ai-core/media/video"
)

seedance := video.NewSeedanceCN(os.Getenv("ARK_API_KEY"))
svc := video.NewService(map[string]video.Provider{
    seedance.Name(): seedance,
}, seedance.Name())

status, err := svc.SubmitAndWait(ctx, "", video.Request{
    Prompt:         "A white sailboat crossing morning sea fog",
    Ratio:          "16:9",
    Duration:       5,
    IdempotencyKey: "job-20260702-demo",
}, 2*time.Second)
if err != nil {
    panic(err)
}
fmt.Println(status.VideoURL)
```

Media creation sends once, including requests carrying an `IdempotencyKey`. This key supports upstream correlation and deduplication where available. Its presence alone does not authorize a replay. Preserve the original reference and query its status after a timeout or unknown outcome. Polling retains each provider's read retry policy. Async image providers can use `media/image.SubmitAndWait`; video providers can use `Service.SubmitAndWait`.

Treat the opaque reference returned by `Service.Submit` as a value and pass it unchanged to `Poll`; do not parse or reconstruct the provider prefix or upstream task ID.

Native video adapters accept endpoints, HTTP clients and timeouts through `video.NativeOptions`. Wan and HappyHorse workspace endpoints include `/api/v1`. Gemini Omni endpoints omit the API version. Persist any `TaskStatus.VideoBytes` before serializing task state. This field is excluded from JSON. SDK and protocol tests do not prove successful generation under a target provider account.

### Capability Catalog And Network Policy

```go
import (
    "fmt"
    "time"

    "github.com/hexagon-codes/ai-core/catalog"
    "github.com/hexagon-codes/ai-core/llm"
    "github.com/hexagon-codes/ai-core/llm/openai"
    "github.com/hexagon-codes/ai-core/media/video"
)

safeOpenAI := openai.New(openaiKey,
    openai.WithNetworkPolicy(llm.PublicNetworkPolicy("api.openai.com")),
    openai.WithRequestTimeout(30*time.Second),
    openai.WithStreamIdleTimeout(90*time.Second),
)

registry := catalog.NewRegistry()
seedance := video.NewSeedanceCN("")
registry.RegisterProvider(seedance)

rows := registry.Find(catalog.Query{
    Modality: catalog.ModalityVideo,
    Feature:  catalog.FeatureAsyncTask,
})
fmt.Println(safeOpenAI.Name(), len(rows))
```

`catalog` records static Provider / Model / Modality / Feature / Cost metadata for model selection, operational display, and conformance tests. `transport` handles shared upstream HTTP behavior, structured `ProviderError`, bounded error bodies, retries, and SSRF/network policy.

### Memory System *(Experimental)*

> **Note:** The Memory interface is experimental and may change in future versions.

```go
import "github.com/hexagon-codes/ai-core/memory"

// Buffer memory — keep last N messages
buf := memory.NewBuffer(100)
buf.Save(ctx, memory.NewUserEntry("Hello"))
buf.Save(ctx, memory.NewAssistantEntry("Hi! How can I help you?"))

// Get() / Delete() return memory.ErrNotFound when the entry does not exist
entry, err := buf.Get(ctx, "some-id")
if errors.Is(err, memory.ErrNotFound) {
    // handle not found
}

// Summary memory — auto-compress to summary when threshold exceeded
// doSummarize is concurrency-safe (Clear + re-insert under lock)
sum := memory.NewSummaryMemory(summarizer, memory.WithMaxEntries(20))

// Vector memory — semantic retrieval
vec := memory.NewVectorMemory(embedder)
results, _ := vec.SemanticSearch(ctx, "architecture discussion from earlier", 5)

// Multi-layer memory — working → short-term → long-term
// Transfer() uses a dedicated transferMu to avoid blocking reads during embedder calls
multi := memory.NewMultiLayerMemory(
    memory.WithSummarizer(summarizer),
    memory.WithEmbedder(embedder),
)
```

## Package Structure

| Package | Description |
|---------|-------------|
| `llm` | LLM Provider abstraction, middleware (retry/rate-limit/timeout/callback/cache) |
| `llm/openai` | OpenAI Chat Completions / Responses implementation with per-endpoint output-limit fields |
| `llm/compatible` | Generic OpenAI-compatible adapter (OpenRouter / Groq / Together / Perplexity / xAI / Mistral / Fireworks / DeepInfra / SiliconFlow / Moonshot / ModelArk / Doubao and more) |
| `llm/anthropic` | Anthropic Claude implementation |
| `llm/deepseek` | DeepSeek implementation |
| `llm/gemini` | Google Gemini implementation |
| `llm/qwen` | Qwen (Alibaba) implementation |
| `llm/ark` | Doubao (ByteDance) implementation |
| `llm/ernie` | ERNIE (Baidu) implementation |
| `llm/ollama` | Ollama local model implementation |
| `llm/router` | Multi-provider intelligent routing, task-aware routing (SmartRouter) |
| `llm/cache` | LRU in-memory cache + semantic cache (TTL, singleflight, SQLite persistence) |
| `media` | Media generation subdomain: `media/image` `media/video` `media/voice` `media/voicechat` (Submit→Poll task model) |
| `catalog` | Provider capability matrix and model capability registry |
| `transport` | Shared upstream HTTP transport: diagnostics, timeouts, safe headers, SSRF/network policy |
| `gateway/llmcall` | LLM call gateway: unified entry point with progress reporting and transient-error retry |
| `memory` | Agent memory system (buffer/summary/vector/multi-layer/entity), with provenance lineage and multimodal entries *Experimental* |
| `tool` | Tool definition and registration |
| `schema` | JSON Schema generation (reflection from Go structs, supports the JSON Schema 2020-12 dialect) |
| `streamx` | Unified streaming abstraction (OpenAI/Claude/Gemini formats) + generic `StreamReader` / gRPC framing |
| `template` | Prompt template engine (multimodal support) |
| `tokenizer` | Token count estimation |
| `meter` | Usage statistics and cost tracking (atomic cumulative cost counter) |
| `store/vector` | Vector storage abstraction (in-memory/Qdrant) |

## Supported LLM Providers

| Provider | Model Examples | Features |
|----------|---------------|----------|
| OpenAI | gpt-6.3-astra, gpt-6.2-sol, gpt-6.1-terra, gpt-6-luna | Streaming. Other features depend on the model. |
| Anthropic | claude-opus-5-6, claude-sonnet-5-6, claude-haiku-5-5 | Streaming. Other features depend on the model. |
| DeepSeek | deepseek-flash, deepseek-v4-pro | Streaming. Other features depend on the model. |
| Gemini | gemini-4-carbon, gemini-4-neon | Streaming. Other features depend on the model. |
| Qwen | qwen4-max, qwen3.7-plus, qwen3.8-flash | Streaming. Other features depend on the model. |
| Doubao | doubao-seed-2-1-pro-260628, doubao-seed-2-0-lite-260428, doubao-seed-2-0-mini-260428 | Streaming. Other features depend on the model. |
| Doubao / ModelArk CN and global | doubao-seed-*, doubao-pro-*, BytePlus ModelArk endpoints | OpenAI-compatible, streaming, function calling, vision, regional profiles |
| ERNIE | ernie-4.5-8k, ernie-4.0-8k, ernie-3.5-8k, ernie-x1 | Streaming |
| Ollama | llama3.2, llama3.1, qwen2.5, mistral, codellama, llava | JSON Lines streaming, function calling, vision, model capability discovery |
| Long-tail OpenAI-compatible | OpenRouter, Groq, Together, Perplexity, xAI, Mistral, Fireworks, DeepInfra, SiliconFlow, Moonshot, Baichuan, StepFun | Unified Complete / Stream / Embedding |

## Supported Media Providers

| Modality | Provider | Model / Channel Examples | Notes |
|----------|----------|--------------------------|-------|
| Image | OpenAI / Google / Seedream | GPT Image 2.6, Nano Banana 3, Seedream 5.5 | Official Go SDKs via NewOpenAIImages, NewGeminiImage, NewSeedream |
| Image | Grok / Qwen Image | grok-imagine-image-2.0, qwen-image-2.1-pro | NewGrok via OpenAI Images, NewQwenImage via DashScope |
| Image | OpenAI / Zhipu / OpenAI-compatible | GPT Image, CogView, self-hosted compatible gateways | Synchronous generation |
| Image | BFL FLUX | flux-2-pro, flux-2-flex, flux-2-klein-* | Official async Submit→Poll |
| Image | Async compatible | Midjourney-compatible, Ideogram, Recraft, Stability, enterprise proxies | Compliant gateway Submit→Poll |
| Video | Seedance / Doubao CN | doubao-seedance-*, Volcengine Ark China region | Official async Submit→Poll |
| Video | Seedance global | dreamina-seedance-*, BytePlus ModelArk global region | Official async Submit→Poll |
| Video | Kling | kling-4.0, kling-v3, kling-v2-6 | Official/compatible async Submit→Poll, AK/SK JWT or Bearer |
| Video | Vidu | viduq3-*, viduq2-*, vidu2.0 | Official async Submit→Poll |
| Video | Gemini Omni | gemini-omni-1.2-flash | Google Interactions SDK stores background tasks upstream. Persist VideoBytes before serialization. |
| Video | Grok / Runway | grok-imagine-video-1.5, gen4.5 | Native async APIs. Grok uses /v1/videos/generations only. |
| Video | MiniMax | MiniMax-Hailuo-2.3, MiniMax-H3 | NewHailuo retains the task version for file or video retrieval |
| Video | DashScope | wan2.7-*, happyhorse-1.1-* | NewWan and NewHappyHorse require the workspace URL ending in /api/v1 |
| Video | Video compatible | Midjourney-compatible, Pika, Luma, enterprise proxies | Compliant gateway Submit→Poll |
| Voice | OpenAI / Azure / Edge / MiniMax / ElevenLabs | Whisper, OpenAI TTS, Azure Speech, Edge Read Aloud, MiniMax, ElevenLabs | STT / TTS |

## Routing Strategies

| Strategy | Description |
|----------|-------------|
| `StrategyRoundRobin` | Round-robin, distribute requests evenly |
| `StrategyRandom` | Random selection |
| `StrategyLeastLatency` | Select provider with lowest latency |
| `StrategyLeastCost` | Select the lowest-cost provider among matching models with verified prices |
| `StrategyWeighted` | Distribute by weight |
| `StrategyFallback` | Try in order, fall back on failure |
| `StrategyModelMatch` | Auto-match provider based on requested model |

`ModelInfo.PricingKnown` and `ModelProfile.PricingKnown` distinguish missing pricing from confirmed zero prices. Models with unknown prices cannot satisfy an explicit request cost limit. Selection returns an error when no matching model has usable pricing. `ActualCostKnown` is set only when pricing and usage evidence support the calculation. Unknown costs are excluded from average cost statistics.

## Design Principles

- **Minimal Dependencies** — Depends only on the general-purpose `toolkit` library plus a few necessary libraries (such as the SQLite driver for the semantic cache); reuses mature capabilities instead of reinventing them
- **Interface-Driven** — Provider, Memory, Tool, VectorStore and other core types are interfaces for easy testing and extension
- **Concurrency-Safe** — All public types are thread-safe via `sync.RWMutex` or `atomic`
- **Functional Options** — Unified `With*()` option pattern for component configuration
- **Clear Public-Library Boundary** — ai-core owns model adapters, task abstractions, streaming, tools, metering, capability catalog, and provider conformance; accounts, queues, artifact storage, review workflows, and operational configuration stay in the consuming application or framework
- **No Lock During External Calls** — Locks are released before calling LLM/Embedder services to avoid blocking

## License

[Apache License 2.0](LICENSE)
