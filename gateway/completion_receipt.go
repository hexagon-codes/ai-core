package gateway

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"hash"
	"io"
	"net/http"
	"net/http/httptrace"
	"strings"
	"sync/atomic"
	"time"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/llm/openai"
	"github.com/hexagon-codes/ai-core/streamx"
	"github.com/hexagon-codes/ai-core/transport"
)

const bodyLimit = 2 << 20

// CompletionInput 绑定单答案请求及允许的回显名。
type CompletionInput struct {
	Prompt, ExpectedModel, ReasoningEffort, TokenLimitField, IdempotencyKey string
	Stream                                                                  bool
	MaxTokens                                                               int
}
type CompletionReceipt struct {
	RequestDigest, ResponseDigest, OutputDigest, RequestID, ResponseID, TraceID, ConfirmedModel, FinishReason, Content, StopBasis string
	Sent                                                                                                                          bool
	SentAt, ReceivedAt                                                                                                            *time.Time
	Usage                                                                                                                         *Usage
}

// Usage 区分未提供的字段与上游明确报告的零值。
type Usage struct {
	Conflict         bool `json:"conflict,omitempty"`
	PromptTokens     *int `json:"promptTokens,omitempty"`
	CompletionTokens *int `json:"completionTokens,omitempty"`
	TotalTokens      *int `json:"totalTokens,omitempty"`
	CacheReadTokens  *int `json:"cacheReadTokens,omitempty"`
}

// PrepareCompletion 通过最终序列化路径取得请求证据，不授予发送权限。
func PrepareCompletion(ctx context.Context, c Config, in CompletionInput) (PreparedRequest, error) {
	_, plan, e := completion(ctx, c, in, nil, nil, nil)
	return plan, e
}

// ExecuteCompletion 对照原始绑定及正文，只允许一次创建。
func ExecuteCompletion(ctx context.Context, c Config, in CompletionInput, plan PreparedRequest, before func(context.Context) error, onText func(string)) (CompletionReceipt, error) {
	r, _, err := completion(ctx, c, in, &plan, before, onText)
	return r, err
}
func completion(ctx context.Context, cfg Config, input CompletionInput, prepared *PreparedRequest, before func(context.Context) error, onText func(string)) (CompletionReceipt, PreparedRequest, error) {
	var result CompletionReceipt
	if input.MaxTokens < 1 || strings.TrimSpace(input.Prompt) == "" || strings.ContainsAny(input.IdempotencyKey, "\r\n") {
		return result, PreparedRequest{}, ErrUnsupported
	}
	expected := input.ExpectedModel
	if expected == "" {
		expected = cfg.Model
	}
	stream := input.Stream
	action := "complete"
	if stream {
		action = "stream"
	}
	ctx, d, e := newDispatch(ctx, cfg, "text", action, expected, prepared, before)
	if e != nil {
		return result, PreparedRequest{}, e
	}
	switch cfg.Protocol {
	case "openai", "openai-compatible":
		ctx = openai.WithChatCompletionsProtocol(ctx)
	case "openai-responses", "anthropic":
		if input.TokenLimitField != "" || input.ReasoningEffort != "" && input.ReasoningEffort != "none" {
			return result, PreparedRequest{}, ErrUnsupported
		}
	default:
		if input.ReasoningEffort != "" || input.TokenLimitField != "" {
			return result, PreparedRequest{}, ErrUnsupported
		}
	}
	capture := &captureTransport{protocol: cfg.Protocol, base: &gatedTransport{d: d, base: transportFor(cfg)}, stream: stream}
	cfg = withTransport(cfg, capture)
	if cfg.Timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, cfg.Timeout)
		defer cancel()
	}
	if input.IdempotencyKey != "" {
		cfg.Headers = transport.CloneHeaders(cfg.Headers)
		if cfg.Headers == nil {
			cfg.Headers = map[string]string{}
		}
		cfg.Headers["Idempotency-Key"] = input.IdempotencyKey
	}
	switch input.TokenLimitField {
	case "", "max_tokens":
	case "max_completion_tokens":
		cfg.MaxCompletionTokens = true
	default:
		return result, PreparedRequest{}, ErrUnsupported
	}
	p, err := NewText(cfg)
	if err != nil {
		return result, PreparedRequest{}, ErrUnsupported
	}
	request := llm.CompletionRequest{Model: cfg.Model, Messages: []llm.Message{{Role: llm.RoleUser, Content: input.Prompt}}, MaxTokens: input.MaxTokens}
	if input.ReasoningEffort != "" {
		if cfg.Protocol == "anthropic" {
			request.Metadata = map[string]any{"reasoning_v1": map[string]any{"mode": "disabled"}}
		} else {
			request.Metadata = map[string]any{"reasoning_effort": input.ReasoningEffort}
		}
	}
	var response *llm.CompletionResponse
	if stream {
		s, e := p.Stream(ctx, request)
		err = e
		if e == nil {
			want := expected
			var terminal string
			s.OnChunk(func(chunk *streamx.Chunk) {
				// 与正文共用 SDK 已解析的帧边界。用量取自原始帧，区分缺失字段和明确的零。
				if cfg.Protocol == "openai-responses" {
					// Responses 只有完成事件中的字段由 SDK 从上游终态解析。增量型号可能来自请求。
					if chunk.FinishReason == "stop" {
						capture.model = chunk.Model
						if u := chunk.Usage; u != nil {
							capture.usage = &Usage{PromptTokens: &u.PromptTokens, CompletionTokens: &u.CompletionTokens, TotalTokens: &u.TotalTokens}
							if u.CacheReadTokens > 0 {
								capture.usage.CacheReadTokens = &u.CacheReadTokens
							}
							if u.PromptTokens < 0 || u.CompletionTokens < 0 || u.TotalTokens < 0 || u.CacheReadTokens < 0 {
								capture.invalid = true
							}
						}
					}
				} else {
					capture.recordEnvelope(chunk.Raw)
				}
				if chunk.FinishReason != "" {
					capture.usageFinal = true
				}
				// 发布进度前核实单答案的终态。正常用量尾帧不携带新正文。
				if terminal != "" && (chunk.Content != "" || chunk.FinishReason != "" && chunk.FinishReason != terminal) {
					capture.invalid = true
				}
				if terminal == "" {
					terminal = chunk.FinishReason
				}
				if onText != nil {
					if chunk.Model != "" && chunk.Model != want && (cfg.Protocol != "openai-responses" || chunk.FinishReason != "") {
						capture.invalid = true
					}
					if !capture.invalid && chunk.Content != "" {
						onText(chunk.Content)
					}
				}
			})
			r, errCollect := s.Collect()
			_ = s.Close()
			if capture.streamBody != nil && capture.streamBody.N == 0 {
				capture.invalid = true
			}
			err = errCollect
			if r != nil {
				response = &llm.CompletionResponse{ID: r.ID, Model: r.Model, Content: r.Content, FinishReason: r.FinishReason}
			}
		}
	} else {
		response, err = p.Complete(ctx, request)
	}
	if response != nil {
		switch cfg.Protocol {
		case "anthropic":
			if response.FinishReason == "end_turn" || response.FinishReason == "stop_sequence" {
				response.FinishReason = "stop"
			}
		case "gemini":
			response.ID = capture.wireID
			if response.FinishReason == "STOP" {
				response.FinishReason = "stop"
			}
		}
	}
	result.RequestDigest = hex.EncodeToString(d.plan.RequestDigest)
	result.SentAt = capture.wroteAt.Load()
	result.RequestID = capture.requestID
	result.TraceID = capture.traceID
	result.ResponseDigest = capture.responseDigest
	if capture.streamDigest != nil {
		result.ResponseDigest = hex.EncodeToString(capture.streamDigest.Sum(nil))
	}
	result.ConfirmedModel = capture.model
	result.Usage = capture.usage
	if response != nil {
		result.ResponseID = response.ID
	}
	result.Sent = d.authorized.Load()
	if prepared == nil {
		if len(d.plan.RequestDigest) == 32 {
			return result, d.plan, nil
		}
		return result, PreparedRequest{}, ErrUnsupported
	}
	if err != nil {
		failure := &Failure{Code: "request_not_sent", Sent: result.Sent}
		if result.Sent {
			failure.Code = "result_unknown"
		}
		var upstream *transport.ProviderError
		if errors.As(err, &upstream) {
			failure.Status = upstream.StatusCode
		}
		return result, d.plan, failure
	}
	want := expected
	// 只有同一型号和完整响应号的非流式终态才能提供失败凭证，缺字段或未知终态保留原号。
	if !stream && !capture.invalid && capture.model != "" && capture.model == want && response != nil && strings.TrimSpace(response.ID) != "" && (capture.lengthStop && response.FinishReason == "length" || capture.emptyStop && response.FinishReason == "stop" && strings.TrimSpace(response.Content) == "") {
		result.FinishReason = response.FinishReason
		result.OutputDigest = capture.responseDigest
		if result.SentAt != nil {
			if result.FinishReason == "length" {
				result.StopBasis = "finish_reason=length"
			} else {
				result.StopBasis = "empty_content"
			}
		}
	}
	if response == nil || strings.TrimSpace(response.Content) == "" || capture.invalid || response.FinishReason != "stop" {
		return result, d.plan, &Failure{Code: "result_incomplete", Sent: result.Sent}
	}
	if capture.model != want && (capture.model != "" || want != cfg.Model || cfg.Protocol == "anthropic" || cfg.Protocol == "openai-responses" || cfg.Protocol == "gemini") {
		return result, d.plan, &Failure{Code: "model_mismatch", Sent: result.Sent}
	}
	now := time.Now().UTC()
	result.ConfirmedModel = capture.model
	result.ResponseID = response.ID
	result.Content = response.Content
	result.OutputDigest = digest([]byte(response.Content))
	result.FinishReason = response.FinishReason
	result.Usage = capture.usage
	result.ReceivedAt = &now
	return result, d.plan, nil
}

type captureTransport struct {
	protocol, wireID          string
	streamDigest              hash.Hash
	usageFinal                bool
	streamBody                *io.LimitedReader
	base                      http.RoundTripper
	requestID, traceID, model string
	responseDigest            string
	lengthStop, emptyStop     bool
	usage                     *Usage
	invalid                   bool
	stream                    bool
	wroteAt                   atomic.Pointer[time.Time]
}

func (t *captureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	trace := &httptrace.ClientTrace{WroteRequest: func(info httptrace.WroteRequestInfo) {
		if info.Err == nil {
			stamp := time.Now().UTC()
			t.wroteAt.CompareAndSwap(nil, &stamp)
		}
	}}
	req = req.WithContext(httptrace.WithClientTrace(req.Context(), trace))

	resp, err := t.base.RoundTrip(req)
	if err != nil {
		return nil, err
	}
	t.requestID = llm.RequestIDFromHeader(resp.Header)
	t.traceID = resp.Header.Get("X-Trace-ID")
	if resp.StatusCode != http.StatusOK {
		return resp, nil
	}
	// 流交给 SDK 逐帧消费，额外允许读取一个字节以判定是否越过原有响应上限。
	if t.stream {
		t.streamDigest = sha256.New()
		t.streamBody = &io.LimitedReader{R: io.TeeReader(resp.Body, t.streamDigest), N: bodyLimit + 1}
		resp.Body = struct {
			io.Reader
			io.Closer
		}{t.streamBody, resp.Body}
		return resp, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, bodyLimit+1))
	_ = resp.Body.Close()
	if err != nil || len(body) > bodyLimit {
		t.invalid = true
		return nil, &Failure{Code: "invalid_response", Sent: true}
	}
	t.responseDigest = digest(body)
	t.recordEnvelope(body)
	resp.Body = io.NopCloser(bytes.NewReader(body))
	return resp, nil
}

func (t *captureTransport) recordEnvelope(body []byte) {
	if t.protocol == "anthropic" || t.protocol == "gemini" || t.protocol == "openai-responses" {
		t.nativeEnvelope(body)
		return
	}
	var wire struct {
		Model   string          `json:"model"`
		Usage   json.RawMessage `json:"usage"`
		Choices []struct {
			Finish  string `json:"finish_reason"`
			Message struct {
				Content *string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(body, &wire) != nil {
		// 解码失败不能降格为未回显型号，否则普通路由可能采信冲突正文。
		t.invalid = true
		return
	}
	if len(wire.Choices) > 1 {
		t.invalid = true
		return
	}
	if !t.stream && len(wire.Choices) == 1 && wire.Choices[0].Finish == "length" {
		t.lengthStop = true
	}
	// 部分推理模型只返回思考信息。明确的空正文不能当作成功，更不能取思考信息补正文。
	if !t.stream && len(wire.Choices) == 1 && wire.Choices[0].Finish == "stop" {
		if content := wire.Choices[0].Message.Content; content != nil && strings.TrimSpace(*content) == "" {
			t.emptyStop = true
		}
	}
	if wire.Model != "" {
		if t.model != "" && t.model != wire.Model {
			t.invalid = true
		}
		t.model = wire.Model
	}
	if len(wire.Usage) > 0 && !bytes.Equal(bytes.TrimSpace(wire.Usage), []byte("null")) {
		var raw streamx.OpenAIUsage
		if json.Unmarshal(wire.Usage, &raw) == nil {
			for _, v := range []*int{raw.Prompt, raw.Completion, raw.Total, raw.Details.Cached} {
				if v != nil && *v < 0 {
					t.invalid = true
				}
			}
			if raw.Receipt() != nil {
				if t.usage == nil {
					t.usage = &Usage{}
				}
				merge := func(dst **int, value *int) {
					if value == nil {
						return
					}
					if t.usageFinal && *dst != nil && **dst != *value {
						t.usage.Conflict = true
						return
					}
					*dst = value
				}
				merge(&t.usage.PromptTokens, raw.Prompt)
				merge(&t.usage.CompletionTokens, raw.Completion)
				merge(&t.usage.TotalTokens, raw.Total)
				merge(&t.usage.CacheReadTokens, raw.Details.Cached)
			}
		} else {
			t.invalid = true
		}
	}
}
