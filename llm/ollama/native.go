package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/transport"
)

// ErrResultUnknown 表示推理可能已发出，但未取得完整、可核实的响应，不能自动重发。
var ErrResultUnknown = errors.New("ollama: result unknown")

// ModelDescriptor 保留服务实际公布的模型身份，不推断远端或本机来源。
type ModelDescriptor struct {
	Name        string `json:"name"`
	Model       string `json:"model"`
	Digest      string `json:"digest"`
	RemoteHost  string `json:"remote_host"`
	RemoteModel string `json:"remote_model"`
}

// InspectModel 从模型目录精确匹配型号，缺失或重名不能提供身份依据。
func (p *Provider) InspectModel(ctx context.Context, model string) (ModelDescriptor, error) {
	var result struct {
		Models []ModelDescriptor `json:"models"`
	}
	if strings.TrimSpace(model) == "" {
		return ModelDescriptor{}, errors.New("ollama: model required")
	}
	if err := p.nativeJSON(ctx, "tags", nil, &result); err != nil {
		return ModelDescriptor{}, err
	}
	var found *ModelDescriptor
	for _, m := range result.Models {
		if m.Name != model && m.Model != model {
			continue
		}
		if found != nil || m.Name != model || m.Model != "" && m.Model != model {
			return ModelDescriptor{}, errors.New("ollama: ambiguous model identity")
		}
		v := m
		found = &v
	}
	if found == nil || found.Digest == "" {
		return ModelDescriptor{}, errors.New("ollama: model not found")
	}
	return *found, nil
}

// MediaEmbeddingRequest 明确图文输入、维度和模型运行参数，不能用文字替代图片。
type MediaEmbeddingRequest struct {
	Model         string
	Text          string
	Image         []byte
	Dimension     int
	ContextTokens int
	KeepAlive     string
}

// EmbedMedia 支持文本或图片向量，核对型号、批量位置、维度和有限的非零数值。
func (p *Provider) EmbedMedia(ctx context.Context, r MediaEmbeddingRequest) ([]float32, error) {
	if strings.TrimSpace(r.Model) == "" || r.Dimension < 1 || (len(r.Image) == 0) == (strings.TrimSpace(r.Text) == "") {
		return nil, errors.New("ollama: invalid media embedding input")
	}
	var input any = r.Text
	if len(r.Image) > 0 {
		input = map[string][]byte{"image": r.Image}
	}
	payload := map[string]any{"model": r.Model, "input": input}
	if r.ContextTokens > 0 {
		payload["options"] = map[string]int{"num_ctx": r.ContextTokens}
	}
	if r.KeepAlive != "" {
		payload["keep_alive"] = r.KeepAlive
	}
	var out struct {
		Model, Error string
		Embeddings   [][]*float32
	}
	if err := p.nativeJSON(ctx, "embed", payload, &out); err != nil {
		return nil, err
	}
	if out.Error != "" || out.Model != r.Model || len(out.Embeddings) != 1 || len(out.Embeddings[0]) != r.Dimension {
		return nil, ErrResultUnknown
	}
	vector := make([]float32, r.Dimension)
	var square float64
	for i, n := range out.Embeddings[0] {
		if n == nil || math.IsNaN(float64(*n)) || math.IsInf(float64(*n), 0) {
			return nil, ErrResultUnknown
		}
		vector[i] = *n
		square += float64(*n) * float64(*n)
	}
	if square == 0 || math.IsInf(square, 0) {
		return nil, ErrResultUnknown
	}
	return vector, nil
}

// StructuredChatRequest 表达原生图片理解与结构化输出，不包含产品提示词或结果字段。
type StructuredChatRequest struct {
	Model       string
	Messages    []llm.Message
	Schema      json.RawMessage
	MaxTokens   int
	Temperature *float64
	Think       *bool
}

// CompleteStructured 只确认同型号的完整回答，输出结构的业务含义由调用方校验。
func (p *Provider) CompleteStructured(ctx context.Context, r StructuredChatRequest) (*llm.CompletionResponse, error) {
	var schema map[string]json.RawMessage
	if strings.TrimSpace(r.Model) == "" || len(r.Messages) == 0 || r.MaxTokens < 1 || json.Unmarshal(r.Schema, &schema) != nil || schema == nil {
		return nil, errors.New("ollama: invalid structured request")
	}
	messages, err := convertMessagesForOllama(r.Messages)
	if err != nil {
		return nil, err
	}
	payload := map[string]any{"model": r.Model, "messages": messages, "stream": false, "format": r.Schema, "options": map[string]any{"num_predict": r.MaxTokens}}
	if r.Think != nil {
		payload["think"] = *r.Think
	}
	if r.Temperature != nil {
		payload["options"].(map[string]any)["temperature"] = *r.Temperature
	}
	var out struct {
		Model, Error string
		Done         bool
		DoneReason   string `json:"done_reason"`
		Message      struct{ Role, Content string }
	}
	if err = p.nativeJSON(ctx, "chat", payload, &out); err != nil {
		return nil, err
	}
	if out.Error != "" || out.Model != r.Model || out.Message.Role != "assistant" {
		return nil, errors.New("ollama: structured response identity mismatch")
	}
	if !out.Done {
		return nil, ErrResultUnknown
	}
	if out.DoneReason != "stop" {
		return nil, errors.New("ollama: incomplete structured response")
	}
	return &llm.CompletionResponse{Model: out.Model, Content: out.Message.Content, FinishReason: out.DoneReason}, nil
}

func (p *Provider) nativeJSON(ctx context.Context, route string, in, out any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	method := http.MethodGet
	var body []byte
	if in != nil {
		var err error
		body, err = json.Marshal(in)
		if err != nil {
			return err
		}
		method = http.MethodPost
		ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	}
	resp, err := transport.Do(ctx, transport.Request{Provider: p.Name(), Action: "api/" + route, Method: method, URL: strings.TrimRight(p.baseURL, "/") + "/api/" + route, Body: body, Transport: p.transport, Timeout: 3 * time.Minute, Headers: p.headers, Retry: transport.RetryPolicy{MaxAttempts: 1}, SetHeaders: func(r *http.Request) {
		r.Header.Set("Content-Type", "application/json")
		if p.apiKey != "" {
			r.Header.Set("Authorization", "Bearer "+p.apiKey)
		}
	}})
	if err != nil {
		var status *transport.ProviderError
		if in != nil && (!errors.As(err, &status) || status.StatusCode == 0 || status.StatusCode >= 500 || status.StatusCode == 408) {
			return ErrResultUnknown
		}
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	dec := json.NewDecoder(resp.Body)
	if dec.Decode(out) != nil || dec.Decode(new(any)) != io.EOF {
		if in != nil {
			return ErrResultUnknown
		}
		return errors.New("ollama: invalid model directory")
	}
	return nil
}

// EmbedVerified 按输入位置校验文本批量向量，原生协议只发出一次请求。
func (p *Provider) EmbedVerified(ctx context.Context, model string, texts []string, dimension int) ([][]float32, error) {
	if model == "" || len(texts) == 0 || dimension < 1 {
		return nil, errors.New("ollama: invalid embedding input")
	}
	var out struct {
		Model, Error string
		Embeddings   [][]*float32
	}
	if e := p.nativeJSON(ctx, "embed", map[string]any{"model": model, "input": texts}, &out); e != nil {
		return nil, e
	}
	if out.Error != "" || out.Model != model || len(out.Embeddings) != len(texts) {
		return nil, ErrResultUnknown
	}
	result := make([][]float32, len(texts))
	for i, raw := range out.Embeddings {
		if len(raw) != dimension {
			return nil, ErrResultUnknown
		}
		v := make([]float32, dimension)
		var square float64
		for j, n := range raw {
			if n == nil || math.IsNaN(float64(*n)) || math.IsInf(float64(*n), 0) {
				return nil, ErrResultUnknown
			}
			v[j] = *n
			square += float64(*n) * float64(*n)
		}
		if square == 0 {
			return nil, ErrResultUnknown
		}
		result[i] = v
	}
	return result, nil
}
