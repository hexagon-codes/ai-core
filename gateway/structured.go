package gateway

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"strings"

	"github.com/hexagon-codes/ai-core/llm"
)

func (c *TextClient) completeStructured(ctx context.Context, r StructuredChatRequest) (*llm.CompletionResponse, error) {
	var schema *llm.Schema
	if json.Unmarshal(r.Schema, &schema) != nil || schema == nil || r.MaxTokens < 1 {
		return nil, ErrUnsupported
	}
	out, e := c.Complete(ctx, llm.CompletionRequest{Model: r.Model, Messages: r.Messages, MaxTokens: r.MaxTokens, Temperature: r.Temperature, ResponseFormat: &llm.ResponseFormat{Type: "json_schema", JSONSchema: &llm.ResponseFormatJSONSchema{Name: "structured_result", Schema: schema, Strict: true}}})
	if e != nil {
		return nil, e
	}
	if out == nil {
		return nil, ErrResultUnknown
	}
	normal := out.FinishReason == "stop"
	switch c.config.Protocol {
	case "gemini":
		normal = out.FinishReason == "STOP"
	case "anthropic":
		normal = out.FinishReason == "end_turn"
	}
	if out.Model != r.Model || !normal || !json.Valid([]byte(out.Content)) || strings.TrimSpace(out.Content) == "" {
		return nil, ErrResultUnknown
	}
	return out, nil
}

// AnalyzeImage 统一构造原生图文输入，提示词与响应结构由调用者指定。
func (c *TextClient) AnalyzeImage(ctx context.Context, image []byte, prompt string, r StructuredChatRequest) (*llm.CompletionResponse, error) {
	if len(image) == 0 || strings.TrimSpace(prompt) == "" || len(r.Messages) != 0 {
		return nil, ErrUnsupported
	}
	data := "data:" + http.DetectContentType(image) + ";base64," + base64.StdEncoding.EncodeToString(image)
	r.Messages = []llm.Message{{Role: llm.RoleUser, MultiContent: []llm.ContentPart{llm.NewTextPart(prompt), llm.NewImageURLPart(data, "auto")}}}
	return c.CompleteStructured(ctx, r)
}
