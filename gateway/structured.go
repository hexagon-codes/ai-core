package gateway

import (
	"context"
	"encoding/json"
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
