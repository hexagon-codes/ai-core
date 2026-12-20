package openai

import (
	"encoding/json"
	"testing"

	"github.com/hexagon-codes/ai-core/llm"
)

// 同一型号在不同接入中可能要求不同的长度字段，不允许同时发送两个上限。
func TestChatCompletionLimitScopedToProvider(t *testing.T) {
	a, b := New("test", WithMaxCompletionTokens()), New("test")
	for _, row := range []struct {
		p    *Provider
		name string
	}{{a, "max_completion_tokens"}, {b, "max_tokens"}} {
		for _, stream := range []bool{true, false} {
			req := llm.CompletionRequest{Model: "same-id", MaxTokens: 97}
			data, e := row.p.buildRequestBody(req, stream)
			if e != nil {
				t.Fatal(e)
			}
			var body map[string]any
			if e = json.Unmarshal(data, &body); e != nil {
				t.Fatal(e)
			}
			if body[row.name] != float64(97) || (body["max_tokens"] != nil) == (body["max_completion_tokens"] != nil) {
				t.Fatalf("unexpected completion limit for %s", row.name)
			}
		}
	}
}
