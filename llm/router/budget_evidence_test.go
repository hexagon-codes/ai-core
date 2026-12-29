package router_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/llm/openai"
	"github.com/hexagon-codes/ai-core/llm/router"
)

func TestBudgetAndUsagePresence(t *testing.T) {
	for _, tc := range []struct {
		k, u   string
		max    int
		budget float64
	}{
		{"normal", `{"prompt_tokens":100,"completion_tokens":50,"total_tokens":150}`, 100, 1},
		{"only-total", `{"total_tokens":150}`, 100, 1},
		{"only-input", `{"prompt_tokens":100,"total_tokens":150}`, 100, 1},
		{"explicit-zero", `{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}`, 100, 1},
		{"unknown", `{}`, 100, 1},
		{"negative", `{}`, -4000, 0.000000001},
		{"omitted", `{"prompt_tokens":5,"completion_tokens":1000,"total_tokens":1005}`, 0, 0.003},
		{"bounded", `{}`, 1000, 0.003},
	} {
		t.Run(tc.k, func(t *testing.T) {
			calls := 0
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var m map[string]any
				calls++
				if json.NewDecoder(r.Body).Decode(&m) != nil || m["max_tokens"] != float64(tc.max) {
					t.Error("实际输出上限不符")
				}

				fmt.Fprintf(w, `{"model":"gpt-4o","id":"a","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":%s}`, tc.u)
			}))
			p := openai.New("test", openai.WithBaseURL(ts.URL), openai.WithHTTPClient(ts.Client()))
			s := router.NewSmartRouter(router.New().Register("o", p))
			s.RegisterProfile("gpt-4o", &router.ModelProfile{InputCostPerMillion: 2, OutputCostPerMillion: 5})
			rc := (&router.RoutingContext{}).WithMaxCost(tc.budget)
			for _, m := range p.Models() {
				if m.ID != "gpt-4o" {
					rc.Constraints.ExcludedModels = append(rc.Constraints.ExcludedModels, m.ID)
				}
			}
			_, d, e := s.CompleteWithRouting(context.Background(), llm.CompletionRequest{Model: "gpt-4o", MaxTokens: tc.max, Messages: []llm.Message{{Role: llm.RoleUser, Content: "some test"}}}, rc)
			defer ts.Close()
			if tc.max <= 0 || tc.k == "bounded" {
				if d != nil || e == nil || calls != 0 {
					t.Fatal("无有效预算上限仍发出请求", d, e, calls)
				}
				return
			}
			if d == nil || e != nil || calls != 1 {
				t.Fatal("有效上限未正常发出", d, e, calls)
			}
			v := s.GetRoutingHistory()[0]
			if v.ActualCostKnown != (tc.k == "normal" || tc.k == "explicit-zero") {
				t.Fatal("部分用量被认作完整成本", v)
			}
		})
	}
}

func TestTokenBreakdownPresence(t *testing.T) {
	for _, tc := range []struct {
		input, output, total *int
		complete             bool
	}{
		{new(4), nil, nil, false}, {nil, new(2), nil, false}, {nil, nil, new(6), false}, {new(4), new(2), new(7), false},
		{new(4), new(0), nil, true}, {new(0), new(2), new(2), true}, {new(0), new(0), new(0), true},
	} {
		var r llm.CompletionResponse
		r.SetTokenUsage(tc.input, tc.output, tc.total)
		if r.UsageIncomplete == tc.complete || r.UsageReceipt == nil {
			t.Fatal("分项缺失和显式零被混淆", r.Usage)
		}
	}
}
