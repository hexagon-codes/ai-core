package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// 本地协议回放只验证网关的请求路径和回执规则，不能替代真实厂商核验。
func TestProtocolBoundCompletion(t *testing.T) {
	const response = `{"id":"resp_1","object":"response","model":"m","status":"completed","output":[{"type":"message","role":"assistant","id":"msg_1","status":"completed","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}}`
	const gemini = `{"responseId":"gem","modelVersion":"m","candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1,"totalTokenCount":3}}`
	for _, row := range []struct {
		protocol, path, header, body string
		stream                       bool
	}{
		{"anthropic", "/messages", "x-api-key", `{"id":"msg","model":"m","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":1}}`, false},
		{"gemini", "/models/m:generateContent", "x-goog-api-key", gemini, false},
		{"openai-responses", "/responses", "Authorization", response, false},
		{"gemini", "/models/m:streamGenerateContent", "x-goog-api-key", "data: " + gemini + "\n\n", true},
		{"anthropic", "/messages", "x-api-key", `event: message_start
data: {"type":"message_start","message":{"id":"msg","model":"m","usage":{"input_tokens":2}}}

event: content_block_delta
data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"ok"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

event: message_stop
data: {"type":"message_stop"}

`, true},
		{"openai-responses", "/responses", "Authorization", "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + response + "}\n\n", true},
	} {
		t.Run(fmt.Sprint(row.protocol, "-", row.stream), func(t *testing.T) {
			var sent atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				sent.Add(1)
				var fields struct {
					Reasoning struct{ Effort string }
					Thinking  struct{ Type string }
				}
				if err := json.NewDecoder(r.Body).Decode(&fields); err != nil {
					t.Error(err)
				}
				if row.protocol == "openai-responses" && fields.Reasoning.Effort != "none" || row.protocol == "anthropic" && fields.Thinking.Type != "disabled" {
					t.Error("思考控制未按实际调用协议发送")
				}
				if r.URL.Path != "/v1"+row.path || r.Header.Get(row.header) == "" {
					t.Errorf("调用路径或鉴权不符 %s", r.URL.Path)
				}
				w.Header().Set("Content-Type", "application/json")
				if row.stream {
					w.Header().Set("Content-Type", "text/event-stream")
				}
				fmt.Fprint(w, row.body)
			}))
			defer server.Close()
			cfg := Config{Protocol: row.protocol, Instance: "test", APIKey: "test", Model: "m", BaseURL: server.URL + "/v1", Client: server.Client()}
			in := CompletionInput{Stream: row.stream, Prompt: "hello", MaxTokens: 16}
			if row.protocol != "gemini" {
				in.ReasoningEffort = "none"
			}
			plan, e := PrepareCompletion(t.Context(), cfg, in)
			if e != nil || sent.Load() != 0 {
				t.Fatalf("准备 %v", e)
			}
			other := cfg
			other.Protocol = "openai-compatible"
			before := func(context.Context) error { return nil }
			if _, e = ExecuteCompletion(t.Context(), other, in, plan, before, nil); e == nil || sent.Load() != 0 {
				t.Fatal("不得换协议")
			}
			res, e := ExecuteCompletion(t.Context(), cfg, in, plan, before, nil)
			if e != nil || sent.Load() != 1 || res.Content != "ok" || res.ConfirmedModel != "m" || res.FinishReason != "stop" || res.Usage == nil || res.Usage.PromptTokens == nil || *res.Usage.PromptTokens != 2 {
				t.Fatalf("终态不符 %v %+v", e, res)
			}
		})
	}
}

func TestNativeDirectoryAuthentication(t *testing.T) {
	for _, protocol := range []string{"gemini", "anthropic"} {
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/prefix/models" || r.Header.Get("Authorization") != "" {
				t.Error("目录前缀或鉴权方式错误")
			}
			if protocol == "gemini" && r.Header.Get("x-goog-api-key") == "test" {
				if r.URL.Query().Get("pageToken") == "next&key" {
					fmt.Fprint(w, `{"models":[{"name":"models/n","displayName":"模型"}]}`)
				} else {
					fmt.Fprint(w, `{"models":[{"name":"models/m","displayName":"模型"}],"nextPageToken":"next&key"}`)
				}
			} else if protocol == "anthropic" && r.Header.Get("x-api-key") == "test" && r.Header.Get("anthropic-version") != "" {
				if r.URL.Query().Get("after_id") == "m" {
					fmt.Fprint(w, `{"data":[{"id":"n"}]}`)
				} else {
					fmt.Fprint(w, `{"data":[{"id":"m"}],"has_more":true,"last_id":"m"}`)
				}
			} else {
				http.Error(w, "", 403)
			}
		}))
		cfg := Config{Protocol: protocol, Client: s.Client(), APIKey: "test", BaseURL: s.URL + "/prefix"}
		data, e := DiscoverModels(t.Context(), cfg)
		s.Close()
		if e != nil || len(data.Models) != 2 || data.Models[0].ID != "m" || data.Models[1].ID != "n" {
			t.Errorf("目录 %s 错误 %v", protocol, e)
		}
	}
	if !strings.HasSuffix(messagesRoot("https://ws-demo.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"), "/apps/anthropic/v1") || messagesRoot("https://example.org/prefix/v1") != "https://example.org/prefix/v1" {
		t.Error("根路径不符")
	}
}
