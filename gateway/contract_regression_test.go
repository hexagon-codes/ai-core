package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/hexagon-codes/ai-core/llm"
)

// 只在回环端验证协议。原生结束标记、结构约束与图片必须同时保留。
func TestStructuredProviderEvidence(t *testing.T) {
	for _, p := range []string{"gemini", "anthropic", "qwen", "ark", "openai-compatible", "deepseek"} {
		t.Run(p, func(t *testing.T) {
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				raw, _ := io.ReadAll(r.Body)
				if !strings.Contains(string(raw), "AQID") || !strings.Contains(string(raw), "caption") {
					t.Error("缺少图片或结构约束")
				}
				w.Header().Set("Content-Type", "application/json")
				switch p {
				case "gemini":
					fmt.Fprint(w, `{"modelVersion":"v","candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"{\"caption\":\"ok\"}"}]}}]}`)
				case "anthropic":
					fmt.Fprint(w, `{"id":"id","model":"v","stop_reason":"end_turn","content":[{"type":"text","text":"{\"caption\":\"ok\"}"}]}`)
				default:
					fmt.Fprint(w, `{"id":"id","model":"v","choices":[{"message":{"content":"{\"caption\":\"ok\"}"},"finish_reason":"stop"}]}`)
				}
				if calls == 2 {
					fmt.Fprint(w, ` {"error":"failure"}`)
				}
			}))
			defer srv.Close()
			c, err := NewText(Config{Protocol: p, APIKey: "test", BaseURL: srv.URL, Model: "v", Client: srv.Client()})
			if err != nil {
				t.Fatal(err)
			}
			req := StructuredChatRequest{Model: "v", Schema: []byte(`{"type":"object","properties":{"caption":{"type":"string"}},"required":["caption"]}`), Messages: []llm.Message{{Role: llm.RoleUser, MultiContent: []llm.ContentPart{llm.NewTextPart("read"), llm.NewImageURLPart("data:image/png;base64,AQID", "auto")}}}, MaxTokens: 64}
			out, err := c.CompleteStructured(t.Context(), req)
			if err != nil || out.Content != `{"caption":"ok"}` {
				t.Fatal(out, err)
			}
			if out, err = c.CompleteStructured(t.Context(), req); err == nil || out != nil || calls != 2 {
				t.Fatal("尾随错误文档不能当作成功", calls, out, err)
			}
		})
	}
}

func TestCloudBindingBeforePhysicalSend(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "unrelated")
	sends := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sends++
		if r.Header.Get("Authorization") != "" {
			t.Error("错误继承环境凭据")
		}
		fmt.Fprint(w, `{"model":"m","data":[{"index":0,"embedding":[1,0]}]}`)
	}))
	defer srv.Close()
	cfg := Config{Protocol: "openai-compatible", Instance: "chosen", BaseURL: srv.URL, Model: "m", Client: srv.Client()}
	if c, e := NewText(cfg); e == nil || c != nil {
		t.Fatal("未绑定凭据")
	}
	cfg.Anonymous = true
	c, e := NewText(cfg)
	if e != nil {
		t.Fatal(e)
	}
	if _, e = c.EmbedVerified(t.Context(), []string{"one"}, 2); e != nil || sends != 1 {
		t.Fatal(sends, e)
	}
	cfg.APIKey = "test"
	cfg.Anonymous = false
	cfg.Model = "gpt-image-2.6-flare"
	cfg.Provider = "openai-images"
	if _, e = GenerateImage(t.Context(), cfg, ImageRequest{Model: "gpt-image-2.6-sunburst", Prompt: "p", N: 1}); !errors.Is(e, ErrUnsupported) {
		t.Fatal(e)
	}
	cfg.Model = "grok-imagine-video-1.5"
	cfg.Provider = "grok-video"
	if _, e = SubmitVideo(t.Context(), cfg, VideoRequest{Model: "grok-imagine-video-1.5-lite", Prompt: "p"}); !errors.Is(e, ErrUnsupported) || sends != 1 {
		t.Fatal(sends, e)
	}
}

func TestGeminiIndependentItemsOneBatch(t *testing.T) {
	for _, status := range []string{"ok", "partial", "busy", "misbound"} {
		t.Run(status, func(t *testing.T) {
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				var body struct {
					Requests []struct {
						Content struct{ Parts []struct{ Text string } }
					}
				}
				if json.NewDecoder(r.Body).Decode(&body) != nil || len(body.Requests) != 3 || body.Requests[2].Content.Parts[0].Text != "three" {
					t.Error("必须发送三条独立内容")
				}
				w.Header().Set("Content-Type", "application/json")
				switch status {
				case "busy":
					w.WriteHeader(503)
					fmt.Fprint(w, `{"error":{"code":503,"message":"busy","status":"UNAVAILABLE"}}`)
				case "partial":
					fmt.Fprint(w, `{"embeddings":[{"values":[1,0]}]}`)
				case "misbound":
					fmt.Fprint(w, `{"model":"other","embeddings":[{"values":[1,0]},{"values":[0,1]},{"values":[1,1]}]}`)
				default:
					fmt.Fprint(w, `{"embeddings":[{"values":[1,0]},{"values":[0,1]},{"values":[1,1]}]}`)
				}
			}))
			defer srv.Close()
			c, e := NewText(Config{Protocol: "gemini", APIKey: "test", BaseURL: srv.URL, Model: "m", Client: srv.Client()})
			if e != nil {
				t.Fatal(e)
			}
			v, e := c.EmbedVerified(context.Background(), []string{"one", "two", "three"}, 2)
			if calls != 1 {
				t.Fatal("发生重复发送", calls)
			}
			if status == "ok" {
				if e != nil || len(v) != 3 || v[1][1] != 1 {
					t.Fatal(v, e)
				}
			} else if v != nil || !errors.Is(e, ErrResultUnknown) {
				t.Fatal("误判批次结果", v, e)
			}
		})
	}
}
