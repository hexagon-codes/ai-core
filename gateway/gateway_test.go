package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/hexagon-codes/ai-core/llm"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestStructuredCallUsesSameContract(t *testing.T) {
	for _, protocol := range []string{"ollama", "openai-compatible"} {
		t.Run(protocol, func(t *testing.T) {
			calls := 0
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				var body map[string]any
				if json.NewDecoder(r.Body).Decode(&body) != nil || body["model"] != "m" {
					t.Error("型号丢失")
				}
				messages, ok := body["messages"].([]any)
				if !ok || len(messages) != 1 {
					t.Fatal("消息丢失")
				}
				first := messages[0].(map[string]any)
				w.Header().Set("Content-Type", "application/json")
				if protocol == "ollama" {
					if first["images"] == nil || body["format"] == nil {
						t.Error("图像或结构约束丢失")
					}
					fmt.Fprint(w, `{"model":"m","done":true,"done_reason":"stop","message":{"role":"assistant","content":"{}"}}`)
				} else {
					if first["content"] == nil || body["response_format"] == nil {
						t.Error("图像或结构约束丢失")
					}
					fmt.Fprint(w, `{"id":"a","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"{}"},"finish_reason":"stop"}]}`)
				}
			}))
			defer ts.Close()
			c, e := NewText(Config{Protocol: protocol, BaseURL: ts.URL, Model: "m", APIKey: "test", Client: ts.Client()})
			if e != nil {
				t.Fatal(e)
			}
			req := StructuredChatRequest{Model: "m", MaxTokens: 9, Schema: []byte(`{"type":"object"}`), Messages: []llm.Message{{Role: llm.RoleUser, MultiContent: []llm.ContentPart{llm.NewTextPart("test"), llm.NewImageURLPart("data:image/png;base64,aW1hZ2U=", "auto")}}}}
			out, e := c.CompleteStructured(t.Context(), req)
			if e != nil || out.Model != "m" || out.Content != "{}" || calls != 1 {
				t.Fatal(out, e, calls)
			}
			req.Model = "other"
			if _, e = c.CompleteStructured(t.Context(), req); !errors.Is(e, ErrUnsupported) || calls != 1 {
				t.Fatal("错误型号被发送")
			}
		})
	}
}

func TestGeminiMediaUsesSDKWithoutReplay(t *testing.T) {
	for _, code := range []int{200, 503} {
		t.Run(fmt.Sprint(code), func(t *testing.T) {
			calls := 0
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				var b map[string]any
				if json.NewDecoder(r.Body).Decode(&b) != nil {
					t.Fatal("报文无效")
				}
				raw, _ := json.Marshal(b)
				if !strings.Contains(string(raw), "inlineData") || !strings.Contains(string(raw), "aW1hZ2U=") {
					t.Error("图片未发送", string(raw))
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(code)
				if code == 200 {
					fmt.Fprint(w, `{"embeddings":[{"values":[1,0]}]}`)
				} else {
					fmt.Fprint(w, `{"error":{"code":503,"message":"unavailable","status":"UNAVAILABLE"}}`)
				}
			}))
			defer ts.Close()
			c, e := NewText(Config{Protocol: "gemini", Model: "embedding-model", BaseURL: ts.URL, APIKey: "test", Client: ts.Client()})
			if e != nil {
				t.Fatal(e)
			}
			v, e := c.EmbedMedia(context.Background(), MediaEmbeddingRequest{Model: "embedding-model", Image: []byte("image"), Dimension: 2})
			if (e == nil) != (code == 200) || calls != 1 || code == 200 && (len(v) != 2 || v[0] != 1) {
				t.Fatal(v, e, calls)
			}
		})
	}
}

// 固定型号不能因内置目录而换路，默认调用遇到未明错误只能发一次。
func TestBindingAndSinglePhysicalSend(t *testing.T) {
	calls := 0
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls++; w.WriteHeader(503) }))
	defer ts.Close()
	c, e := NewText(Config{Protocol: "openai-compatible", Model: "chosen", BaseURL: ts.URL, APIKey: "test", Client: ts.Client()})
	if e != nil {
		t.Fatal(e)
	}
	models := c.Models()
	if len(models) != 1 || models[0].ID != "chosen" || models[0].PricingKnown {
		t.Fatal("目录或定价不符", models)
	}
	if _, e = c.Complete(t.Context(), llm.CompletionRequest{Model: "other", Messages: []llm.Message{{Role: llm.RoleUser, Content: "x"}}}); e == nil || calls != 0 {
		t.Fatal("错误型号外发")
	}
	if _, e = c.Complete(t.Context(), llm.CompletionRequest{Model: "chosen", MaxTokens: 8, Messages: []llm.Message{{Role: llm.RoleUser, Content: "x"}}}); e == nil || calls != 1 {
		t.Fatal("重复发送", calls, e)
	}
}

// 未映射参考图的兼容协议必须在创建前拒绝，不能退化成文生图。
func TestCompatibleImageReferenceStopsBeforeSend(t *testing.T) {
	calls := 0
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls++ }))
	defer ts.Close()
	_, err := GenerateImage(t.Context(), Config{Protocol: "openai-compatible", Model: "chosen", Instance: "channel", BaseURL: ts.URL, APIKey: "test", Client: ts.Client()}, ImageRequest{Model: "chosen", Prompt: "保留参考画面", ImageURL: "https://example.invalid/reference.png", N: 1})
	if !errors.Is(err, ErrUnsupported) || calls != 0 {
		t.Fatal("参考图丢失后仍调用模型", calls, err)
	}
}
