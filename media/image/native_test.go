package image

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/hexagon-codes/ai-core/transport"
)

func TestNativeImageSDKDispatch(t *testing.T) {
	for _, tc := range []struct {
		name                string
		newProvider         func(string, NativeOptions) Provider
		prefix, path, reply string
	}{
		{"grok", NewGrok, "/v1", "/v1/images/generations", `{"data":[{"url":"https://example.invalid/grok"}]}`},
		{"openai", NewOpenAIImages, "/v1", "/v1/images/generations", `{"id":"out","created":1,"data":[{"b64_json":"YQ=="}]}`},
		{"gemini", NewGeminiImage, "", "/v1beta/models/gemini-nano-banana-3:generateContent", `{"responseId":"out","modelVersion":"gemini-nano-banana-3","candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"thought":true,"inlineData":{"mimeType":"image/png","data":"Yg=="}},{"inlineData":{"mimeType":"image/png","data":"YQ=="}}]}}]}`},
		{"seedream", NewSeedream, "/api/v3", "/api/v3/images/generations", `{"model":"doubao-seedream-5-5-261028","created":1,"data":[{"url":"https://example.invalid/img"}]}`},
		{"qwen", NewQwenImage, "/api/v1", "/api/v1/services/aigc/multimodal-generation/generation", `{"request_id":"req","output":{"choices":[{"finish_reason":"stop","message":{"content":[{"image":"https://example.invalid/img"}]}}]}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls, grants atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				if r.Method != "POST" || r.URL.Path != tc.path {
					t.Errorf("实际请求路径 %s", r.URL.Path)
				}
				var in map[string]any
				if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
					t.Error(err)
				}
				if tc.name == "gemini" {
					if in["contents"] == nil || r.Header.Get("X-Goog-Api-Key") != "test" {
						t.Error("Gemini 请求缺少内容或凭据")
					}
				} else if in["model"] == nil || r.Header.Get("Authorization") != "Bearer test" {
					t.Error("型号或凭据缺失")
				}
				if tc.name == "grok" && (in["aspect_ratio"] != "16:9" || in["resolution"] != "2k" || in["model"] != "grok-imagine-image-2.0") {
					t.Error("Grok 的画幅或清晰度丢失")
				}
				if tc.name == "openai" && (in["response_format"] != nil || in["style"] != nil) {
					t.Error("传入了旧图片协议字段")
				}
				if tc.name == "openai" && (in["safety_identifier"] != "request-safety-id" || in["user"] != nil) {
					t.Error("用户标识未写入当前 SDK 的 safety_identifier 字段")
				}
				w.Header().Set("X-Request-Id", "req")
				w.Header().Set("Content-Type", "application/json")
				switch n {
				case 1:
					fmt.Fprint(w, tc.reply)
				case 2:
					w.WriteHeader(429)
				case 3:
					fmt.Fprint(w, tc.reply+"{}")
				default:
					t.Error("重复提交")
				}
			}))
			defer srv.Close()
			p := tc.newProvider("test", NativeOptions{BaseURL: srv.URL + tc.prefix, Client: srv.Client()})
			svc := NewService(map[string]Provider{"slot": p}, "slot")
			ctx := transport.WithBeforeSendHook(t.Context(), func(context.Context) error { grants.Add(1); return nil })
			r := Request{Model: p.SupportedModels()[0], Prompt: "山川", N: 1}
			if tc.name == "openai" {
				r.UserID = "request-safety-id"
			}
			if tc.name == "grok" {
				r.Size = "2K"
				r.Ratio = "16:9"
			}
			for i := int32(1); i <= 3; i++ {
				out, e := svc.GenerateStrict(ctx, "slot", r)
				if i == 1 {
					if e != nil || out == nil || len(out.Images) != 1 || out.RequestID != "req" || out.Model != r.Model {
						t.Fatalf("生成回执不正确 %+v %v", out, e)
					}
					if (tc.name == "openai" || tc.name == "gemini") && (out.ResponseID != "out" || out.Images[0].B64JSON != "YQ==") {
						t.Fatal("回执身份或图像错误")
					}
				} else if e == nil || out != nil {
					t.Fatal("异常回执不应成功")
				}
				if grants.Load() != i || calls.Load() != i {
					t.Fatal("一次生成只应授权和创建一次", grants.Load(), calls.Load())
				}
			}
		})
	}
}

func TestSDKRetainsItemModelEvidence(t *testing.T) {
	for _, newP := range []func(string, NativeOptions) Provider{NewGrok, NewOpenAIImages} {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"model":"envelope","data":[{"model":"item","b64_json":"YQ=="},{"b64_json":"Yg=="}]}`)
		}))
		p := newP("test", NativeOptions{BaseURL: ts.URL, Client: ts.Client()})
		res, err := p.Generate(t.Context(), Request{Prompt: "test", N: 2})
		ts.Close()
		if err != nil || res.ReportedModel != "envelope" || len(res.Images) != 2 || res.Images[0].ReportedModel != "item" || res.Images[1].ReportedModel != "" {
			t.Fatal("逐张回显不能丢失或补造", res, err)
		}
	}
}
