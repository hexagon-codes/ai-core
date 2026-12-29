package image

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media"
)

func TestAsyncCompatibleImageProvider(t *testing.T) {
	var gotSubmitPath, gotPollPath, gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		switch r.Method {
		case http.MethodPost:
			gotSubmitPath = r.URL.Path
			_, _ = w.Write([]byte(`{"data":{"task_id":"task_1"}}`))
		case http.MethodGet:
			gotPollPath = r.URL.Path
			_, _ = w.Write([]byte(`{"data":{"status":"succeeded","image_url":"https://cdn.example/out.png"}}`))
		default:
			t.Fatalf("unexpected method %s", r.Method)
		}
	}))
	defer srv.Close()

	p := NewAsyncCompatible("key", CompatibleConfig{
		Name:             "image-gateway",
		BaseURL:          srv.URL,
		SubmitPath:       "/submit",
		PollPathTemplate: "/tasks/{task_id}",
		Models:           []string{"midjourney-v7", "ideogram-v3", "recraft-v3", "stable-image-ultra"},
	}).(*compatibleProvider)
	taskID, err := p.Submit(context.Background(), Request{Prompt: "test"})
	if err != nil {
		t.Fatal(err)
	}
	st, err := p.Poll(context.Background(), taskID)
	if err != nil {
		t.Fatal(err)
	}
	if gotSubmitPath != "/submit" || gotPollPath != "/tasks/task_1" || gotAuth != "Bearer key" {
		t.Fatalf("unexpected request submit=%q poll=%q auth=%q", gotSubmitPath, gotPollPath, gotAuth)
	}
	if st.State != media.TaskSucceeded || st.Result == nil || st.Result.Images[0].URL == "" {
		t.Fatalf("unexpected status: %+v", st)
	}
}

func TestOpenAICompatibleImageNetworkPolicyBlocksPrivateBaseURL(t *testing.T) {
	providers := []struct {
		name string
		p    Provider
	}{
		{
			name: "dalle",
			p: NewOpenAIDallEWithOptions("key", "http://127.0.0.1:1",
				OpenAICompatWithNetworkPolicy(llm.NetworkPolicy{AllowHTTP: true})),
		},
		{
			name: "zhipu",
			p: NewZhipuCogViewWithOptions("key", "http://127.0.0.1:1",
				OpenAICompatWithNetworkPolicy(llm.NetworkPolicy{AllowHTTP: true})),
		},
		{
			name: "generic",
			p: NewOpenAICompatibleWithOptions("generic-image", "key", "http://127.0.0.1:1", []string{"m"},
				OpenAICompatWithNetworkPolicy(llm.NetworkPolicy{AllowHTTP: true})),
		},
	}
	for _, tt := range providers {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tt.p.Generate(context.Background(), Request{Prompt: "x"})
			if err == nil {
				t.Fatal("NetworkPolicy should block private baseURL")
			}
			if !errors.Is(err, llm.ErrNetworkPolicy) {
				t.Fatalf("expected ErrNetworkPolicy, got %v", err)
			}
		})
	}
}

// 单实例延长不应改变其他通道，非正值不得关闭现有时限。
func TestOpenAICompatTimeoutPerInstance(t *testing.T) {
	makeProvider := func(opts ...OpenAICompatOption) *openAICompatProvider {
		return NewOpenAICompatibleWithOptions("demo", "unused", "http://localhost/v1", []string{"image"}, opts...).(*openAICompatProvider)
	}
	extended := makeProvider(OpenAICompatWithTimeout(4 * time.Minute))
	if extended.timeout != 4*time.Minute {
		t.Fatal("custom timeout not applied")
	}
	for _, p := range []*openAICompatProvider{makeProvider(), makeProvider(OpenAICompatWithTimeout(0)), makeProvider(OpenAICompatWithTimeout(-time.Second))} {
		if p.timeout != 2*time.Minute {
			t.Fatal("default timeout changed")
		}
	}
}

func TestAsyncImageOriginalReceipt(t *testing.T) {
	const original = "9007199254740993"
	for _, kind := range []string{"有效", "错号", "缺图"} {
		t.Run(kind, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == "POST" {
					var body map[string]any
					if json.NewDecoder(r.Body).Decode(&body) != nil || body["model"] != "m" || body["prompt"] != "keep" || body["idempotency_key"] != "original" {
						t.Error("扩展覆盖了冻结参数")
					}
					fmt.Fprint(w, `{"id":9007199254740993}`)
					return
				}
				id, url := original, "https://example.invalid/asset"
				if kind == "错号" {
					id = "other"
				}
				if kind == "缺图" {
					url = ""
				}
				fmt.Fprintf(w, `{"id":%q,"status":"success","url":%q}`, id, url)
			}))
			defer ts.Close()
			p := NewAsyncCompatible("key", CompatibleConfig{Name: "compat", BaseURL: ts.URL, Models: []string{"m"}, SubmitPath: "i", PollPathTemplate: "i/{task_id}"})
			id, err := p.Submit(t.Context(), Request{Model: "m", Prompt: "keep", IdempotencyKey: "original", Extra: map[string]any{"model": "wrong", "prompt": "other", "idempotency_key": "other"}})
			if err != nil || id != original {
				t.Fatal("任务号失真", id, err)
			}
			s, e := p.Poll(t.Context(), id)
			if kind == "有效" {
				if e != nil || s.Result == nil {
					t.Fatal(s, e)
				}
			} else if e == nil || s.Result != nil {
				t.Fatal("缺图或错号仍返回成功", s, e)
			}
		})
	}
}
