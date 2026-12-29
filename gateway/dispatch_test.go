package gateway

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestPreparedCompletionRequiresOriginalBindingAndBody(t *testing.T) {
	var calls, grants atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"answer","model":"m","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()
	ctx := t.Context()
	cfg := Config{Instance: "slot", Model: "m", Protocol: "openai-compatible", BaseURL: srv.URL, APIKey: "test", Client: srv.Client()}
	in := CompletionInput{Prompt: "hello", MaxTokens: 16}
	plan, err := PrepareCompletion(ctx, cfg, in)
	if err != nil || len(plan.RequestDigest) != 32 || calls.Load() != 0 {
		t.Fatalf("准备阶段不得触网: %v", err)
	}
	authorize := func(context.Context) error { grants.Add(1); return nil }
	for _, mutate := range []func(*Config, *CompletionInput){
		func(c *Config, _ *CompletionInput) { c.Instance = "other" },
		func(_ *Config, i *CompletionInput) { i.ExpectedModel = "other" },
		func(_ *Config, i *CompletionInput) { i.Prompt = "changed" },
		func(_ *Config, i *CompletionInput) { i.Stream = true },
	} {
		c, i := cfg, in
		mutate(&c, &i)
		if _, e := ExecuteCompletion(ctx, c, i, plan, authorize, nil); e == nil || calls.Load() != 0 || grants.Load() != 0 {
			t.Fatal("参数漂移不能获权")
		}
	}
	r, e := ExecuteCompletion(ctx, cfg, in, plan, authorize, nil)
	if e != nil || calls.Load() != 1 || grants.Load() != 1 || r.ResponseID != "answer" || r.Content != "ok" || len(r.ResponseDigest) != 64 {
		t.Fatalf("单次发出及回执不符: %+v %v", r, e)
	}
}

func TestQueryVideoKeepsTaskAndFileExchanges(t *testing.T) {
	var calls atomic.Int32
	const task = `{"task_id":"one","status":"Success","file_id":9007199254740993,"base_resp":{"status_code":0}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		switch r.Method + " " + r.URL.Path {
		case "POST /v1/video_generation":
			fmt.Fprint(w, `{"task_id":"one","base_resp":{"status_code":0}}`)
		case "GET /v1/query/video_generation":
			if r.URL.Query().Get("task_id") != "one" {
				t.Error("原号不符")
			}
			w.Header().Set("X-Request-Id", "query")
			fmt.Fprint(w, task)
		case "GET /v1/files/retrieve":
			if r.URL.Query().Get("file_id") != "9007199254740993" {
				t.Error("文件号不符")
			}
			w.Header().Set("X-Request-Id", "file")
			fmt.Fprint(w, `{"file":{"file_id":"9007199254740993","download_url":"v1.mp4"}}`)
		default:
			t.Error("路径不符", r.URL.Path)
		}
	}))
	defer srv.Close()
	ctx := t.Context()
	cfg := Config{Instance: "slot", Model: "MiniMax-Hailuo-2.3", Provider: "hailuo", BaseURL: srv.URL, APIKey: "test", Client: srv.Client()}
	in := MediaInput{Purpose: "video", Video: VideoRequest{Model: cfg.Model, Prompt: "云"}}
	plan, e := PrepareMedia(ctx, cfg, in)
	if e != nil || calls.Load() != 0 {
		t.Fatalf("准备阶段不得触网: %v", e)
	}
	created, e := ExecuteMedia(ctx, cfg, in, plan, func(context.Context) error { return nil })
	if e != nil || created.State != "accepted" || created.UpstreamTaskID != "one" || calls.Load() != 1 {
		t.Fatalf("创建回执: %+v %v", created, e)
	}
	got, e := QueryVideo(ctx, cfg, created.TaskRef, false)
	if e != nil || got.State != "succeeded" || calls.Load() != 3 || got.QueryTaskID != "one" || got.ReportedTaskID != "one" || got.RequestID != "query" || got.FileRequestID != "file" || got.FileID != "9007199254740993" || len(got.Exchanges) != 2 || got.ResponseDigest != digest([]byte(task)) || got.Exchanges[0].Digest != got.ResponseDigest || got.Exchanges[1].RequestID != "file" {
		t.Fatalf("查证和取文件必须独立: %+v %v", got, e)
	}
}
