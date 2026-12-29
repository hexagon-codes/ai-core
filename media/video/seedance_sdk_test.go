package video

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/hexagon-codes/ai-core/transport"
)

type arkTestRoundTrip func(*http.Request) (*http.Response, error)

func (f arkTestRoundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// 在网络出口截获真实 SDK 序列化的请求。域名和路径保留，测试不会实际访问厂商。
func TestSeedanceSDKRoutingAndRecovery(t *testing.T) {
	for _, tt := range []struct {
		name, base  string
		newProvider func(string, ...SeedanceOption) Provider
		sdk         bool
	}{
		{"volc", defaultSeedanceCNBase, NewSeedanceCN, true},
		{"byteplus", defaultSeedanceGlobalBase, NewSeedanceGlobal, true},
		{"compatible", "https://example.invalid/custom/v3", NewSeedanceCN, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var posts, gets, grants atomic.Int32
			client := &http.Client{Transport: arkTestRoundTrip(func(r *http.Request) (*http.Response, error) {
				if strings.HasPrefix(r.UserAgent(), "ark-runtime-go/") != tt.sdk {
					t.Errorf("未按端点选择 SDK，UA=%q", r.UserAgent())
				}
				if r.Header.Get("Authorization") != "Bearer key" || r.Header.Get("X-Trace-Test") != "route" {
					t.Error("厂商请求头丢失")
				}
				status := 200
				var reply string
				switch r.Method + " " + r.URL.String() {
				case "POST " + tt.base + "/contents/generations/tasks":
					if r.Header.Get("Idempotency-Key") != "original-key" {
						t.Error("创建不含原始幂等键")
					}
					var payload struct {
						Model   string
						Content []struct {
							Role string
							Type string
						}
						Audio     *bool `json:"generate_audio"`
						Duration  int
						Watermark *bool
					}
					if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || payload.Model != "approved" || len(payload.Content) != 3 || payload.Content[1].Role != "first_frame" || payload.Content[2].Role != "last_frame" || payload.Duration != 5 || payload.Audio == nil || *payload.Audio || payload.Watermark == nil || *payload.Watermark {
						t.Error("实际发送的原始参数有误", payload, err)
					}
					reply = `{"id":"task-1"}`
					if posts.Add(1) > 1 {
						status = 429
						reply = `{"error":{"code":"over_limit","message":"limit"}}`
					}
				case "GET " + tt.base + "/contents/generations/tasks/task-1":
					if r.Header.Get("Idempotency-Key") != "" {
						t.Error("原号查证不应沿用创建凭证")
					}
					reply = `{"id":"task-1","model":"approved","status":"succeeded","content":{"video_url":"https://example.invalid/out"}}`
					if gets.Add(1) == 2 {
						reply = `{"id":"wrong","model":"approved","status":"succeeded","content":{"video_url":"wrong"}}`
					}
				default:
					t.Error("请求地址错误", r.URL.String())
					status = 500
					reply = "{}"
				}
				return &http.Response{StatusCode: status, Header: http.Header{"X-Request-Id": []string{"vendor"}, "Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(reply)), Request: r}, nil
			})}
			service := func() *Service {
				opts := []SeedanceOption{SeedanceWithHTTPClient(client), SeedanceWithHeaders(map[string]string{"X-Trace-Test": "route"}), SeedanceWithModels([]string{"approved"})}
				if !tt.sdk {
					opts = append(opts, SeedanceWithBaseURL(tt.base))
				}
				return NewService(map[string]Provider{"slot": tt.newProvider("key", opts...)}, "slot")
			}
			ctx := transport.WithBeforeSendHookForAction(t.Context(), "video.submit", func(context.Context) error { grants.Add(1); return nil })
			muted := false
			r := Request{Model: "approved", ImageURL: "first", EndImageURL: "last", Prompt: "海边", Duration: 5, GenerateAudio: &muted, IdempotencyKey: "original-key", Extra: map[string]any{"model": "wrong", "content": false, "watermark": false}}
			ref, err := service().SubmitStrict(ctx, "slot", r)
			if err != nil || posts.Load() != 1 || grants.Load() != 1 {
				t.Fatal("任务未按单次创建", err, posts.Load(), grants.Load())
			}
			out, err := service().Poll(ctx, ref)
			if err != nil || !out.Done || out.TaskID != ref || out.VideoURL != "https://example.invalid/out" || tt.sdk && out.RequestID != "vendor" {
				t.Fatal("原号恢复失败", out, err)
			}
			if tt.sdk {
				if st, e := service().Poll(ctx, ref); e == nil || st.Done || st.VideoURL != "" {
					t.Fatal("错号结果被接纳", st, e)
				}
				if _, e := service().SubmitStrict(ctx, "slot", r); e == nil || posts.Load() != 2 || grants.Load() != 2 {
					t.Fatal("SDK 失败后发生重复提交", e, posts.Load(), grants.Load())
				}
			}
		})
	}
}
