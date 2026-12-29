package video

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hexagon-codes/ai-core/media"
)

// 直接运行真实客户端，只在隔离接收端注入不能向收费渠道发送的异常响应。
func TestGrokOfficialVideoProtocol(t *testing.T) {
	var submits, polls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer key" {
			t.Error("授权头错误")
		}
		switch r.Method + " " + r.URL.Path {
		case "POST /v1/videos/generations":
			if submits.Add(1) > 1 {
				w.WriteHeader(503)
				return
			}
			var in struct {
				Model      string
				Image      struct{ URL string }
				Resolution string
			}
			if e := json.NewDecoder(r.Body).Decode(&in); e != nil || in.Model != "grok-imagine-video-1.5" || in.Image.URL != "frame" || in.Resolution != "720p" {
				t.Error("Grok 请求错误", e)
			}
			fmt.Fprint(w, `{"request_id":"original"}`)
		case "GET /v1/videos/original":
			switch polls.Add(1) {
			case 1:
				w.WriteHeader(http.StatusAccepted)
			case 2:
				fmt.Fprint(w, `{"request_id":"another","status":"done","video":{"url":"wrong"}}`)
			case 3:
				fmt.Fprint(w, `{"status":"done","video":{"url":"blocked","respect_moderation":false}}`)
			case 4:
				fmt.Fprint(w, `{"status":"done","video":{"url":"output","duration":8,"resolution":"720p"}}`)
			}
		default:
			t.Errorf("不允许回退到其他路径 %s", r.URL.Path)
		}
	}))
	defer srv.Close()
	opts := NativeOptions{BaseURL: srv.URL + "/v1", Client: srv.Client()}
	service := func() *Service { return NewService(map[string]Provider{"slot": NewGrok("key", opts)}, "slot") }
	r := Request{Model: "grok-imagine-video-1.5", Prompt: "山水", ImageURL: "frame", Resolution: "720P", IdempotencyKey: "business-id"}
	id, e := service().SubmitStrict(t.Context(), "slot", r)
	if e != nil {
		t.Fatal(e)
	}
	if st, e := service().Poll(t.Context(), id); e != nil || st.State != media.TaskRunning || st.Done {
		t.Fatal("空 202 应保持运行", st, e)
	}
	if st, e := service().Poll(t.Context(), id); e == nil || st.Done || st.VideoURL != "" {
		t.Fatal("接受了错误任务", st, e)
	}
	if st, e := service().Poll(t.Context(), id); e != nil || st.State != media.TaskFailed || st.VideoURL != "" || st.Billed != nil {
		t.Fatal("不可交付结果或计费推断错误", st, e)
	}
	if st, e := service().Poll(t.Context(), id); e != nil || st.VideoURL != "output" || st.Usage == nil || st.Usage.OutputSeconds == nil || *st.Usage.OutputSeconds != 8 || st.Usage.InputSeconds != nil {
		t.Fatal(st, e)
	}
	if _, e := service().SubmitStrict(t.Context(), "slot", r); e == nil || submits.Load() != 2 {
		t.Fatal("失败后重复提交", e)
	}
}

func TestHailuoVersionAndFileReceipts(t *testing.T) {
	var creates, files atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method + " " + r.URL.Path {
		case "POST /v1/video_generation":
			creates.Add(1)
			fmt.Fprint(w, `{"task_id":"one","base_resp":{"status_code":0}}`)
		case "GET /v1/query/video_generation":
			if r.URL.Query().Get("task_id") != "one" {
				t.Error("原号丢失")
			}
			w.Header().Set("X-Request-Id", "query")
			fmt.Fprint(w, `{"task_id":"one","status":"Success","file_id":9007199254740993,"base_resp":{"status_code":0}}`)
		case "GET /v1/files/retrieve":
			if r.URL.Query().Get("file_id") != "9007199254740993" {
				t.Error("文件号精度丢失")
			}
			w.Header().Set("X-Request-Id", "file")
			if files.Add(1) == 1 {
				fmt.Fprint(w, `{"file":{"file_id":"9007199254740992","download_url":"wrong"}}`)
				return
			}
			fmt.Fprint(w, `{"file":{"file_id":"9007199254740993","download_url":"v1.mp4"}}`)
		case "POST /v2/video_generation":
			creates.Add(1)
			var in struct {
				Content []struct {
					Type string
					Role string
				}
				Ratio string
			}
			if e := json.NewDecoder(r.Body).Decode(&in); e != nil || len(in.Content) != 2 || in.Content[1].Role != "first_frame" || in.Ratio != "adaptive" {
				t.Error("H3 首帧映射错误", e)
			}
			fmt.Fprint(w, `{"task_id":"two"}`)
		case "GET /v2/query/video_generation/two":
			fmt.Fprint(w, `{"task":{"id":"two","status":"succeeded","modality":"video","content":{"url":"h3.mp4"},"usage":{"input_seconds":0,"output_seconds":7.5}}}`)
		default:
			t.Error("错误的海螺路径", r.URL.Path)
		}
	}))
	defer srv.Close()
	service := func() *Service {
		return NewService(map[string]Provider{"slot": NewHailuo("key", NativeOptions{BaseURL: srv.URL, Client: srv.Client()})}, "slot")
	}
	ctx := t.Context()
	partial, e := service().SubmitAndWait(ctx, "slot", Request{Model: "MiniMax-Hailuo-2.3", Prompt: "云"}, time.Millisecond)
	if e == nil || partial.Done || partial.VideoURL != "" || partial.FileID != "9007199254740993" || partial.RequestID != "query" || partial.FileRequestID != "file" {
		t.Fatal("文件错号时应保留恢复线索", partial, e)
	}
	if st, e := service().Poll(ctx, partial.TaskID); e != nil || st.VideoURL != "v1.mp4" || creates.Load() != 1 {
		t.Fatal("没有按海螺原号恢复", st, e)
	}
	ref, e := service().SubmitStrict(ctx, "slot", Request{Model: "MiniMax-H3", Prompt: "云", ImageURL: "frame"})
	if e != nil {
		t.Fatal(e)
	}
	st, e := service().Poll(ctx, ref)
	if e != nil || st.VideoURL != "h3.mp4" || files.Load() != 2 || creates.Load() != 2 || st.Usage == nil || st.Usage.InputSeconds == nil || *st.Usage.InputSeconds != 0 || st.Usage.OutputSeconds == nil || *st.Usage.OutputSeconds != 7.5 {
		t.Fatal("H3 不能走旧版取文件路径", st, e)
	}
}

func TestHappyHorseRoutingAndUsage(t *testing.T) {
	for _, mode := range []string{"t2v", "i2v", "r2v"} {
		t.Run(mode, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Method + " " + r.URL.Path {
				case "POST /api/v1/services/aigc/video-generation/video-synthesis":
					if r.Header.Get("X-DashScope-Async") != "enable" {
						t.Error("缺少百炼异步头")
					}
					var in struct {
						Model string
						Input struct {
							Media []struct {
								Type string
								URL  string
							}
						}
					}
					if e := json.NewDecoder(r.Body).Decode(&in); e != nil || in.Model != "happyhorse-1.1-"+mode {
						t.Error("模型映射错误", e)
					}
					items := in.Input.Media
					if mode == "t2v" && len(items) != 0 || mode == "i2v" && (len(items) != 1 || items[0].Type != "first_frame") || mode == "r2v" && (len(items) != 2 || items[1].URL != "b" || items[1].Type != "reference_image") {
						t.Error("首帧或参考图语义错误")
					}
					fmt.Fprint(w, `{"output":{"task_id":"task","task_status":"PENDING"}}`)
				case "GET /api/v1/tasks/task":
					fmt.Fprint(w, `{"request_id":"poll","output":{"task_id":"task","task_status":"SUCCEEDED","video_url":"asset"},"usage":{"duration":5,"output_video_duration":4.8,"input_video_duration":0}}`)
				default:
					t.Error("百炼路径错误", r.URL.Path)
				}
			}))
			defer srv.Close()
			p := NewHappyHorse("key", NativeOptions{BaseURL: srv.URL + "/api/v1", Client: srv.Client()})
			r := Request{Model: "happyhorse-1.1-" + mode, Prompt: "海边"}
			if mode == "i2v" {
				r.ImageURL = "a"
			} else if mode == "r2v" {
				r.ReferenceImages = []string{"a", "b"}
			}
			ref, e := p.Submit(t.Context(), r)
			if e != nil {
				t.Fatal(e)
			}
			if st, e := p.Poll(t.Context(), ref); e != nil || st.VideoURL != "asset" || st.RequestID != "poll" || st.Usage == nil || st.Usage.OutputSeconds == nil || *st.Usage.OutputSeconds != 4.8 {
				t.Fatal(st, e)
			}
		})
	}
}

func TestKlingFourOriginalTask(t *testing.T) {
	var n atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method + " " + r.URL.Path {
		case "POST /image-to-video/kling-4.0":
			var body struct{ Contents []struct{ Type string } }
			if e := json.NewDecoder(r.Body).Decode(&body); e != nil || len(body.Contents) != 3 || body.Contents[1].Type != "first_frame" || body.Contents[2].Type != "last_frame" {
				t.Error("可灵帧映射错误", e)
			}
			fmt.Fprint(w, `{"code":0,"data":{"id":"mine"}}`)
		case "GET /tasks":
			if r.URL.Query().Get("task_ids") != "mine" {
				t.Error("未按原号查")
			}
			if n.Add(1) == 1 {
				fmt.Fprint(w, `{"code":0,"data":[{"id":"other","status":"succeeded","outputs":[{"type":"video","url":"wrong"}]}]}`)
				return
			}
			fmt.Fprint(w, `{"code":0,"data":[{"id":"other","status":"failed"},{"id":"mine","status":"succeeded","outputs":[{"type":"cover","url":"cover"},{"type":"video","url":"mine.mp4"}]}]}`)
		default:
			t.Error("可灵路径错误", r.URL.Path)
		}
	}))
	defer srv.Close()
	p := NewKling("token", "", KlingWithBaseURL(srv.URL+"/v1"))
	ref, e := p.Submit(t.Context(), Request{Prompt: "转场", Model: "kling-4.0", ImageURL: "a", EndImageURL: "b"})
	if e != nil {
		t.Fatal(e)
	}
	if st, e := p.Poll(t.Context(), ref); e == nil || st.VideoURL != "" {
		t.Fatal("误收其他任务视频")
	}
	if st, e := p.Poll(t.Context(), ref); e != nil || st.VideoURL != "mine.mp4" || !st.Done {
		t.Fatal(st, e)
	}
}

func TestReferencesNeverDowngradeToText(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { t.Error("不能丢弃参考图并发送纯文本请求") }))
	defer ts.Close()
	for _, p := range []Provider{NewVidu("test", ViduWithBaseURL(ts.URL)), NewZhipuCogVideoX("test", ts.URL), NewCompatible("test", CompatibleConfig{Name: "gateway", BaseURL: ts.URL, Models: []string{"m"}})} {
		svc := NewService(map[string]Provider{"slot": p}, "slot")
		if _, err := svc.SubmitStrict(t.Context(), "slot", Request{Model: p.SupportedModels()[0], Prompt: "甲", ReferenceImages: []string{"a", "b"}}); err == nil {
			t.Error(p.Name(), "未拒绝不支持的参考图")
		}
	}
}

func TestKlingTypedOptionsTakePrecedence(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		if e := json.NewDecoder(r.Body).Decode(&b); e != nil {
			t.Error(e)
		}
		for k, want := range map[string]string{"external_task_id": "original", "image": "first", "image_tail": "last", "sound": "off", "duration": "5", "prompt": "text", "model_name": "kling-v3", "vendor_extra": "value"} {
			if b[k] != want {
				t.Errorf("字段 %s 发生漂移 %v", k, b[k])
			}
		}
		fmt.Fprint(w, `{"code":0,"data":{"task_id":"one"}}`)
	}))
	defer ts.Close()
	audio := false
	_, e := NewKling("key", "", KlingWithBaseURL(ts.URL)).Submit(t.Context(), Request{Prompt: "text", ImageURL: "first", EndImageURL: "last", Duration: 5, GenerateAudio: &audio, IdempotencyKey: "original", Model: "kling-v3", Extra: map[string]any{"model_name": "other", "image": "other", "image_tail": "other", "duration": 9, "sound": "on", "prompt": "other", "external_task_id": "other", "vendor_extra": "value"}})
	if e != nil {
		t.Fatal(e)
	}
}
