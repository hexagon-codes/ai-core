package video

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/hexagon-codes/ai-core/media"
)

func TestWanFramesAndOriginalReceipt(t *testing.T) {
	var creates, polls atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test" {
			t.Error("凭据缺失")
		}
		if r.Method == http.MethodPost {
			if r.URL.Path != "/api/v1/services/aigc/video-generation/video-synthesis" || r.Header.Get("X-DashScope-Async") != "enable" {
				t.Error("未使用万相异步协议")
			}
			var body struct {
				Model      string
				Input      struct{ Media []struct{ Type, URL string } }
				Parameters struct {
					Resolution string
					Audio      *bool
				}
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Error(err)
			}
			if creates.Add(1) > 1 {
				w.WriteHeader(503)
				return
			}
			frames := body.Input.Media
			if len(frames) != 2 || frames[0].Type != "first_frame" || frames[1].Type != "last_frame" || frames[0].URL != "first" || frames[1].URL != "last" || body.Parameters.Audio == nil || *body.Parameters.Audio || body.Parameters.Resolution != "720P" {
				t.Error("帧顺序、清晰度或显式静音丢失")
			}
			fmt.Fprint(w, `{"output":{"task_id":"original","task_status":"PENDING"}}`)
			return
		}
		if r.URL.Path != "/api/v1/tasks/original" || r.Method != "GET" {
			t.Error("未按原号查询")
		}
		switch polls.Add(1) {
		case 1:
			fmt.Fprint(w, `{"output":{"task_id":"original","task_status":"RUNNING"}}`)
		case 2:
			fmt.Fprint(w, `{"output":{"task_id":"other","task_status":"SUCCEEDED","video_url":"wrong"}}`)
		case 3:
			fmt.Fprint(w, `{"output":{"task_id":"original","task_status":"SUCCEEDED"}}`)
		case 4:
			fmt.Fprint(w, `{"request_id":"poll4","output":{"task_id":"original","task_status":"SUCCEEDED","video_url":"https://example.invalid/ok.mp4"}}`)
		}
	}))
	defer s.Close()
	p := NewWan("test", NativeOptions{BaseURL: s.URL + "/api/v1", Client: s.Client()})
	ctx := t.Context()
	audio := false
	r := Request{Model: "wan2.7-i2v", Prompt: "海浪", ImageURL: "first", EndImageURL: "last", GenerateAudio: &audio, Resolution: "720p"}
	ref, err := p.Submit(ctx, r)
	if err != nil || ref != "original" {
		t.Fatal("未受理", err)
	}
	if st, e := p.Poll(ctx, ref); e != nil || st.Done || st.State != media.TaskRunning {
		t.Fatal(st, e)
	}
	for range 2 {
		if st, e := p.Poll(ctx, ref); e == nil || st.Done || st.VideoURL != "" {
			t.Fatal("误收冲突或缺少视频的回执")
		}
	}
	if st, e := p.Poll(ctx, ref); e != nil || !st.Done || st.VideoURL != "https://example.invalid/ok.mp4" || st.RequestID != "poll4" {
		t.Fatal(st, e)
	}
	if _, e := p.Submit(ctx, Request{Model: "wan2.7-t2v", Prompt: "海浪"}); e == nil || creates.Load() != 2 {
		t.Fatal("异常提交被重复发出")
	}
}
