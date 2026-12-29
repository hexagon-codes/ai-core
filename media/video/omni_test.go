package video

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestOmniSDKPolling(t *testing.T) {
	var calls, polls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Goog-Api-Key") != "key" {
			t.Error("缺少实际授权头")
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Request-Id", "header")
		switch r.Method {
		case "POST":
			if r.URL.Path != "/v1beta/interactions" {
				t.Error("提交路径", r.URL.Path)
			}
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body["model"] != omniModel || body["background"] != true || body["store"] != true {
				t.Error("创建参数未冻结", err)
			}
			if calls.Add(1) > 1 {
				w.WriteHeader(429)
				return
			}
			fmt.Fprint(w, `{"id":"task","status":"in_progress"}`)
		case "GET":
			if r.URL.Path != "/v1beta/interactions/task" {
				t.Error("未查原号", r.URL.Path)
			}
			if polls.Add(1) == 1 {
				fmt.Fprint(w, `{"id":"else","status":"completed"}`)
				return
			}
			fmt.Fprint(w, `{"id":"task","model":"gemini-omni-1.2-flash","status":"completed","steps":[{"type":"model_output","content":[{"type":"video","mime_type":"video/mp4","data":"YQ=="}]}]}`)
		default:
			t.Error("非预期方法")
		}
	}))
	defer server.Close()
	p := NewGeminiOmni("key", NativeOptions{Client: server.Client(), BaseURL: server.URL})
	svc := NewService(map[string]Provider{"omni": p}, "omni")
	r := Request{Model: omniModel, Prompt: "远景"}
	id, err := svc.SubmitStrict(t.Context(), "omni", r)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = svc.Poll(t.Context(), id); err == nil {
		t.Fatal("接受了其他任务回执")
	}
	st, err := svc.Poll(t.Context(), id)
	if err != nil || st.TaskID != id || !st.Done || string(st.VideoBytes) != "a" || st.RequestID != "header" {
		t.Fatal("未恢复内联视频", st, err)
	}
	if _, err = svc.SubmitStrict(t.Context(), "omni", r); err == nil || calls.Load() != 2 {
		t.Fatal("重复创建或误认成功", err)
	}
}
