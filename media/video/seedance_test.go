package video

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/hexagon-codes/ai-core/media"
)

func TestSeedanceExactIntegerReference(t *testing.T) {
	const original = "9007199254740993"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			_, _ = w.Write([]byte(`{"data":{"task_id":9007199254740993}}`))
			return
		}
		if r.URL.Path != "/contents/generations/tasks/"+original {
			t.Error("query changed the task id")
		}
		_, _ = w.Write([]byte(`{"id":9007199254740993,"status":"running"}`))
	}))
	defer server.Close()
	provider := NewSeedanceCN("test", SeedanceWithBaseURL(server.URL))
	id, err := provider.Submit(context.Background(), Request{Prompt: "station"})
	if err != nil || id != original {
		t.Fatalf("incorrect id %q: %v", id, err)
	}
	state, err := provider.Poll(context.Background(), id)
	// 查询路径和任务号必须逐位保留，未返回的请求号保持未知。
	if err != nil || state.TaskID != original || state.RequestID != "" {
		t.Fatalf("incorrect task %q or request %q: %v", state.TaskID, state.RequestID, err)
	}
}

func TestSeedanceGlobalSubmitPoll(t *testing.T) {
	var gotSubmitPath, gotPollPath, gotModel, gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		switch {
		case r.Method == http.MethodPost:
			gotSubmitPath = r.URL.Path
			var body struct {
				Model   string           `json:"model"`
				Content []map[string]any `json:"content"`
				Output  map[string]any   `json:"output"`
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("decode submit: %v", err)
			}
			gotModel = body.Model
			if len(body.Content) != 2 {
				t.Fatalf("content blocks = %+v", body.Content)
			}
			_, _ = w.Write([]byte(`{"id":"cgt_123","status":"queued"}`))
		case r.Method == http.MethodGet:
			gotPollPath = r.URL.Path
			_, _ = w.Write([]byte(`{"id":"cgt_123","request_id":"req_1","model":"dreamina-seedance-2-0-260128","status":"succeeded","content":{"video_url":"https://cdn.example/video.mp4","cover_url":"https://cdn.example/cover.jpg"}}`))
		default:
			t.Fatalf("unexpected method %s", r.Method)
		}
	}))
	defer srv.Close()

	p := NewSeedanceGlobal("key", SeedanceWithBaseURL(srv.URL)).(*seedanceProvider)
	taskID, err := p.Submit(context.Background(), Request{
		Prompt:   "ocean",
		ImageURL: "https://example.com/first.png",
		Duration: 5,
		Ratio:    "16:9",
	})
	if err != nil {
		t.Fatal(err)
	}
	if taskID != "cgt_123" {
		t.Fatalf("taskID = %q", taskID)
	}
	st, err := p.Poll(context.Background(), taskID)
	if err != nil {
		t.Fatal(err)
	}
	if gotSubmitPath != "/contents/generations/tasks" || gotPollPath != "/contents/generations/tasks/cgt_123" {
		t.Fatalf("unexpected paths: submit=%q poll=%q", gotSubmitPath, gotPollPath)
	}
	if gotAuth != "Bearer key" || !strings.HasPrefix(gotModel, "dreamina-seedance") {
		t.Fatalf("auth/model mismatch auth=%q model=%q", gotAuth, gotModel)
	}
	if st.RequestID != "req_1" || st.State != media.TaskSucceeded || !st.Done || st.VideoURL == "" || st.CoverURL == "" {
		t.Fatalf("unexpected status: %+v", st)
	}
}

func TestSeedanceCapabilitiesAreRegional(t *testing.T) {
	p := NewDoubaoSeedanceCN("key").(*seedanceProvider)
	rows := p.Capabilities()
	if len(rows) == 0 {
		t.Fatal("expected capabilities")
	}
	found := false
	for _, feature := range rows[0].Features {
		if feature == "region:cn" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected cn region feature: %+v", rows[0].Features)
	}
}

func TestSeedanceCompatiblePollIntegrity(t *testing.T) {
	for _, tc := range []struct {
		body    string
		invalid bool
	}{
		{`{"id":"another","status":"succeeded","video_url":"other"}`, true},
		{`{"id":"same","data":{"task_id":"other"},"status":"running"}`, true},
		{`{"id":"same","status":"succeeded"}`, true},
		{`{"id":"same","status":"not_found"}`, false},
		{`{"task_id":"same","status":"task_not_found"}`, false},
	} {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte(tc.body)) }))
		p := NewSeedanceCN("test", SeedanceWithBaseURL(ts.URL))
		st, e := p.Poll(t.Context(), "same")
		ts.Close()
		if (e != nil) != tc.invalid || st.Done || st.State.Terminal() || st.VideoURL != "" {
			t.Fatalf("错号、缺件或未查到任务不能交付或终止 %+v %v", st, e)
		}
	}
}
