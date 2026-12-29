package image

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/hexagon-codes/ai-core/media"
)

func TestFluxSubmitPoll(t *testing.T) {
	var gotSubmitPath, gotPollPath, gotKey string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotKey = r.Header.Get("x-key")
		switch r.Method {
		case http.MethodPost:
			gotSubmitPath = r.URL.Path
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("decode submit: %v", err)
			}
			if body["prompt"] == "" || body["width"] == nil || body["height"] == nil {
				t.Fatalf("unexpected body: %+v", body)
			}
			_, _ = w.Write([]byte(`{"id":"flux_123"}`))
		case http.MethodGet:
			gotPollPath = r.URL.Path
			_, _ = w.Write([]byte(`{"id":"flux_123","status":"Ready","result":{"sample":"https://cdn.example/flux.png"}}`))
		default:
			t.Fatalf("unexpected method %s", r.Method)
		}
	}))
	defer srv.Close()

	p := NewFlux("key", FluxWithBaseURL(srv.URL)).(*fluxProvider)
	taskID, err := p.Submit(context.Background(), Request{Model: "flux-pro-1.1", Prompt: "forest", Size: "1280x720"})
	if err != nil {
		t.Fatal(err)
	}
	st, err := p.Poll(context.Background(), taskID)
	if err != nil {
		t.Fatal(err)
	}
	if gotSubmitPath != "/flux-pro-1.1" || gotPollPath != "/get_result" || gotKey != "key" {
		t.Fatalf("unexpected request submit=%q poll=%q key=%q", gotSubmitPath, gotPollPath, gotKey)
	}
	if st.State != media.TaskSucceeded || st.Result == nil || st.Result.Images[0].URL == "" {
		t.Fatalf("unexpected status: %+v", st)
	}
}

func TestFluxOriginalIDAndRequiredAsset(t *testing.T) {
	for _, item := range []struct {
		reply string
		ok    bool
	}{
		{`{"id":9007199254740993,"status":"Ready","result":{"sample":"a"}}`, true},
		{`{"id":9007199254740992,"status":"Ready","result":{"sample":"b"}}`, false},
		{`{"id":"9007199254740993","data":{"id":"another"},"status":"Ready","image_url":"b"}`, false},
		{`{"id":"9007199254740993","status":"Ready"}`, false},
	} {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte(item.reply)) }))
		st, e := NewFlux("key", FluxWithBaseURL(ts.URL)).Poll(t.Context(), "flux-2-pro:9007199254740993")
		ts.Close()
		if item.ok != (e == nil) || item.ok != (st.Result != nil) {
			t.Fatal("原任务或成片校验错误", item.reply, st, e)
		}
	}
}
