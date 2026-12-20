package video

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestSubmitStrictKeepsExactInstanceAndLegacyFallback(t *testing.T) {
	first := &mockVideoProvider{name: "same", models: []string{"shared"}, submitID: "original"}
	other := &mockVideoProvider{name: "same", models: []string{"shared", "other"}, submitID: "other"}
	s := NewService(map[string]Provider{"a": first, "b": other}, "b")
	for _, in := range []struct{ instance, model string }{{"", "shared"}, {"missing", "shared"}, {"a", "other"}, {"a", ""}} {
		if _, err := s.SubmitStrict(t.Context(), in.instance, Request{Model: in.model, Prompt: "story"}); err == nil {
			t.Fatal("invalid strict route accepted")
		}
	}
	if first.submitCall != 0 || other.submitCall != 0 {
		t.Fatal("invalid route emitted a submission")
	}
	id, err := s.SubmitStrict(t.Context(), "a", Request{Model: "shared", Prompt: "story"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.Poll(t.Context(), id); err != nil {
		t.Fatal(err)
	}
	if first.submitCall != 1 || first.pollCall != 1 || other.submitCall != 0 {
		t.Fatal("wrong instance")
	}
	if _, err = s.Submit(t.Context(), "missing", Request{Model: "other", Prompt: "story"}); err != nil || other.submitCall != 1 {
		t.Fatal("legacy route changed")
	}
}

func TestSeedanceNativeSpecificationsAndAudioPresence(t *testing.T) {
	for _, state := range []string{"unset", "false", "true", "legacy-true"} {
		t.Run(state, func(t *testing.T) {
			var got map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
					t.Error(err)
				}
				_, _ = w.Write([]byte(`{"id":"task"}`))
			}))
			defer srv.Close()
			request := Request{Model: "native", Prompt: "test", Resolution: "720p", Ratio: "9:16", Duration: 6,
				Extra: map[string]any{"model": "wrong", "content": []any{}, "resolution": "wrong", "ratio": "wrong", "duration": 99}}
			if state == "legacy-true" {
				request.WithAudio = true
			} else if state != "unset" {
				on := state == "true"
				request.GenerateAudio = &on
			}
			provider := NewSeedanceCN("local", SeedanceWithBaseURL(srv.URL), SeedanceWithHTTPClient(srv.Client()))
			if _, err := provider.Submit(context.Background(), request); err != nil {
				t.Fatal(err)
			}
			if got["model"] != "native" || got["resolution"] != "720p" || got["ratio"] != "9:16" || got["duration"] != float64(6) || len(got["content"].([]any)) != 1 {
				t.Fatal("frozen fields were not preserved")
			}
			if _, ok := got["output"]; ok {
				t.Fatal("native fields must be top-level")
			}
			audio, exists := got["generate_audio"]
			if state == "unset" {
				if exists {
					t.Fatal("unset audio was sent")
				}
			} else if !exists || audio != (state == "true" || state == "legacy-true") {
				t.Fatal("audio state lost")
			}
		})
	}
}
