package video

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestRunwayRoutingAndOriginalTask(t *testing.T) {
	for _, path := range []string{"/text_to_video", "/image_to_video"} {
		t.Run(path, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("X-Runway-Version") != "2024-11-06" || r.Header.Get("Authorization") != "Bearer test" {
					t.Error("协议版本或凭据缺失")
				}
				if r.Method == "POST" {
					var body map[string]any
					if e := json.NewDecoder(r.Body).Decode(&body); e != nil || body["model"] != "gen4.5" || body["ratio"] != "1280:720" || r.URL.Path != path || (body["promptImage"] != nil) != (path == "/image_to_video") {
						t.Error("创建请求错误", e)
					}
					fmt.Fprint(w, `{"id":"original"}`)
					return
				}
				if r.URL.Path != "/tasks/original" {
					t.Error("查询号不一致")
				}
				fmt.Fprint(w, `{"id":"original","status":"SUCCEEDED","output":["https://example.invalid/video.mp4"]}`)
			}))
			defer srv.Close()
			p := NewRunway("test", NativeOptions{BaseURL: srv.URL, Client: srv.Client()})
			r := Request{Model: "gen4.5", Prompt: "山水", Ratio: "16:9"}
			if path == "/image_to_video" {
				r.ImageURL = "https://example.invalid/input.png"
			}
			id, err := p.Submit(t.Context(), r)
			if err != nil {
				t.Fatal(err)
			}
			if s, e := p.Poll(t.Context(), id); e != nil || !s.Done || s.VideoURL == "" {
				t.Fatal(s, e)
			}
		})
	}
}
