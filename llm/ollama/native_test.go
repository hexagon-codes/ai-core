package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/hexagon-codes/ai-core/llm"
)

// 接收端仅核对单次协议、原始身份和图文输入，不代表真实模型效果。
func TestNativeMediaContract(t *testing.T) {
	posts := 0
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/tags":
			fmt.Fprint(w, `{"models":[{"name":"m","model":"m","digest":"digest","remote_host":"remote"}]}`)
		case "/api/embed":
			posts++
			var wire struct {
				Model   string
				Input   struct{ Image []byte }
				Options struct {
					NumCtx int `json:"num_ctx"`
				}
			}
			if json.NewDecoder(r.Body).Decode(&wire) != nil || wire.Model != "m" || string(wire.Input.Image) != "image" || wire.Options.NumCtx != 4096 {
				t.Error("图文请求未保真")
			}
			fmt.Fprint(w, `{"model":"m","embeddings":[[1,0]]}`)
		case "/api/chat":
			posts++
			var wire struct {
				Think    *bool
				Format   map[string]any
				Messages []struct{ Images [][]byte }
			}
			if json.NewDecoder(r.Body).Decode(&wire) != nil || wire.Think == nil || *wire.Think || wire.Format["type"] != "object" || len(wire.Messages) != 1 || len(wire.Messages[0].Images) != 1 || string(wire.Messages[0].Images[0]) != "image" {
				t.Error("图片或输出结构丢失")
			}
			fmt.Fprint(w, `{"model":"m","done":true,"done_reason":"stop","message":{"role":"assistant","content":"{}"}}`)
		default:
			t.Error("意外动作", r.URL.Path)
		}
	}))
	defer ts.Close()
	p := New(WithBaseURL(ts.URL), WithHTTPClient(ts.Client()))
	m, e := p.InspectModel(t.Context(), "m")
	if e != nil || m.Digest != "digest" || m.RemoteHost != "remote" {
		t.Fatal(m, e)
	}
	v, e := p.EmbedMedia(t.Context(), MediaEmbeddingRequest{Model: "m", Image: []byte("image"), Dimension: 2, ContextTokens: 4096})
	if e != nil || len(v) != 2 || v[0] != 1 {
		t.Fatal(v, e)
	}
	off := false
	r, e := p.CompleteStructured(t.Context(), StructuredChatRequest{Model: "m", MaxTokens: 10, Think: &off, Schema: json.RawMessage(`{"type":"object"}`), Messages: []llm.Message{{Role: llm.RoleUser, MultiContent: []llm.ContentPart{llm.NewImageURLPart("data:image/png;base64,aW1hZ2U=", "auto")}}}})
	if e != nil || r.Model != "m" || r.Content != "{}" || posts != 2 {
		t.Fatal(r, e, posts)
	}
}

func TestNativeMediaRejectsInvalidEvidence(t *testing.T) {
	for _, raw := range []string{`{"model":"other","embeddings":[[1,0]]}`, `{"model":"m","embeddings":[[0,0]]}`, `{"model":"m","embeddings":[[null,1]]}`, `{"model":"m","embeddings":[[1]]}`, `{"model":"m","embeddings":[[1,0]]} {}`} {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, raw) }))
		p := New(WithBaseURL(ts.URL), WithHTTPClient(ts.Client()))
		if v, e := p.EmbedMedia(t.Context(), MediaEmbeddingRequest{Model: "m", Text: "query", Dimension: 2}); e == nil || v != nil {
			t.Error("无效回执被接受", raw, v, e)
		}
		ts.Close()
	}
}

func TestNativeMediaUnknownDoesNotReplay(t *testing.T) {
	posts := 0
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { posts++; w.WriteHeader(http.StatusServiceUnavailable) }))
	defer ts.Close()
	p := New(WithBaseURL(ts.URL), WithHTTPClient(ts.Client()))
	_, err := p.EmbedMedia(context.Background(), MediaEmbeddingRequest{Model: "m", Text: "query", Dimension: 2})
	if !errors.Is(err, ErrResultUnknown) || posts != 1 {
		t.Fatal("未明结果重复发送", posts, err)
	}
}

// 批量向量的输入顺序与回包顺序一致，同一批次只发出一次请求。
func TestNativeBatchKeepsPositions(t *testing.T) {
	calls := 0
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		var request struct {
			Model string
			Input []string
		}
		if json.NewDecoder(r.Body).Decode(&request) != nil || request.Model != "m" || len(request.Input) != 2 || request.Input[0] != "first" || request.Input[1] != "second" {
			t.Error("批量输入身份丢失")
		}
		fmt.Fprint(w, `{"model":"m","embeddings":[[1,0],[0,1]]}`)
	}))
	defer ts.Close()
	p := New(WithBaseURL(ts.URL), WithHTTPClient(ts.Client()))
	vectors, err := p.EmbedVerified(t.Context(), "m", []string{"first", "second"}, 2)
	if err != nil || calls != 1 || len(vectors) != 2 || vectors[0][0] != 1 || vectors[1][1] != 1 {
		t.Fatal("批量回执不符", vectors, err, calls)
	}
}
