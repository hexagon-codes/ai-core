package qdrant

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"

	"github.com/hexagon-codes/ai-core/store/vector"
)

func TestNamedVectorProtocolRoundTrip(t *testing.T) {
	var adds, searches, gets, scrolls int
	metadata := map[string]any{"source_pair": "a:4", "source_rev": 4}
	point := map[string]any{"id": "point", "score": 0.8, "payload": map[string]any{"_original_id": "original", "source_pair": "a:4"}, "vector": map[string]any{"story": []float32{1, 2, 3}, "other": []float32{8, 9}}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]json.RawMessage
		if r.Body != nil && r.Method != "GET" {
			if e := json.NewDecoder(r.Body).Decode(&body); e != nil {
				t.Error(e)
			}
		}
		var result any
		switch r.Method + " " + r.URL.Path {
		case "GET /":
			result = map[string]any{}
		case "GET /collections/docs":
			result = map[string]any{"config": map[string]any{"params": map[string]any{"vectors": map[string]any{"story": map[string]any{"size": 3, "distance": "Cosine"}}}}, "payload_schema": map[string]any{"source_pair": map[string]any{"data_type": "keyword"}, "source_rev": map[string]any{"data_type": "integer"}}}
		case "PUT /collections/docs/points":
			adds++
			var points []struct {
				Vector  map[string][]float32 `json:"vector"`
				Payload map[string]any       `json:"payload"`
			}
			if e := json.Unmarshal(body["points"], &points); e != nil {
				t.Error(e)
			}
			if len(points) != 1 || len(points[0].Vector["story"]) != 3 {
				t.Error("named upsert lost vector")
			}
			if _, found := points[0].Payload["content"]; found {
				t.Error("metadata-only document stored content")
			}
			result = map[string]any{"status": "completed"}
		case "POST /collections/docs/points/search":
			searches++
			var v struct {
				Name   string    `json:"name"`
				Vector []float32 `json:"vector"`
			}
			if e := json.Unmarshal(body["vector"], &v); e != nil || v.Name != "story" || len(v.Vector) != 3 {
				t.Error("search did not select story")
			}
			result = []any{point}
		case "POST /collections/docs/points":
			gets++
			result = []any{point}
		case "POST /collections/docs/points/scroll":
			scrolls++
			result = map[string]any{"points": []any{point}, "next_page_offset": nil}
		default:
			t.Error("unexpected request", r.Method, r.URL.Path)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"result": result})
	}))
	defer srv.Close()
	host, portText, _ := net.SplitHostPort(srv.Listener.Addr().String())
	port, _ := strconv.Atoi(portText)
	indexes := map[string]string{"source_pair": "keyword", "source_rev": "integer"}
	s, err := New(Config{Host: host, Port: port, Collection: "docs", Dimension: 3, VectorName: "story", PayloadIndexes: indexes})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	indexes["source_pair"] = "integer"
	if err = s.ValidateCollection(t.Context()); err != nil {
		t.Fatal("caller mutated store configuration", err)
	}
	if err = s.Add(t.Context(), []vector.Document{{ID: "original", Embedding: []float32{1, 2, 3}, Metadata: metadata}}); err != nil {
		t.Fatal(err)
	}
	hits, err := s.Search(t.Context(), []float32{1, 2, 3}, 1, vector.WithEmbedding(true))
	if err != nil || len(hits) != 1 || len(hits[0].Embedding) != 3 {
		t.Fatal("search readback", err)
	}
	doc, err := s.Get(t.Context(), "original")
	if err != nil || doc == nil || len(doc.Embedding) != 3 {
		t.Fatal("get readback", err)
	}
	if err = s.Scroll(context.Background(), 2, func(docs []vector.Document) error {
		if len(docs) != 1 || len(docs[0].Embedding) != 3 {
			t.Error("scroll named readback")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if adds != 1 || searches != 1 || gets != 1 || scrolls != 1 {
		t.Fatal("incorrect round trip counts")
	}
}

func TestNamedCollectionMismatchRejectsWithoutMutation(t *testing.T) {
	for _, test := range []struct {
		name    string
		vectors any
		payload any
	}{
		{"wrong name", map[string]any{"other": map[string]any{"size": 3, "distance": "Cosine"}}, map[string]any{"scope": map[string]any{"data_type": "keyword"}}},
		{"wrong dimension", map[string]any{"story": map[string]any{"size": 4, "distance": "Cosine"}}, map[string]any{"scope": map[string]any{"data_type": "keyword"}}},
		{"wrong distance", map[string]any{"story": map[string]any{"size": 3, "distance": "Dot"}}, map[string]any{"scope": map[string]any{"data_type": "keyword"}}},
		{"wrong index", map[string]any{"story": map[string]any{"size": 3, "distance": "Cosine"}}, map[string]any{"scope": map[string]any{"data_type": "integer"}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			mutations := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != "GET" {
					mutations++
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"result": map[string]any{"config": map[string]any{"params": map[string]any{"vectors": test.vectors}}, "payload_schema": test.payload}})
			}))
			defer srv.Close()
			s := newHTTPTestStore(srv)
			s.config.VectorName = "story"
			s.config.Distance = DistanceCosine
			s.config.PayloadIndexes = map[string]string{"scope": "keyword"}
			if e := s.ValidateCollection(t.Context()); !errors.Is(e, ErrCollectionMismatch) || mutations != 0 {
				t.Fatalf("error=%v mutations=%d", e, mutations)
			}
		})
	}
}

func TestNamedReadDoesNotFallbackToAnotherVector(t *testing.T) {
	s := &Store{config: Config{VectorName: "story", Dimension: 3}}
	for _, raw := range []string{`{"other":[1,2,3]}`, `[1,2,3]`, `{"story":[1,2]}`, `null`} {
		if _, err := s.readVector(json.RawMessage(raw)); !errors.Is(err, ErrCollectionMismatch) {
			t.Fatal("wrong space accepted")
		}
	}
}
