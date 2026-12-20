package qdrant

import (
	"encoding/json"
	"errors"
	"github.com/hexagon-codes/ai-core/store/vector"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestDirectUUIDRoundTripAndInvalidIdentityDoesNotSend(t *testing.T) {
	const id = "18de349a-7ef6-4a41-8cea-b19d0b8586a2"
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		var payload map[string]json.RawMessage
		if e := json.NewDecoder(r.Body).Decode(&payload); e != nil {
			t.Error(e)
		}
		switch {
		case r.Method == "PUT":
			var p []struct {
				ID string `json:"id"`
			}
			_ = json.Unmarshal(payload["points"], &p)
			if len(p) != 1 || p[0].ID != id {
				t.Error("point ID changed on upsert")
			}
			_, _ = w.Write([]byte(`{"result":{"status":"completed"}}`))
		case r.URL.Path == "/collections/documents/points/delete":
			var ids []string
			_ = json.Unmarshal(payload["points"], &ids)
			if len(ids) != 1 || ids[0] != id {
				t.Error("point ID changed on deletion")
			}
			_, _ = w.Write([]byte(`{"result":{"status":"completed"}}`))
		default:
			var ids []string
			_ = json.Unmarshal(payload["ids"], &ids)
			if len(ids) != 1 || ids[0] != id {
				t.Error("point ID changed on lookup")
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"result": []any{map[string]any{"id": id, "vector": []float32{1, 2, 3}}}})
		}
	}))
	defer srv.Close()
	s := newHTTPTestStore(srv)
	s.config.PointIDStrategy = PointIDUUIDDirect
	if err := s.Add(t.Context(), []vector.Document{{ID: id, Embedding: []float32{1, 2, 3}}}); err != nil {
		t.Fatal(err)
	}
	doc, err := s.Get(t.Context(), id)
	if err != nil || doc == nil || doc.ID != id {
		t.Fatal("lookup did not preserve identity", err)
	}
	if err = s.Delete(t.Context(), []string{id}); err != nil {
		t.Fatal(err)
	}
	for _, invalid := range []string{"not-a-uuid", "18DE349A-7ef6-4a41-8cea-b19d0b8586a2", "18de349a7ef64a418ceab19d0b8586a2"} {
		if err = s.Add(t.Context(), []vector.Document{{ID: invalid, Embedding: []float32{1, 2, 3}}}); !errors.Is(err, ErrInvalidDocument) {
			t.Fatal("invalid direct ID accepted")
		}
		if _, err = s.Get(t.Context(), invalid); !errors.Is(err, ErrInvalidDocument) {
			t.Fatal("invalid lookup sent")
		}
		if err = s.Delete(t.Context(), []string{id, invalid}); !errors.Is(err, ErrInvalidDocument) {
			t.Fatal("partial delete sent")
		}
	}
	if calls != 3 {
		t.Fatalf("requests=%d, want 3", calls)
	}
}
