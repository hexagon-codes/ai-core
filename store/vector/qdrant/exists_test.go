package qdrant

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestExistsBatchDoesNotRetrieveVectorAndPreservesRequestedIDs(t *testing.T) {
	const first = "78c98461-f9a3-41c9-9189-6d898e8484be"
	const second = "32c37488-a7bd-4a44-8f01-5a16d4a323dd"
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var in struct {
			IDs     []string `json:"ids"`
			Payload bool     `json:"with_payload"`
			Vector  bool     `json:"with_vector"`
		}
		if r.Method != "POST" || r.URL.Path != "/collections/documents/points" || json.NewDecoder(r.Body).Decode(&in) != nil {
			t.Error("unexpected retrieve request")
			http.Error(w, "invalid fixture", 400)
			return
		}
		if in.Payload || in.Vector || len(in.IDs) != 2 || in.IDs[0] != first || in.IDs[1] != second {
			t.Error("batch requested material or changed point IDs")
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"result": []any{map[string]any{"id": second}}})
	}))
	defer server.Close()
	store := newHTTPTestStore(server)
	store.config.PointIDStrategy = PointIDUUIDDirect
	if got, err := store.Exists(t.Context(), nil); err != nil || len(got) != 0 {
		t.Fatal("empty lookup failed", err)
	}
	got, err := store.Exists(t.Context(), []string{first, second, first})
	if err != nil || len(got) != 2 || got[first] || !got[second] {
		t.Fatal("batch existence mapping failed", err)
	}
	if _, err = store.Exists(t.Context(), []string{first, "invalid-identity"}); !errors.Is(err, ErrInvalidDocument) {
		t.Fatal("partial invalid lookup sent", err)
	}
	if calls.Load() != 1 {
		t.Fatal("lookup was not batched", calls.Load())
	}
}

func TestExistsEncodedIDsDoNotRequireOriginalPayload(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			IDs []json.RawMessage `json:"ids"`
		}
		if json.NewDecoder(r.Body).Decode(&in) != nil {
			t.Error("invalid request")
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"result": []any{map[string]any{"id": in.IDs[0]}}})
	}))
	defer server.Close()
	for _, strategy := range []PointIDStrategy{PointIDUUIDv8, PointIDLegacyHash31} {
		t.Run(string(strategy), func(t *testing.T) {
			store := newHTTPTestStore(server)
			store.config.PointIDStrategy = strategy
			got, err := store.Exists(t.Context(), []string{"long-logical-id-to-preserve-precision", "absent"})
			if err != nil || !got["long-logical-id-to-preserve-precision"] || got["absent"] {
				t.Fatal("encoded point ID precision or mapping lost", err)
			}
		})
	}
}
