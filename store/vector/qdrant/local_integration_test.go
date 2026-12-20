package qdrant

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"net"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/hexagon-codes/ai-core/store/vector"
)

// TestNamedQdrantLocalIntegration 只在显式提供的本机服务中创建一次性集合。
// 固定短向量是协议夹具，不验证真实嵌入模型或语义质量。
func TestNamedQdrantLocalIntegration(t *testing.T) {
	addr := os.Getenv("HEXEYE_QDRANT_TEST_ADDR")
	if addr == "" {
		t.Skip("HEXEYE_QDRANT_TEST_ADDR required for local Qdrant verification")
	}
	host, portText, err := net.SplitHostPort(addr)
	ip := net.ParseIP(host)
	if err != nil || ip == nil || !ip.IsLoopback() {
		t.Fatal("explicit loopback test service required")
	}
	port, err := strconv.Atoi(portText)
	if err != nil {
		t.Fatal("invalid test port")
	}
	nonce := make([]byte, 8)
	if _, err = rand.Read(nonce); err != nil {
		t.Fatal(err)
	}
	name := "aicore_named_contract_" + hex.EncodeToString(nonce)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	s, err := New(Config{Host: host, Port: port, Collection: name, Dimension: 3, VectorName: "story", PointIDStrategy: PointIDUUIDDirect, CreateCollection: true, PayloadIndexes: map[string]string{"scope": "keyword", "revision": "integer"}})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if _, err := s.doRequest(ctx, "DELETE", "/collections/"+name, nil); err != nil {
			t.Error("test collection cleanup failed", err)
		}
	})
	const first = "d5326254-31cd-4e29-86bb-b03ff719f15a"
	const second = "16de74f1-cdba-42f8-adcf-4f4d7bf99e74"
	if err = s.Add(ctx, []vector.Document{
		{ID: first, Embedding: []float32{1, 0, 0}, Metadata: map[string]any{"scope": "allowed:3", "revision": 3}},
		{ID: second, Embedding: []float32{0, 1, 0}, Metadata: map[string]any{"scope": "other:4", "revision": 4}},
	}); err != nil {
		t.Fatal(err)
	}
	exists, err := s.Exists(ctx, []string{first, second, "9c659fe2-d939-42d1-81cf-1212d0db2375"})
	if err != nil || !exists[first] || !exists[second] || exists["9c659fe2-d939-42d1-81cf-1212d0db2375"] {
		t.Fatal("batch point existence failed", err)
	}
	got, err := s.Get(ctx, first)
	if err != nil || got == nil || got.ID != first || len(got.Embedding) != 3 {
		t.Fatal("named point get failed", err)
	}
	hits, err := s.Search(ctx, []float32{1, 0, 0}, 2, vector.WithEmbedding(true), vector.WithFilter(map[string]any{"scope": []string{"allowed:3"}}))
	if err != nil || len(hits) != 1 || hits[0].ID != first || len(hits[0].Embedding) != 3 {
		t.Fatal("named filtered search failed", err)
	}
	count := 0
	if err = s.Scroll(ctx, 2, func(docs []vector.Document) error {
		for _, doc := range docs {
			if len(doc.Embedding) != 3 {
				return errors.New("named scroll lost embedding")
			}
			count++
		}
		return nil
	}); err != nil || count != 2 {
		t.Fatal("named scroll failed", err)
	}
	if err = s.Delete(ctx, []string{first}); err != nil {
		t.Fatal(err)
	}
	if got, err = s.Get(ctx, first); err != nil || got != nil {
		t.Fatal("deleted point remained", err)
	}
	exists, err = s.Exists(ctx, []string{first, second})
	if err != nil || exists[first] || !exists[second] {
		t.Fatal("batch existence did not preserve exact deletion", err)
	}
	wrong := *s
	wrong.config = s.config
	wrong.config.Dimension = 4
	if err = wrong.ValidateCollection(ctx); !errors.Is(err, ErrCollectionMismatch) {
		t.Fatal("mismatched collection accepted")
	}
	wrong.config = s.config
	wrong.config.PayloadIndexes = map[string]string{"scope": "integer"}
	if err = wrong.ValidateCollection(ctx); !errors.Is(err, ErrCollectionMismatch) {
		t.Fatal("mismatched payload index accepted")
	}
}
