package openai

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestEmbeddingBatchEvidence(t *testing.T) {
	for _, tc := range []struct {
		rows  string
		valid bool
	}{
		{`[{"index":1,"embedding":[2]},{"index":0,"embedding":[0]}]`, true},
		{`[{"index":0,"embedding":[2]},{"index":0,"embedding":[1]}]`, false},
		{`[{"embedding":[2]},{"index":1,"embedding":[1]}]`, false},
		{`[{"index":0,"embedding":[null]},{"index":1,"embedding":[1]}]`, false},
		{`[{"index":0,"embedding":[1,2]},{"index":1,"embedding":[1]}]`, false},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintf(w, `{"model":"test-embedding","data":%s}`, tc.rows)
		}))
		p := New("test", WithBaseURL(srv.URL))
		v, err := p.EmbedVerified(t.Context(), "test-embedding", []string{"甲", "乙"}, 1)
		srv.Close()
		if tc.valid {
			if err != nil || len(v) != 2 || v[0][0] != 0 || v[1][0] != 2 {
				t.Fatalf("合法乱序或零值被改变 %v", err)
			}
		} else if err == nil || len(v) > 0 {
			t.Error("无效批次仍被采用")
		}
	}
}

func TestExplicitZeroAndMissingUsage(t *testing.T) {
	p := New("test")
	for _, v := range []string{`{"total_tokens":0}`, `{}`, `null`, `{"total_tokens":null}`} {
		var raw openAIResponse
		if err := json.Unmarshal([]byte(`{"usage":`+v+`}`), &raw); err != nil {
			t.Fatal(err)
		}
		if (p.parseResponse(&raw).UsageReceipt != nil) != (v == `{"total_tokens":0}`) {
			t.Errorf("无法区分缺失与零值 %s", v)
		}
	}
}
