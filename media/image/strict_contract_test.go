package image

import "testing"

func TestGenerateStrictDoesNotFallback(t *testing.T) {
	a := &mockImageProvider{name: "same", models: []string{"shared"}, result: &Result{Model: "shared"}}
	b := &mockImageProvider{name: "same", models: []string{"other"}, result: &Result{Model: "other"}}
	s := NewService(map[string]Provider{"a": a, "b": b}, "b")
	for _, v := range []struct{ instance, model string }{{"", "shared"}, {"missing", "shared"}, {"a", "other"}, {"a", ""}} {
		if _, err := s.GenerateStrict(t.Context(), v.instance, Request{Model: v.model, Prompt: "test"}); err == nil {
			t.Fatal("invalid route accepted")
		}
	}
	if a.calls != 0 || b.calls != 0 {
		t.Fatal("invalid route invoked provider")
	}
	if _, err := s.GenerateStrict(t.Context(), "a", Request{Model: "shared", Prompt: "test"}); err != nil || a.calls != 1 || b.calls != 0 {
		t.Fatal("strict selection failed")
	}
	if _, err := s.Generate(t.Context(), "missing", Request{Model: "other", Prompt: "test"}); err != nil || b.calls != 1 {
		t.Fatal("legacy fallback changed")
	}
}
