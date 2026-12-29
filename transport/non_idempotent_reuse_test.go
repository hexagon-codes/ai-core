package transport

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestNonIdempotentRetainsPoolWithoutReplayingAcceptedBody(t *testing.T) {
	for _, tc := range []struct {
		name string
		body []byte
	}{
		{"JSON body", []byte(`{"prompt":"test"}`)},
		{"nil body", nil},
		{"empty body", []byte{}},
	} {
		t.Run(tc.name, func(t *testing.T) { checkNonIdempotentReuse(t, tc.body) })
	}
}

func checkNonIdempotentReuse(t *testing.T, body []byte) {
	var submits atomic.Int32
	var warmAddress string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if r.URL.Path == "/warm" {
			warmAddress = r.RemoteAddr
			_, _ = w.Write([]byte("ok"))
			return
		}
		if submits.Add(1) == 1 {
			if r.RemoteAddr != warmAddress {
				t.Error("submission did not reuse the warmed connection")
			}
			conn, _, err := w.(http.Hijacker).Hijack()
			if err != nil {
				t.Error(err)
				return
			}
			_ = conn.Close()
			return
		}
		_, _ = w.Write([]byte("unexpected replay"))
	}))
	defer srv.Close()
	client := srv.Client()
	resp, err := client.Get(srv.URL + "/warm")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	ctx := WithOperationSafety(context.Background(), OperationSafetyNonIdempotent)
	resp, err = Do(ctx, Request{URL: srv.URL + "/submit", Body: body, Client: client,
		SetHeaders: func(r *http.Request) { r.Header.Set("Idempotency-Key", "one-attempt") }})
	if resp != nil {
		_ = resp.Body.Close()
	}
	if err == nil || submits.Load() != 1 {
		t.Fatalf("err=%v submissions=%d, want unknown result and one accepted body", err, submits.Load())
	}
}

func TestNonIdempotentRedirectDoesNotIssueAnotherRequest(t *testing.T) {
	for _, status := range []int{301, 302, 303, 307, 308} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests.Add(1)
				if r.URL.Path == "/start" {
					w.Header().Set("Location", "/again")
					w.WriteHeader(status)
					return
				}
			}))
			defer srv.Close()
			ctx := WithOperationSafety(context.Background(), OperationSafetyNonIdempotent)
			resp, err := Do(ctx, Request{URL: srv.URL + "/start", Body: []byte("test"), Client: srv.Client()})
			if resp != nil {
				_ = resp.Body.Close()
			}
			if err == nil || requests.Load() != 1 {
				t.Fatalf("err=%v requests=%d", err, requests.Load())
			}
		})
	}
}
