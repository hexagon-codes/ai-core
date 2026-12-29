package gateway

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"testing/iotest"
)

type directoryTransport struct {
	status int
	body   io.ReadCloser
}

func (d directoryTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return &http.Response{StatusCode: d.status, Body: d.body}, nil
}

type directoryBody struct {
	io.Reader
	closes int
}

func (b *directoryBody) Close() error {
	b.closes++
	return io.ErrClosedPipe
}

func TestDiscoverModelsClosesBodyWithoutChangingResult(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		reader io.Reader
		want   *DirectoryError
	}{
		{"success", http.StatusOK, strings.NewReader(`{"data":[{"id":"model-a"}]}`), nil},
		{"rejected", http.StatusForbidden, strings.NewReader("denied"), &DirectoryError{Code: "discovery_rejected", Status: http.StatusForbidden}},
		{"read error", http.StatusOK, iotest.ErrReader(io.ErrUnexpectedEOF), &DirectoryError{Code: "discovery_invalid"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := &directoryBody{Reader: tc.reader}
			client := &http.Client{Transport: directoryTransport{status: tc.status, body: body}}
			got, err := DiscoverModels(t.Context(), Config{BaseURL: "https://example.invalid", Client: client})
			if body.closes != 1 {
				t.Fatalf("响应体关闭了 %d 次，期望 1 次", body.closes)
			}
			if tc.want == nil {
				if err != nil || len(got.Models) != 1 || got.Models[0].ID != "model-a" {
					t.Fatalf("目录结果异常：%+v，错误：%v", got, err)
				}
				return
			}
			var problem *DirectoryError
			if !errors.As(err, &problem) || *problem != *tc.want {
				t.Fatalf("目录错误为 %v，期望 %+v", err, *tc.want)
			}
		})
	}
}
