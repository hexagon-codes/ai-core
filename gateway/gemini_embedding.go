package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strings"
	"sync/atomic"

	"github.com/hexagon-codes/ai-core/transport"
	"google.golang.org/genai"
)

// 官方 SDK 经公共出站层发出，SDK 与传输层均禁止重放推理请求。
type embeddingDispatch struct {
	config Config
	sent   atomic.Bool
}

func (d *embeddingDispatch) RoundTrip(req *http.Request) (*http.Response, error) {
	if !d.sent.CompareAndSwap(false, true) {
		return nil, errors.New("gateway: repeated embedding dispatch")
	}
	body, err := io.ReadAll(req.Body)
	_ = req.Body.Close()
	if err != nil {
		return nil, err
	}
	ctx := transport.WithOperationSafety(req.Context(), transport.OperationSafetyNonIdempotent)
	response, err := transport.Do(ctx, transport.Request{Provider: "gemini", Action: "embedding", Method: req.Method, URL: req.URL.String(), Body: body, Client: d.config.Client, Timeout: d.config.Timeout, Retry: transport.RetryPolicy{MaxAttempts: 1}, SetHeaders: func(out *http.Request) { out.Header = req.Header.Clone() }})
	if err != nil {
		return nil, err
	}
	raw, err := io.ReadAll(io.LimitReader(response.Body, (8<<20)+1))
	_ = response.Body.Close()
	if err != nil || len(raw) > 8<<20 {
		return nil, ErrResultUnknown
	}
	// SDK 的标量解码不能区分 null 和零，在类型转换前核实向量分量。
	if response.StatusCode == 200 {
		var doc struct {
			Model      string
			Error      json.RawMessage
			Embedding  struct{ Values []*float32 }
			Embeddings []struct{ Values []*float32 }
		}
		if json.Unmarshal(raw, &doc) != nil {
			return nil, ErrResultUnknown
		}
		if doc.Model != "" && doc.Model != d.config.Model || len(doc.Error) > 0 && string(doc.Error) != "null" {
			return nil, ErrResultUnknown
		}
		items := doc.Embeddings
		if doc.Embedding.Values != nil {
			items = append(items, doc.Embedding)
		}
		for _, item := range items {
			for _, v := range item.Values {
				if v == nil {
					return nil, ErrResultUnknown
				}
			}
		}
	}
	response.Body = io.NopCloser(bytes.NewReader(raw))
	return response, nil
}

func (c *TextClient) embedGeminiBatch(ctx context.Context, texts []string, image []byte, dimension int) ([][]float32, error) {
	if dimension < 1 || int64(dimension) > math.MaxInt32 || (len(image) == 0) == (len(texts) == 0) {
		return nil, ErrUnsupported
	}
	base := strings.TrimRight(c.config.BaseURL, "/")
	version := "v1beta"
	if strings.HasSuffix(base, "/v1beta") {
		base = strings.TrimSuffix(base, "/v1beta")
	}
	dispatch := &embeddingDispatch{config: c.config}
	client, err := genai.NewClient(ctx, &genai.ClientConfig{APIKey: c.config.APIKey, Backend: genai.BackendGeminiAPI, HTTPClient: &http.Client{Transport: dispatch, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}, HTTPOptions: genai.HTTPOptions{BaseURL: base, APIVersion: version, RetryOptions: &genai.HTTPRetryOptions{Attempts: genai.Ptr(int32(1))}}})
	if err != nil {
		return nil, err
	}
	// 每一段独立占一个请求项，整个批次通过一次 batchEmbedContents 调用发送。
	var contents []*genai.Content
	if len(image) > 0 {
		contents = []*genai.Content{genai.NewContentFromParts([]*genai.Part{genai.NewPartFromBytes(image, http.DetectContentType(image))}, genai.RoleUser)}
	} else {
		for _, text := range texts {
			contents = append(contents, genai.NewContentFromText(text, genai.RoleUser))
		}
	}
	out, err := client.Models.EmbedContent(ctx, c.config.Model, contents, &genai.EmbedContentConfig{OutputDimensionality: genai.Ptr(int32(dimension))})
	if err != nil {
		return nil, err
	}
	if out == nil || out.Truncated || len(out.Embeddings) != len(contents) {
		return nil, ErrResultUnknown
	}
	result := make([][]float32, len(contents))
	for i, row := range out.Embeddings {
		if row == nil || len(row.Values) != dimension {
			return nil, ErrResultUnknown
		}
		var square float64
		for _, n := range row.Values {
			square += float64(n) * float64(n)
		}
		if square == 0 || math.IsInf(square, 0) || math.IsNaN(square) {
			return nil, ErrResultUnknown
		}
		result[i] = row.Values
	}
	return result, nil
}
