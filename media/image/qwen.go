package image

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
)

// NewQwenImage 使用百炼的同步多模态生成接口。工作空间地址须由调用方指定，不推断地域。
func NewQwenImage(key string, opts NativeOptions) Provider {
	return (&nativeImage{name: "dashscope-qwen-image", key: key,
		source: "https://help.aliyun.com/zh/model-studio/qwen-image-api",
		models: []string{"qwen-image-2.0-pro", "qwen-image-2.0", "qwen-image-2.1-pro", "qwen-image-2.1-turbo"}, generate: generateQwenImage}).configure(opts)
}

func generateQwenImage(ctx context.Context, p *nativeImage, c *http.Client, r Request) (*Result, error) {
	if p.base == "" {
		return nil, errors.New("image: DashScope workspace API base URL required")
	}
	if r.Quality != "" || r.Ratio != "" || r.UserID != "" || r.ResponseFormat != "" && r.ResponseFormat != "url" {
		return nil, errors.New("image: unsupported Qwen Image options")
	}
	parts := []map[string]string{}
	if r.ImageURL != "" {
		parts = append(parts, map[string]string{"image": r.ImageURL})
	}
	parts = append(parts, map[string]string{"text": r.Prompt})
	params := map[string]any{"n": r.N}
	if r.Size != "" {
		params["size"] = strings.Replace(r.Size, "x", "*", 1)
	}
	if r.Seed != 0 {
		params["seed"] = r.Seed
	}
	if r.Negative != "" {
		params["negative_prompt"] = r.Negative
	}
	body, err := json.Marshal(map[string]any{"model": r.Model, "input": map[string]any{"messages": []any{map[string]any{"role": "user", "content": parts}}}, "parameters": params})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.base+"/services/aigc/multimodal-generation/generation", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+p.key)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	var wire struct {
		RequestID string `json:"request_id"`
		Code      string `json:"code"`
		Output    struct {
			Choices []struct {
				Finish  string `json:"finish_reason"`
				Message struct {
					Content []struct {
						Image string `json:"image"`
					} `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		} `json:"output"`
	}
	if err = decodeImageJSON(resp.Body, &wire); err != nil {
		return nil, err
	}
	if wire.Code != "" {
		return nil, errors.New("image: unsuccessful DashScope response")
	}
	out := &Result{RequestID: wire.RequestID}
	for _, choice := range wire.Output.Choices {
		if choice.Finish != "" && choice.Finish != "stop" {
			return nil, errors.New("image: incomplete DashScope result")
		}
		for _, part := range choice.Message.Content {
			if part.Image != "" {
				out.Images = append(out.Images, Image{URL: part.Image})
			}
		}
	}
	return out, nil
}
