package gateway

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strings"

	"github.com/hexagon-codes/ai-core/llm"
)

const directoryLimit = 2 << 20

type DirectoryModel struct {
	ID      string `json:"id"`
	OwnedBy string `json:"owned_by"`
}
type Directory struct {
	Models            []DirectoryModel
	RequestID, Digest string
}

// DirectoryError 只提供错误类别与状态，不透出上游正文。
type DirectoryError struct {
	Code   string
	Status int
}

func (e *DirectoryError) Error() string { return "gateway: " + e.Code }

type directoryModel = DirectoryModel

func DirectoryEndpoint(base string) (string, bool) {
	base = strings.TrimRight(base, "/")
	u, err := url.Parse(base)
	if err == nil && u.Scheme == "https" && u.Host == "api.cloudflare.com" && u.RawPath == "" {
		parts := strings.Split(u.Path, "/")
		if len(parts) == 7 && parts[1] == "client" && parts[2] == "v4" && parts[3] == "accounts" && parts[4] != "" && parts[4] != "." && parts[4] != ".." && parts[5] == "ai" && parts[6] == "v1" {
			return strings.TrimSuffix(base, "/v1") + "/models/search?per_page=100", true
		}
	}
	return base + "/models", false
}
func DiscoverModels(ctx context.Context, cfg Config) (Directory, error) {
	result := Directory{}
	if cfg.Client == nil || cfg.Protocol != "" && !SupportsDirectory(cfg.Protocol) {
		return result, ErrUnsupported
	}
	client, key := cfg.Client, cfg.APIKey
	endpoint, workers := DirectoryEndpoint(cfg.BaseURL)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return result, ErrUnsupported
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Accept", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return result, &DirectoryError{Code: "discovery_unavailable"}
	}
	// 目录查询是只读操作，关闭响应体的错误不应覆盖已取得的目录或原始错误。
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return result, &DirectoryError{Code: "discovery_rejected", Status: resp.StatusCode}
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, directoryLimit+1))
	if err != nil || len(b) > directoryLimit {
		return result, &DirectoryError{Code: "discovery_invalid"}
	}
	var payload struct {
		Data    []directoryModel `json:"data"`
		HasMore bool             `json:"has_more"`
	}
	if workers {
		var catalog struct {
			Success bool `json:"success"`
			Result  []struct {
				Name string `json:"name"`
			} `json:"result"`
			Info struct {
				Page  int `json:"page"`
				Count int `json:"count"`
				Size  int `json:"per_page"`
			} `json:"result_info"`
		}
		if json.Unmarshal(b, &catalog) != nil || !catalog.Success || catalog.Result == nil || catalog.Info.Page != 1 || catalog.Info.Count != len(catalog.Result) || catalog.Info.Size <= len(catalog.Result) {
			return result, &DirectoryError{Code: "discovery_incomplete"}
		}
		payload.Data = make([]directoryModel, 0, len(catalog.Result))
		for _, row := range catalog.Result {
			payload.Data = append(payload.Data, directoryModel{ID: row.Name})
		}
	} else if json.Unmarshal(b, &payload) != nil || payload.Data == nil || payload.HasMore {
		return result, &DirectoryError{Code: "discovery_incomplete"}
	}
	seen := map[string]bool{}
	models := make([]DirectoryModel, 0, len(payload.Data))
	for _, m := range payload.Data {
		if strings.TrimSpace(m.ID) == "" || len(m.ID) > 255 || strings.ContainsAny(m.ID, "\r\n\x00") || len(m.OwnedBy) > 255 {
			return result, &DirectoryError{Code: "discovery_invalid"}
		}
		if !seen[m.ID] {
			seen[m.ID] = true
			models = append(models, m)
		}
	}
	sort.Slice(models, func(i, j int) bool { return models[i].ID < models[j].ID })
	sum := sha256.Sum256(b)
	return Directory{Models: models, RequestID: llm.RequestIDFromHeader(resp.Header), Digest: hex.EncodeToString(sum[:])}, nil
}

// SupportsDirectory 限定目录协议，不借用其他协议的地址或鉴权。
func SupportsDirectory(protocol string) bool {
	return protocol == "openai" || protocol == "openai-compatible"
}
