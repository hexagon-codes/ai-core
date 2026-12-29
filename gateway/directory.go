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
	"strconv"
	"strings"
	"unicode"

	"github.com/hexagon-codes/ai-core/llm"
)

const directoryLimit = 2 << 20

type DirectoryModel struct {
	ID      string `json:"id"`
	OwnedBy string `json:"owned_by"`
	Name    string `json:"name,omitempty"`
	Task    string `json:"-"`
	// 只读目录声明，不改变协议路由、模型标识或调用授权。
	Capabilities  []string `json:"capabilities,omitempty"`
	EndpointTypes []string `json:"supported_endpoint_types,omitempty"`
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

// 兼容目录可携带额外的展示提示。字段形态不匹配时不采信提示，仍保留可识别的型号。
type directoryModel struct {
	ID           string          `json:"id"`
	OwnedBy      string          `json:"owned_by"`
	Name         string          `json:"name"`
	DisplayName  string          `json:"display_name"`
	Task         string          `json:"-"`
	Tags         json.RawMessage `json:"tags"`
	Capabilities json.RawMessage `json:"capabilities"`
	Endpoints    json.RawMessage `json:"supported_endpoint_types"`
}

func directoryValues(raw json.RawMessage, csv bool) []string {
	if len(raw) == 0 {
		return nil
	}
	var values []string
	if csv && raw[0] == '"' {
		var text string
		if json.Unmarshal(raw, &text) != nil {
			return nil
		}
		values = strings.Split(text, ",")
	} else if json.Unmarshal(raw, &values) != nil {
		return nil
	}
	seen := make(map[string]bool)
	out := make([]string, 0, len(values))
	for _, v := range values {
		v = strings.TrimFunc(v, func(r rune) bool { return unicode.IsControl(r) || unicode.IsSpace(r) })
		if v == "" || seen[v] || strings.IndexFunc(v, unicode.IsControl) >= 0 {
			continue
		}
		seen[v] = true
		out = append(out, v)
	}
	return out
}

func (r directoryModel) candidate() DirectoryModel {
	m := DirectoryModel{ID: r.ID, Name: r.Name, OwnedBy: r.OwnedBy, Task: r.Task}
	if m.Name == "" && len([]rune(r.DisplayName)) <= 255 {
		m.Name = r.DisplayName
	}
	m.Capabilities = directoryValues(r.Capabilities, false)
	if len(m.Capabilities) == 0 {
		m.Capabilities = directoryValues(r.Tags, true)
	}
	m.EndpointTypes = directoryValues(r.Endpoints, false)
	return m
}

func DirectoryEndpoint(base string) (string, bool) {
	base = strings.TrimRight(base, "/")
	u, err := url.Parse(base)
	if err == nil && bailianWorkspace(u) {
		u.Path = "/api/v1/models"
		return u.String(), false
	}
	if err == nil && u.Scheme == "https" && u.Host == "api.cloudflare.com" && u.RawPath == "" {
		parts := strings.Split(u.Path, "/")
		if len(parts) == 7 && parts[1] == "client" && parts[2] == "v4" && parts[3] == "accounts" && parts[4] != "" && parts[4] != "." && parts[4] != ".." && parts[5] == "ai" && parts[6] == "v1" {
			return strings.TrimSuffix(base, "/v1") + "/models/search?per_page=100", true
		}
	}
	return base + "/models", false
}

// 百炼工作空间的兼容地址用于推理；目录按原生分页接口读取，不改变原接入主机。
func bailianWorkspace(u *url.URL) bool {
	if u.Scheme != "https" || u.User != nil || u.RawQuery != "" || u.Fragment != "" || u.RawPath != "" ||
		(u.Path != "/compatible-mode/v1" && u.Path != "/api/v1" && u.Path != "/api/v1/models") {
		return false
	}
	parts := strings.Split(u.Host, ".")
	return len(parts) == 5 && parts[0] != "" && parts[1] == "cn-beijing" && strings.Join(parts[2:], ".") == "maas.aliyuncs.com"
}

func directoryPage(ctx context.Context, client *http.Client, key, endpoint, protocol string) ([]byte, string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, "", ErrUnsupported
	}
	switch protocol {
	case "anthropic":
		req.Header.Set("X-Api-Key", key)
		req.Header.Set("Anthropic-Version", "2023-06-01")
	case "gemini":
		req.Header.Set("X-Goog-Api-Key", key)
	default:
		req.Header.Set("Authorization", "Bearer "+key)
	}
	req.Header.Set("Accept", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return nil, "", &DirectoryError{Code: "discovery_unavailable"}
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, "", &DirectoryError{Code: "discovery_rejected", Status: resp.StatusCode}
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, directoryLimit+1))
	if err != nil || len(b) > directoryLimit {
		return nil, "", &DirectoryError{Code: "discovery_invalid"}
	}
	return b, llm.RequestIDFromHeader(resp.Header), nil
}

// 目录总数、页码或内容发生漂移时整次查询保持不完整，不暴露可误当成全量的前几页。
func bailianDirectory(ctx context.Context, cfg Config, endpoint string) (Directory, error) {
	result := Directory{}
	incomplete := &DirectoryError{Code: "discovery_incomplete"}
	digest := sha256.New()
	total := -1
	seen := map[string]bool{}
	for page := 1; ; page++ {
		b, requestID, err := directoryPage(ctx, cfg.Client, cfg.APIKey, endpoint+"?page_no="+strconv.Itoa(page)+"&page_size=50", cfg.Protocol)
		if err != nil {
			return Directory{}, err
		}
		var body struct {
			Output struct {
				Total  *int `json:"total"`
				Page   int  `json:"page_no"`
				Size   int  `json:"page_size"`
				Models []struct {
					ID           string          `json:"model"`
					Owner        string          `json:"provider"`
					Name         string          `json:"name"`
					Capabilities json.RawMessage `json:"capabilities"`
					Features     json.RawMessage `json:"features"`
				} `json:"models"`
			} `json:"output"`
		}
		if json.Unmarshal(b, &body) != nil {
			return Directory{}, incomplete
		}
		o := body.Output
		if o.Total == nil || *o.Total < 0 || *o.Total > 10000 || o.Page != page || o.Size <= 0 || o.Models == nil || len(o.Models) > o.Size {
			return Directory{}, incomplete
		}
		if page == 1 {
			total = *o.Total
			result.RequestID = requestID
		}
		if total != *o.Total || len(result.Models)+len(o.Models) > total {
			return Directory{}, incomplete
		}
		digest.Write(b)
		for _, m := range o.Models {
			row := DirectoryModel{ID: m.ID, OwnedBy: m.Owner, Name: m.Name, Capabilities: directoryValues(m.Capabilities, false)}
			// 百炼的 features 只补充目录声明的通用能力，不推导调用协议。
			for _, feature := range directoryValues(m.Features, false) {
				switch feature {
				case "function-calling", "structured-outputs", "streaming-output", "web-search", "video-edit", "video-extension":
					row.Capabilities = append(row.Capabilities, feature)
				}
			}
			if !validDirectoryModel(row) {
				return Directory{}, &DirectoryError{Code: "discovery_invalid"}
			}
			if seen[m.ID] {
				return Directory{}, incomplete
			}
			seen[m.ID] = true
			result.Models = append(result.Models, row)
		}
		if len(result.Models) == total {
			break
		}
		if len(o.Models) != o.Size {
			return Directory{}, incomplete
		}
	}
	result.Digest = hex.EncodeToString(digest.Sum(nil))
	sort.Slice(result.Models, func(i, j int) bool { return result.Models[i].ID < result.Models[j].ID })
	return result, nil
}

// 原生目录仅接受游标，翻页不能替换接入地址或认证方式。重复页、断页均不交付部分结果。
func nativeDirectory(ctx context.Context, cfg Config) (Directory, error) {
	root := strings.TrimRight(cfg.BaseURL, "/") + "/models"
	endpoint := root
	invalid := &DirectoryError{Code: "discovery_incomplete"}
	result := Directory{Models: []DirectoryModel{}}
	seen := map[string]bool{}
	cursors := map[string]bool{}
	digest := sha256.New()
	for {
		body, requestID, err := directoryPage(ctx, cfg.Client, cfg.APIKey, endpoint, cfg.Protocol)
		if err != nil {
			return Directory{}, err
		}
		var page struct {
			Data []struct {
				ID          string
				DisplayName string `json:"display_name"`
			}
			HasMore       bool   `json:"has_more"`
			LastID        string `json:"last_id"`
			Models        []struct{ Name, DisplayName string }
			NextPageToken string
		}
		if json.Unmarshal(body, &page) != nil {
			return Directory{}, invalid
		}
		if endpoint == root {
			result.RequestID = requestID
		}
		digest.Write(body)
		param, cursor := "pageToken", page.NextPageToken
		rows := []DirectoryModel{}
		if cfg.Protocol == "gemini" {
			if page.Models == nil {
				return Directory{}, invalid
			}
			for _, m := range page.Models {
				rows = append(rows, DirectoryModel{ID: strings.TrimPrefix(m.Name, "models/"), Name: m.DisplayName})
			}
		} else {
			if page.Data == nil || page.HasMore && page.LastID == "" {
				return Directory{}, invalid
			}
			param, cursor = "after_id", ""
			if page.HasMore {
				cursor = page.LastID
			}
			for _, m := range page.Data {
				rows = append(rows, DirectoryModel{ID: m.ID, Name: m.DisplayName})
			}
		}
		if len(rows) == 0 && (cursor != "" || endpoint != root) {
			return Directory{}, invalid
		}
		for _, m := range rows {
			if !validDirectoryModel(m) || seen[m.ID] || len(seen) >= 10000 {
				return Directory{}, invalid
			}
			seen[m.ID] = true
			result.Models = append(result.Models, m)
		}
		if cursor == "" {
			break
		}
		if cursors[cursor] {
			return Directory{}, invalid
		}
		cursors[cursor] = true
		endpoint = root + "?" + param + "=" + url.QueryEscape(cursor)
	}
	sort.Slice(result.Models, func(i, j int) bool { return result.Models[i].ID < result.Models[j].ID })
	result.Digest = hex.EncodeToString(digest.Sum(nil))
	return result, nil
}

func validDirectoryModel(m DirectoryModel) bool {
	return strings.TrimSpace(m.ID) != "" && len(m.ID) <= 255 && !strings.ContainsAny(m.ID, "\r\n\x00") && len(m.OwnedBy) <= 255 && len([]rune(m.Name)) <= 255 && len(m.Task) <= 128
}
func DiscoverModels(ctx context.Context, cfg Config) (Directory, error) {
	result := Directory{}
	if cfg.Client == nil || cfg.Protocol != "" && !SupportsDirectory(cfg.Protocol) {
		return result, ErrUnsupported
	}
	client, key := cfg.Client, cfg.APIKey
	endpoint, workers := DirectoryEndpoint(cfg.BaseURL)
	if cfg.Protocol == "gemini" || cfg.Protocol == "anthropic" {
		return nativeDirectory(ctx, cfg)
	}
	if u, err := url.Parse(endpoint); err == nil && bailianWorkspace(u) {
		return bailianDirectory(ctx, cfg, endpoint)
	}
	b, requestID, err := directoryPage(ctx, client, key, endpoint, cfg.Protocol)
	if err != nil {
		return result, err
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
				Task struct {
					Name string `json:"name"`
				} `json:"task"`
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
			payload.Data = append(payload.Data, directoryModel{ID: row.Name, Task: row.Task.Name})
		}

	} else if json.Unmarshal(b, &payload) != nil || payload.Data == nil || payload.HasMore {
		return result, &DirectoryError{Code: "discovery_incomplete"}
	}
	seen := map[string]bool{}
	models := make([]DirectoryModel, 0, len(payload.Data))
	for _, row := range payload.Data {
		m := row.candidate()
		if !validDirectoryModel(m) {
			return result, &DirectoryError{Code: "discovery_invalid"}
		}
		if !seen[m.ID] {
			seen[m.ID] = true
			models = append(models, m)
		}
	}
	sort.Slice(models, func(i, j int) bool { return models[i].ID < models[j].ID })
	sum := sha256.Sum256(b)
	return Directory{Models: models, RequestID: requestID, Digest: hex.EncodeToString(sum[:])}, nil
}

// SupportsDirectory 限定目录协议，不借用其他协议的地址或鉴权。
func SupportsDirectory(protocol string) bool {
	return protocol == "openai" || protocol == "openai-compatible" || protocol == "gemini" || protocol == "anthropic"
}
