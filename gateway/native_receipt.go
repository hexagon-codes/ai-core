package gateway

import (
	"encoding/json"
	"net/url"
	"strings"
)

// 仅对官方定义了两种根路径的地址转换路径。自定义中转地址保留全部前缀。
func messagesRoot(base string) string {
	base = strings.TrimRight(base, "/")
	if u, e := url.Parse(base); e == nil && bailianWorkspace(u) && u.Path == "/compatible-mode/v1" {
		u.Path = "/apps/anthropic/v1"
		return u.String()
	}
	if base == "https://open.bigmodel.cn/api/paas/v4" {
		return "https://open.bigmodel.cn/api/anthropic/v1"
	}
	return base
}

type nativeUsage struct {
	Input   *int `json:"input_tokens"`
	Output  *int `json:"output_tokens"`
	Total   *int `json:"total_tokens"`
	Cached  *int `json:"cache_read_input_tokens"`
	Details struct {
		Cached *int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
}
type nativeMessage struct {
	ID, Model string
	Usage     nativeUsage
}

// 只采信原始响应，不能把 SDK 补齐的请求型号或本地生成的响应号当成厂商回执。
func (t *captureTransport) nativeEnvelope(data []byte) {
	var body struct {
		nativeMessage
		Message                  *nativeMessage
		ModelVersion, ResponseID string
		Candidates               []json.RawMessage
		UsageMetadata            struct{ PromptTokenCount, CandidatesTokenCount, TotalTokenCount, CachedContentTokenCount *int }
	}
	if json.Unmarshal(data, &body) != nil {
		t.invalid = true
		return
	}
	m := body.nativeMessage
	switch t.protocol {
	case "gemini":
		if len(body.Candidates) > 1 {
			t.invalid = true
			return
		}
		m.Model, m.ID = body.ModelVersion, body.ResponseID
		u := body.UsageMetadata
		m.Usage.Input, m.Usage.Output, m.Usage.Total, m.Usage.Cached = u.PromptTokenCount, u.CandidatesTokenCount, u.TotalTokenCount, u.CachedContentTokenCount
	case "anthropic":
		if body.Message != nil {
			m = *body.Message
		}
	case "openai-responses":
		// 流式路径使用 SDK 已核实的完成事件。
		m.Usage.Cached = m.Usage.Details.Cached
	}
	if m.Model != "" {
		if t.model != "" && t.model != m.Model {
			t.invalid = true
		}
		t.model = m.Model
	}
	if m.ID != "" {
		if t.wireID != "" && t.wireID != m.ID {
			t.invalid = true
		}
		t.wireID = m.ID
	}
	u := m.Usage
	if u.Input == nil && u.Output == nil && u.Total == nil && u.Cached == nil {
		return
	}
	if t.usage == nil {
		t.usage = &Usage{}
	}
	merge := func(dst **int, value *int) {
		if value == nil {
			return
		}
		if *value < 0 {
			t.invalid = true
			return
		}
		if t.usageFinal && *dst != nil && **dst != *value {
			t.usage.Conflict = true
			return
		}
		*dst = value
	}
	merge(&t.usage.PromptTokens, u.Input)
	merge(&t.usage.CompletionTokens, u.Output)
	merge(&t.usage.TotalTokens, u.Total)
	merge(&t.usage.CacheReadTokens, u.Cached)
}
