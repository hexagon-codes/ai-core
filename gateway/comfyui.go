package gateway

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"sort"
	"strconv"
	"sync/atomic"
	"time"
)

// ComfyConnection 由宿主注入实例证明头及已解析的授权信息，密钥不参与序列化。
type ComfyConnection struct {
	Endpoint                                                 string
	Credential                                               string `json:"-"`
	InstanceRef, InstanceHeader, WeightsHeader, EditorHeader string
	Extra                                                    map[string]any
}
type ComfyPort struct{ Node, Port string }
type ComfyInput struct {
	Type  string
	From  *ComfyPort
	Value json.RawMessage
}
type ComfyNode struct {
	ID, ClassType string
	Inputs        map[string]ComfyInput
	Outputs       map[string]string
}
type ComfyGraph struct {
	Nodes                  []ComfyNode
	Outputs                []ComfyPort
	RuntimeRev, WeightsRev string
}
type ComfyNodeSpec struct {
	Inputs        map[string]string            `json:"inputs"`
	Outputs       map[string]string            `json:"outputs"`
	Required      []string                     `json:"required,omitempty"`
	FinalOutput   bool                         `json:"finalOutput"`
	AllowedValues map[string][]json.RawMessage `json:"allowedValues,omitempty"`
}
type ComfyConnectorEvidence struct {
	// 目录可读取并不保证存在图执行端口。只读来源可以保存编辑图，不能作为发出依据。
	EditorOnly  bool                     `json:"editorOnly,omitempty"`
	InstanceRef string                   `json:"instanceRef"`
	Nodes       map[string]ComfyNodeSpec `json:"nodes"`
	EvidenceRef string                   `json:"evidenceRef"`
	RuntimeRev  string                   `json:"runtimeRev,omitempty"`
	WeightsRev  string                   `json:"weightsRev,omitempty"`
}
type ComfyProbe struct{ Client *http.Client }
type comfyResponse struct {
	raw               []byte
	instance, weights string
	editorOnly        bool
}

func (p ComfyProbe) fetch(ctx context.Context, c ComfyConnection, path string) (comfyResponse, error) {
	var result comfyResponse
	u, e := url.JoinPath(c.Endpoint, path)
	if e != nil {
		return result, ErrUnsupported
	}
	req, e := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if e != nil {
		return result, ErrUnsupported
	}
	req.Header.Set("Accept", "application/json")
	if c.Credential != "" {
		req.Header.Set("Authorization", "Bearer "+c.Credential)
	}
	client := http.Client{Timeout: 10 * time.Second}
	if p.Client != nil {
		client = *p.Client
	}
	if client.Timeout == 0 || client.Timeout > 10*time.Second {
		client.Timeout = 10 * time.Second
	}
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	res, e := client.Do(req)
	if e != nil {
		return result, ErrUnsupported
	}
	defer func() { _ = res.Body.Close() }()
	if res.StatusCode != http.StatusOK {
		return result, ErrUnsupported
	}
	result.raw, e = io.ReadAll(io.LimitReader(res.Body, (8<<20)+1))
	if e != nil || len(result.raw) > 8<<20 || !json.Valid(result.raw) {
		return comfyResponse{}, ErrUnsupported
	}
	result.instance = res.Header.Get(c.InstanceHeader)
	result.weights = res.Header.Get(c.WeightsHeader)
	result.editorOnly = res.Header.Get(c.EditorHeader) == "true"
	return result, nil
}

// Inspect 同时固定目录和实例证据。原生服务没有稳定实例/权重依据时保留待核，
// 不把服务可访问或一个版本字符串当作完整的可执行接入。
func (p ComfyProbe) Inspect(ctx context.Context, c ComfyConnection) (ComfyConnectorEvidence, error) {
	var evidence ComfyConnectorEvidence
	directory, e := p.fetch(ctx, c, "object_info")
	if e != nil {
		return evidence, e
	}
	stats, e := p.fetch(ctx, c, "system_stats")
	if e != nil {
		return evidence, e
	}
	if directory.instance == "" || stats.instance != directory.instance || directory.weights == "" || stats.weights != directory.weights {
		return evidence, ErrUnsupported
	}
	var runtime struct {
		System struct {
			Version string `json:"comfyui_version"`
		} `json:"system"`
	}
	if json.Unmarshal(stats.raw, &runtime) != nil || runtime.System.Version == "" {
		return evidence, ErrUnsupported
	}
	var nodes map[string]struct {
		Input struct {
			Required map[string]json.RawMessage `json:"required"`
			Optional map[string]json.RawMessage `json:"optional"`
		} `json:"input"`
		Output      []string `json:"output"`
		FinalOutput bool     `json:"output_node"`
	}
	if json.Unmarshal(directory.raw, &nodes) != nil || len(nodes) == 0 {
		return evidence, ErrUnsupported
	}
	evidence.Nodes = map[string]ComfyNodeSpec{}
	for class, n := range nodes {
		if class == "" || len(n.Output) == 0 && !n.FinalOutput {
			continue
		}
		spec := ComfyNodeSpec{Inputs: map[string]string{}, Outputs: map[string]string{}, Required: []string{}, FinalOutput: n.FinalOutput, AllowedValues: map[string][]json.RawMessage{}}
		for name, raw := range n.Input.Required {
			kind, e := comfyPortType(raw)
			if e != nil {
				return ComfyConnectorEvidence{}, e
			}
			spec.Inputs[name] = kind
			if kind == "COMBO" {
				values, e := comfyEnumValues(raw)
				if e != nil {
					return ComfyConnectorEvidence{}, e
				}
				spec.AllowedValues[name] = values
			}
			spec.Required = append(spec.Required, name)
		}
		for name, raw := range n.Input.Optional {
			kind, e := comfyPortType(raw)
			if e != nil {
				return ComfyConnectorEvidence{}, e
			}
			spec.Inputs[name] = kind
			if kind == "COMBO" {
				values, e := comfyEnumValues(raw)
				if e != nil {
					return ComfyConnectorEvidence{}, e
				}
				spec.AllowedValues[name] = values
			}
		}
		for index, kind := range n.Output {
			if kind == "" {
				return ComfyConnectorEvidence{}, ErrUnsupported
			}
			spec.Outputs[strconv.Itoa(index)] = kind
		}
		sort.Strings(spec.Required)
		evidence.Nodes[class] = spec
	}
	if len(evidence.Nodes) == 0 {
		return ComfyConnectorEvidence{}, ErrUnsupported
	}
	digest := sha256.New()
	digest.Write(directory.raw)
	digest.Write([]byte{0})
	digest.Write(stats.raw)
	evidence.InstanceRef = directory.instance
	evidence.EditorOnly = directory.editorOnly || stats.editorOnly
	evidence.EvidenceRef = "metadata:" + hex.EncodeToString(digest.Sum(nil))
	evidence.RuntimeRev = runtime.System.Version
	evidence.WeightsRev = directory.weights
	return evidence, nil
}

func comfyEnumValues(raw json.RawMessage) ([]json.RawMessage, error) {
	var fields []json.RawMessage
	var values []json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || len(fields) == 0 {
		return nil, ErrUnsupported
	}
	// 旧节点直接返回选项数组，新节点在 COMBO 的 options 中提供选项。
	// 空目录或仅有动态查询地址时，不推测任何可用权重。
	if json.Unmarshal(fields[0], &values) == nil && values != nil {
		return values, nil
	}
	var kind string
	if json.Unmarshal(fields[0], &kind) != nil || kind != "COMBO" {
		return nil, ErrUnsupported
	}
	var meta struct {
		Options []json.RawMessage `json:"options"`
	}
	if len(fields) > 1 && json.Unmarshal(fields[1], &meta) != nil {
		return nil, ErrUnsupported
	}
	if meta.Options == nil {
		return []json.RawMessage{}, nil
	}
	return meta.Options, nil
}
func comfyPortType(raw json.RawMessage) (string, error) {
	var fields []json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || len(fields) == 0 {
		return "", ErrUnsupported
	}
	var kind string
	if json.Unmarshal(fields[0], &kind) == nil && kind != "" {
		return kind, nil
	}
	var values []any
	if json.Unmarshal(fields[0], &values) == nil && values != nil {
		return "COMBO", nil
	}
	return "", ErrUnsupported
}
func sameComfyValue(a, b json.RawMessage) bool {
	var x, y any
	decode := func(raw json.RawMessage, v *any) bool {
		d := json.NewDecoder(bytes.NewReader(raw))
		d.UseNumber()
		return d.Decode(v) == nil
	}
	if !decode(a, &x) || !decode(b, &y) {
		return false
	}
	left, _ := json.Marshal(x)
	right, _ := json.Marshal(y)
	return bytes.Equal(left, right)
}

func ComfyLiteralMatches(raw json.RawMessage, kind string, allowed []json.RawMessage) bool {
	if !json.Valid(raw) || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return false
	}
	switch kind {
	case "STRING":
		var v string
		return json.Unmarshal(raw, &v) == nil
	case "BOOLEAN", "BOOL":
		var v bool
		return json.Unmarshal(raw, &v) == nil
	case "INT":
		if bytes.TrimSpace(raw)[0] == '"' {
			return false
		}
		var v json.Number
		if json.Unmarshal(raw, &v) != nil {
			return false
		}
		_, e := strconv.ParseInt(string(v), 10, 64)
		return e == nil
	case "FLOAT":
		var v float64
		return json.Unmarshal(raw, &v) == nil
	case "COMBO":
		for _, v := range allowed {
			if sameComfyValue(raw, v) {
				return true
			}
		}
		return false
	default:
		return false
	}
}

type ComfyPlan struct {
	Connection ComfyConnection        `json:"-"`
	Evidence   ComfyConnectorEvidence `json:"-"`
	Graph      ComfyGraph             `json:"-"`
	Body       []byte                 `json:"-"`
	Digest     []byte                 `json:"-"`
	ClientID   string                 `json:"clientId"`
}
type ComfyOutput struct {
	NodeID   string `json:"nodeId"`
	OutputID string `json:"outputId"`
	URL      string `json:"url"`
	Position uint32 `json:"position"`
}
type ComfyExecutionResult struct {
	PromptID       string        `json:"promptId,omitempty"`
	InstanceRef    string        `json:"instanceRef"`
	State          string        `json:"state"`
	Outputs        []ComfyOutput `json:"outputs"`
	SentAt         *time.Time    `json:"sentAt,omitempty"`
	OccurredAt     *time.Time    `json:"occurredAt,omitempty"`
	EvidenceDigest string        `json:"evidenceDigest"`
	StopBasis      string        `json:"stopBasis,omitempty"`
}
type ComfyClient struct{ HTTPClient *http.Client }

// Prepare 固定服务图的真实节点、端口及实例依据，不创建任务。
func (c ComfyClient) Prepare(connection ComfyConnection, evidence ComfyConnectorEvidence, graph ComfyGraph, clientID string) (ComfyPlan, error) {
	var empty ComfyPlan
	if connection.InstanceRef == "" || connection.InstanceRef != evidence.InstanceRef || clientID == "" || len(graph.Nodes) == 0 || graph.RuntimeRev == "" || graph.RuntimeRev != evidence.RuntimeRev || graph.WeightsRev == "" || graph.WeightsRev != evidence.WeightsRev {
		return empty, ErrUnsupported
	}
	nodes := map[string]ComfyNode{}
	for _, n := range graph.Nodes {
		if n.ID == "" || nodes[n.ID].ID != "" {
			return empty, ErrUnsupported
		}
		nodes[n.ID] = n
	}
	prompt := map[string]any{}
	for _, n := range graph.Nodes {
		descriptor, ok := evidence.Nodes[n.ClassType]
		if !ok {
			return empty, ErrUnsupported
		}
		inputs := map[string]any{}
		for _, required := range descriptor.Required {
			if _, ok = n.Inputs[required]; !ok {
				return empty, ErrUnsupported
			}
		}
		for name, in := range n.Inputs {
			if descriptor.Inputs[name] != in.Type {
				return empty, ErrUnsupported
			}
			if in.From != nil {
				origin, ok := nodes[in.From.Node]
				index, e := strconv.Atoi(in.From.Port)
				if !ok || e != nil || index < 0 || origin.Outputs[in.From.Port] != in.Type {
					return empty, ErrUnsupported
				}
				inputs[name] = []any{in.From.Node, index}
			} else {
				if !ComfyLiteralMatches(in.Value, in.Type, descriptor.AllowedValues[name]) {
					return empty, ErrUnsupported
				}
				var literal any
				decoder := json.NewDecoder(bytes.NewReader(in.Value))
				decoder.UseNumber()
				if decoder.Decode(&literal) != nil {
					return empty, ErrUnsupported
				}
				inputs[name] = literal
			}
		}
		prompt[n.ID] = map[string]any{"class_type": n.ClassType, "inputs": inputs}
	}
	if len(graph.Outputs) == 0 {
		return empty, ErrUnsupported
	}
	for _, out := range graph.Outputs {
		n, ok := nodes[out.Node]
		if !ok || !evidence.Nodes[n.ClassType].FinalOutput {
			return empty, ErrUnsupported
		}
	}
	body, e := json.Marshal(map[string]any{"prompt": prompt, "client_id": clientID, "extra_data": connection.Extra})
	if e != nil {
		return empty, e
	}
	sum := sha256.Sum256(body)
	return ComfyPlan{Connection: connection, Evidence: evidence, Graph: graph, Body: body, Digest: sum[:], ClientID: clientID}, nil
}

func (c ComfyClient) httpClient() http.Client {
	client := http.Client{Timeout: 30 * time.Second}
	if c.HTTPClient != nil {
		client = *c.HTTPClient
	}
	if client.Timeout <= 0 || client.Timeout > 30*time.Second {
		client.Timeout = 30 * time.Second
	}
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return client
}
func (c ComfyClient) request(ctx context.Context, connection ComfyConnection, method, path string, body []byte) ([]byte, *time.Time, error) {
	endpoint, e := url.JoinPath(connection.Endpoint, path)
	if e != nil {
		return nil, nil, ErrUnsupported
	}
	req, e := http.NewRequestWithContext(ctx, method, endpoint, io.NopCloser(bytes.NewReader(body)))
	if e != nil {
		return nil, nil, ErrUnsupported
	}
	req.GetBody = nil
	req.ContentLength = int64(len(body))
	req.Header.Set("Accept", "application/json")
	if method == http.MethodPost {
		req.Header.Set("Content-Type", "application/json")
	}
	if connection.Credential != "" {
		req.Header.Set("Authorization", "Bearer "+connection.Credential)
	}
	var sent atomic.Pointer[time.Time]
	req = req.WithContext(httptrace.WithClientTrace(req.Context(), &httptrace.ClientTrace{WroteRequest: func(info httptrace.WroteRequestInfo) {
		if info.Err == nil {
			v := time.Now().UTC()
			sent.CompareAndSwap(nil, &v)
		}
	}}))
	client := c.httpClient()
	response, e := client.Do(req)
	if e != nil {
		return nil, sent.Load(), ErrResultUnknown
	}
	defer func() { _ = response.Body.Close() }()
	raw, e := io.ReadAll(io.LimitReader(response.Body, 4<<20+1))
	if e != nil || len(raw) > 4<<20 {
		return nil, sent.Load(), ErrResultUnknown
	}
	if response.Header.Get(connection.InstanceHeader) != connection.InstanceRef {
		return nil, sent.Load(), ErrUnsupported
	}
	if response.StatusCode != http.StatusOK {
		return nil, sent.Load(), ErrResultUnknown
	}
	return raw, sent.Load(), nil
}

// Submit 只按已核准实例发送一次；提交未明不重新生成 prompt_id。
func (c ComfyClient) Submit(ctx context.Context, plan ComfyPlan, authorize func(context.Context) error) (ComfyExecutionResult, error) {
	result := ComfyExecutionResult{InstanceRef: plan.Connection.InstanceRef, State: "unknown", Outputs: []ComfyOutput{}}
	sum := sha256.Sum256(plan.Body)
	if authorize == nil || !bytes.Equal(sum[:], plan.Digest) || plan.Connection.InstanceRef != plan.Evidence.InstanceRef {
		return result, ErrUnsupported
	}
	fresh, e := (ComfyProbe{Client: c.HTTPClient}).Inspect(ctx, plan.Connection)
	if e != nil || plan.Evidence.EditorOnly || fresh.EditorOnly || fresh.InstanceRef != plan.Evidence.InstanceRef || fresh.EvidenceRef != plan.Evidence.EvidenceRef || fresh.RuntimeRev != plan.Graph.RuntimeRev || fresh.WeightsRev != plan.Graph.WeightsRev {
		return result, ErrUnsupported
	}
	if e = authorize(ctx); e != nil {
		return result, e
	}
	raw, sent, e := c.request(ctx, plan.Connection, http.MethodPost, "prompt", plan.Body)
	result.SentAt = sent
	if e != nil {
		return result, e
	}
	var response struct {
		PromptID   string                     `json:"prompt_id"`
		NodeErrors map[string]json.RawMessage `json:"node_errors"`
	}
	if json.Unmarshal(raw, &response) != nil || response.PromptID == "" || len(response.NodeErrors) > 0 {
		return result, ErrResultUnknown
	}
	digest := sha256.Sum256(raw)
	result.PromptID = response.PromptID
	result.State = "accepted"
	result.EvidenceDigest = hex.EncodeToString(digest[:])
	return result, nil
}

// History 只查询准确的原任务；实例变化或原号缺失时保留待核，不枚举后重建。
func (c ComfyClient) History(ctx context.Context, connection ComfyConnection, promptID string) (ComfyExecutionResult, error) {
	result := ComfyExecutionResult{PromptID: promptID, InstanceRef: connection.InstanceRef, State: "unknown", Outputs: []ComfyOutput{}}
	if promptID == "" || connection.InstanceRef == "" {
		return result, ErrUnsupported
	}
	// 原任务号始终作为单个路径段，不能由其中的斜杠改变查询对象。
	path := "history/" + url.PathEscape(promptID)
	raw, _, e := c.request(ctx, connection, http.MethodGet, path, nil)
	if e != nil {
		return result, e
	}
	var history map[string]struct {
		Status struct {
			Completed bool              `json:"completed"`
			State     string            `json:"status_str"`
			Messages  []json.RawMessage `json:"messages"`
		} `json:"status"`
		Outputs map[string]map[string][]struct {
			Filename  string `json:"filename"`
			Subfolder string `json:"subfolder"`
			Type      string `json:"type"`
		} `json:"outputs"`
	}
	if json.Unmarshal(raw, &history) != nil {
		return result, ErrResultUnknown
	}
	item, ok := history[promptID]
	if !ok {
		return result, nil
	}
	result.State = "accepted"
	if !item.Status.Completed {
		return result, nil
	}
	switch item.Status.State {
	case "success", "succeeded":
		result.State = "succeeded"
	case "error", "failed":
		result.State = "failed"
		result.StopBasis = "original_history_terminal"
	default:
		return result, ErrResultUnknown
	}
	for nodeID, outputs := range item.Outputs {
		for category, files := range outputs {
			for _, file := range files {
				if file.Filename == "" {
					return result, ErrUnsupported
				}
				view, e := url.JoinPath(connection.Endpoint, "view")
				if e != nil {
					return result, e
				}
				u, e := url.Parse(view)
				if e != nil {
					return result, e
				}
				query := url.Values{"filename": {file.Filename}, "subfolder": {file.Subfolder}, "type": {file.Type}}
				u.RawQuery = query.Encode()
				key := sha256.Sum256([]byte(nodeID + "\x00" + category + "\x00" + file.Filename + "\x00" + file.Subfolder + "\x00" + file.Type))
				result.Outputs = append(result.Outputs, ComfyOutput{NodeID: nodeID, OutputID: hex.EncodeToString(key[:]), URL: u.String()})
			}
		}
	}
	sort.Slice(result.Outputs, func(i, j int) bool { return result.Outputs[i].OutputID < result.Outputs[j].OutputID })
	for i := range result.Outputs {
		result.Outputs[i].Position = uint32(i + 1)
	}
	digest := sha256.Sum256(raw)
	result.EvidenceDigest = hex.EncodeToString(digest[:])
	return result, nil
}
