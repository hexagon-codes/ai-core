package video

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/hexagon-codes/ai-core/media/internal/taskref"

	"github.com/hexagon-codes/ai-core/catalog"
	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media"
	"github.com/hexagon-codes/ai-core/transport"
	"github.com/hexagon-codes/toolkit/net/httpx"
)

const defaultKlingBase = "https://api-singapore.klingai.com/v1"

type klingProvider struct {
	accessKey string
	secretKey string
	bearer    string
	baseURL   string
	models    []string
	httpc     *http.Client
	timeout   time.Duration
	headers   map[string]string
	policy    *llm.NetworkPolicy
	transport *transport.Transport
	now       func() time.Time
}

// KlingOption configures Kling Provider.
type KlingOption func(*klingProvider)

// NewKling creates a Kling video Provider.
//
// If secretKey is empty, accessKey is treated as a ready-to-use Bearer token.
// If both are present, the Provider signs official Kling HS256 JWT tokens.
func NewKling(accessKey, secretKey string, opts ...KlingOption) Provider {
	p := &klingProvider{
		accessKey: accessKey,
		secretKey: secretKey,
		baseURL:   defaultKlingBase,
		models:    []string{"kling-v3", "kling-4.0", "kling-v2-6", "kling-v2-5-turbo", "kling-v2-1-master", "kling-v1-6", "kling-v1"},
		httpc:     httpx.MustNewRawClient(httpx.WithResponseHeaderTimeout(120 * time.Second)),
		timeout:   60 * time.Second,
		now:       time.Now,
	}
	if secretKey == "" {
		p.bearer = accessKey
	}
	for _, opt := range opts {
		if opt != nil {
			opt(p)
		}
	}
	p.baseURL = strings.TrimRight(p.baseURL, "/")
	p.transport = transport.NewTransport(p.httpc, p.policy)
	return p
}

func KlingWithBaseURL(baseURL string) KlingOption {
	return func(p *klingProvider) {
		if strings.TrimSpace(baseURL) != "" {
			p.baseURL = baseURL
		}
	}
}

func KlingWithModels(models []string) KlingOption {
	return func(p *klingProvider) {
		if len(models) > 0 {
			p.models = append([]string(nil), models...)
		}
	}
}

func KlingWithHTTPClient(client *http.Client) KlingOption {
	return func(p *klingProvider) {
		if client != nil {
			p.httpc = client
		}
	}
}

func KlingWithHeaders(headers map[string]string) KlingOption {
	return func(p *klingProvider) {
		p.headers = cloneStringMap(headers)
	}
}

func KlingWithNetworkPolicy(policy llm.NetworkPolicy) KlingOption {
	return func(p *klingProvider) {
		p.policy = transport.CloneNetworkPolicy(&policy)
	}
}

func (p *klingProvider) Name() string { return "kling" }

func (p *klingProvider) SupportedModels() []string {
	return append([]string(nil), p.models...)
}

func (p *klingProvider) Capabilities() []catalog.Capability {
	rows := make([]catalog.Capability, 0, len(p.models))
	for _, model := range p.models {
		rows = append(rows, catalog.Capability{
			Provider:    p.Name(),
			Model:       model,
			Name:        model,
			Modality:    catalog.ModalityVideo,
			Features:    []string{catalog.FeatureAsyncTask, catalog.FeatureImageInput, catalog.FeatureNegativePrompt, catalog.FeatureCallback},
			Async:       true,
			Stable:      true,
			OfficialAPI: p.baseURL == defaultKlingBase,
			Source:      "https://kling.ai/document-api",
		})
	}
	return rows
}

func (p *klingProvider) Submit(ctx context.Context, req Request) (string, error) {
	if p.accessKey == "" && p.bearer == "" {
		return "", fmt.Errorf("kling: 未配置 access key 或 bearer token")
	}
	model := req.Model
	if model == "" && len(p.models) > 0 {
		model = p.models[0]
	}
	if len(req.ReferenceImages) > 0 {
		return "", fmt.Errorf("kling: reference images require an omni operation")
	}
	if model == "kling-4.0" {
		return p.submit4(ctx, req)
	}
	if req.Resolution != "" || req.FPS != 0 || req.Size != "" {
		return "", fmt.Errorf("kling: unsupported video controls")
	}
	kind := "text2video"
	// 扩展参数只补充未显式指定的选项。任务关联号和已冻结的输入不能被它改写。
	body := make(map[string]any, len(req.Extra)+2)
	mergeExtra(body, req.Extra)
	body["model_name"] = model
	body["prompt"] = req.Prompt
	if req.ImageURL != "" {
		kind = "image2video"
		body["image"] = req.ImageURL
	}
	if req.EndImageURL != "" {
		body["image_tail"] = req.EndImageURL
	}
	if req.Negative != "" {
		body["negative_prompt"] = req.Negative
	}
	if req.Ratio != "" {
		body["aspect_ratio"] = req.Ratio
	}
	if req.Duration > 0 {
		body["duration"] = fmt.Sprint(req.Duration)
	}
	if req.Quality != "" {
		body["mode"] = req.Quality
	}
	if req.CallbackURL != "" {
		body["callback_url"] = req.CallbackURL
	}
	if req.IdempotencyKey != "" {
		body["external_task_id"] = req.IdempotencyKey
	}
	if req.GenerateAudio != nil || req.WithAudio {
		sound := "on"
		if req.GenerateAudio != nil && !*req.GenerateAudio {
			sound = "off"
		}
		body["sound"] = sound
	}

	payload, err := json.Marshal(body)
	if err != nil {
		return "", fmt.Errorf("kling: marshal submit request: %w", err)
	}
	return p.submitTask(ctx, kind, p.baseURL+"/videos/"+url.PathEscape(kind), payload)
}

func (p *klingProvider) submitTask(ctx context.Context, kind, endpoint string, payload []byte) (string, error) {
	// external_task_id 用于查询关联，本身不能证明上游具有幂等保证。
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	resp, err := transport.Do(ctx, transport.Request{
		Provider:  p.Name(),
		Action:    "video.submit",
		Method:    http.MethodPost,
		URL:       endpoint,
		Body:      payload,
		Client:    p.httpc,
		Transport: p.transport,
		Headers:   p.headers,
		Timeout:   p.timeout,
		Retry:     transport.RetryPolicy{MaxAttempts: 1},
		SetHeaders: func(r *http.Request) {
			r.Header.Set("Content-Type", "application/json")
			r.Header.Set("Authorization", "Bearer "+p.token())
		},
	})
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	var parsed map[string]any
	if err := decodeVideoJSON(resp.Body, &parsed); err != nil {
		return "", fmt.Errorf("kling: decode submit response: %w", err)
	}
	if code := firstJSONPath(parsed, "code"); code != "" && code != "0" {
		return "", fmt.Errorf("kling: upstream rejected submission")
	}
	taskID, err := taskref.Response(parsed).IDAt("", "data.task_id", "task_id")
	if err != nil {
		return "", err
	}
	if taskID == "" {
		taskID = firstJSONPath(parsed, "id")
	}
	if kind == "kling4" {
		taskID = firstJSONPath(parsed, "data.id")
	}
	if taskID == "" {
		return "", fmt.Errorf("kling: submit response missing task id")
	}
	return kind + ":" + taskID, nil
}

func (p *klingProvider) Poll(ctx context.Context, taskID string) (TaskStatus, error) {
	kind, rawID, ok := strings.Cut(taskID, ":")
	if !ok {
		kind = "text2video"
		rawID = taskID
	}
	if strings.TrimSpace(rawID) == "" {
		return TaskStatus{}, fmt.Errorf("kling: missing original task ID")
	}
	endpoint := p.baseURL + "/videos/" + url.PathEscape(kind) + "/" + url.PathEscape(rawID)
	if kind == "kling4" {
		endpoint = strings.TrimSuffix(p.baseURL, "/v1") + "/tasks?task_ids=" + url.QueryEscape(rawID)
	}
	resp, err := transport.Do(ctx, transport.Request{
		Provider:  p.Name(),
		Action:    "video.poll",
		Retry:     transport.RetryPolicy{MaxAttempts: 1},
		Method:    http.MethodGet,
		URL:       endpoint,
		Client:    p.httpc,
		Transport: p.transport,
		Headers:   p.headers,
		Timeout:   p.timeout,
		SetHeaders: func(r *http.Request) {
			r.Header.Set("Authorization", "Bearer "+p.token())
		},
	})
	if err != nil {
		return TaskStatus{}, err
	}
	defer resp.Body.Close()
	var parsed map[string]any
	if err := decodeVideoJSON(resp.Body, &parsed); err != nil {
		return TaskStatus{}, fmt.Errorf("kling: decode poll response: %w", err)
	}
	if code := firstJSONPath(parsed, "code"); code != "" && code != "0" {
		return TaskStatus{}, fmt.Errorf("kling: query failed")
	}
	rid := firstJSONPath(parsed, "request_id", "data.request_id")
	if rid == "" {
		rid = llm.RequestIDFromHeader(resp.Header)
	}
	if kind == "kling4" {
		return p.result4(parsed, taskID, rawID, rid)
	}
	if _, err := taskref.Response(parsed).IDAt(rawID, "data.task_id", "task_id"); err != nil {
		return TaskStatus{}, fmt.Errorf("kling: conflicting task ID")
	}
	rawStatus := firstJSONPath(parsed, "data.task_status", "data.status", "task_status", "status")
	if rawStatus == "" {
		return TaskStatus{}, fmt.Errorf("kling: missing task state")
	}
	state := media.NormalizeTaskState(rawStatus)
	st := TaskStatus{
		TaskID:     taskID,
		ReportedID: firstJSONPath(parsed, "data.task_id", "task_id"),
		Provider:   p.Name(),
		Model:      firstJSONPath(parsed, "data.model_name", "data.model", "model_name", "model"),
		CoverURL:   firstJSONPath(parsed, "data.task_result.videos.0.cover_image_url", "data.cover_url", "cover_url"),
		Error:      firstJSONPath(parsed, "data.task_status_msg", "data.error.message", "error.message", "message"),
		RequestID:  rid,
		RawStatus:  rawStatus,
	}
	return finishVideo(st, state, firstJSONPath(parsed, "data.task_result.videos.0.url", "data.task_result.video.url", "data.video_url", "url"))
}

// 4.0 将任务版本固定在引用中。重启后查询不依赖当前默认型号。
func (p *klingProvider) submit4(ctx context.Context, r Request) (string, error) {
	if r.ImageURL == "" && r.EndImageURL != "" || r.Negative != "" || r.Quality != "" || r.CallbackURL != "" || r.FPS != 0 || r.Size != "" || r.Seed != 0 || r.GenerateAudio != nil || r.WithAudio || r.UserID != "" || len(r.Extra) > 0 {
		return "", fmt.Errorf("kling: unsupported 4.0 options")
	}
	action := "text-to-video"
	body := map[string]any{}
	settings := map[string]any{}
	if r.Duration != 0 {
		settings["duration"] = r.Duration
	}
	if r.Resolution != "" {
		settings["resolution"] = strings.ToLower(r.Resolution)
	}
	if r.ImageURL != "" {
		if r.Ratio != "" {
			return "", fmt.Errorf("kling: frame determines aspect ratio")
		}
		action = "image-to-video"
		items := []map[string]string{}
		if r.Prompt != "" {
			items = append(items, map[string]string{"type": "prompt", "text": r.Prompt})
		}
		items = append(items, map[string]string{"type": "first_frame", "url": r.ImageURL})
		if r.EndImageURL != "" {
			items = append(items, map[string]string{"type": "last_frame", "url": r.EndImageURL})
		}
		body["contents"] = items
	} else {
		body["prompt"] = r.Prompt
		if r.Ratio != "" {
			settings["aspect_ratio"] = r.Ratio
		}
	}
	if len(settings) > 0 {
		body["settings"] = settings
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return "", err
	}
	return p.submitTask(ctx, "kling4", strings.TrimSuffix(p.baseURL, "/v1")+"/"+action+"/kling-4.0", payload)
}

func (p *klingProvider) result4(parsed map[string]any, ref, id, rid string) (TaskStatus, error) {
	items, ok := parsed["data"].([]any)
	if !ok {
		items = []any{parsed["data"]}
	}
	var selected map[string]any
	for _, raw := range items {
		item, ok := raw.(map[string]any)
		if !ok || firstJSONPath(item, "id") != id {
			continue
		}
		if selected != nil {
			return TaskStatus{}, fmt.Errorf("kling: ambiguous task")
		}
		selected = item
	}
	if selected == nil {
		return TaskStatus{}, fmt.Errorf("kling: task ID not in response")
	}
	st := TaskStatus{TaskID: ref, ReportedID: id, Provider: p.Name(), RequestID: rid, RawStatus: firstJSONPath(selected, "status")}
	switch st.RawStatus {
	case "submitted", "processing", "failed", "succeeded":
	default:
		return st, fmt.Errorf("kling: unconfirmed 4.0 status")
	}
	outputs, _ := selected["outputs"].([]any)
	link := ""
	for _, item := range outputs {
		value, _ := item.(map[string]any)
		if firstJSONPath(value, "type") == "video" {
			if link != "" {
				return st, fmt.Errorf("kling: ambiguous video output")
			}
			link = firstJSONPath(value, "url")
		}
	}
	return finishVideo(st, media.NormalizeTaskState(st.RawStatus), link)
}

func (p *klingProvider) token() string {
	if p.bearer != "" || p.secretKey == "" {
		return p.bearer
	}
	now := p.now()
	header := base64.RawURLEncoding.EncodeToString([]byte(`{"alg":"HS256","typ":"JWT"}`))
	claims, _ := json.Marshal(map[string]any{
		"iss": p.accessKey,
		"exp": now.Add(30 * time.Minute).Unix(),
		"nbf": now.Add(-5 * time.Second).Unix(),
	})
	payload := base64.RawURLEncoding.EncodeToString(claims)
	mac := hmac.New(sha256.New, []byte(p.secretKey))
	_, _ = mac.Write([]byte(header + "." + payload))
	signature := base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
	return header + "." + payload + "." + signature
}

var _ catalog.Provider = (*klingProvider)(nil)
