package video

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/hexagon-codes/ai-core/catalog"
	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media"
	"github.com/hexagon-codes/ai-core/transport"
)

type wanProvider struct {
	happy     bool
	key, base string
	tx        *transport.Transport
	timeout   time.Duration
}

// BaseURL 为工作空间根路径，包含 /api/v1。
// NewWan 使用万相 2.7 文生视频、首帧和首尾帧协议。原号查证不会重提生成。
func NewWan(key string, opts NativeOptions) Provider {
	if opts.Timeout <= 0 {
		opts.Timeout = time.Minute
	}
	return &wanProvider{key: key, base: strings.TrimRight(opts.BaseURL, "/"), tx: transport.NewTransport(opts.Client, opts.NetworkPolicy), timeout: opts.Timeout}
}

// NewHappyHorse 使用百炼的异步视频协议，任务路由只由本实例声明的型号决定。
func NewHappyHorse(key string, opts NativeOptions) Provider {
	p := NewWan(key, opts).(*wanProvider)
	p.happy = true
	return p
}
func (p *wanProvider) Name() string {
	if p.happy {
		return "dashscope-happyhorse"
	}
	return "dashscope-wan"
}
func (p *wanProvider) SupportedModels() []string {
	if p.happy {
		return []string{"happyhorse-1.1-t2v", "happyhorse-1.1-i2v", "happyhorse-1.1-r2v", "happyhorse-1.0-t2v", "happyhorse-1.0-i2v", "happyhorse-1.0-r2v"}
	}
	return []string{"wan2.7-t2v", "wan2.7-t2v-2026-06-12", "wan2.7-i2v"}
}
func (p *wanProvider) Capabilities() []catalog.Capability {
	var out []catalog.Capability
	for _, model := range p.SupportedModels() {
		features := []string{catalog.FeatureAsyncTask}
		doc := "text-to-video-api-reference"
		if model == "wan2.7-i2v" {
			features = append(features, catalog.FeatureImageInput)
			doc = "image-to-video-general-api-reference"
		}
		if p.happy {
			doc = "happyhorse-text-to-video-api-reference"
			if strings.HasSuffix(model, "-i2v") {
				doc = "happyhorse-image-to-video-api-reference"
				features = append(features, catalog.FeatureImageInput)
			}
			if strings.HasSuffix(model, "-r2v") {
				doc = "happyhorse-reference-to-video-api-reference"
				features = append(features, catalog.FeatureReferenceImage)
			}
		}
		out = append(out, catalog.Capability{Provider: p.Name(), Name: model, Model: model, Modality: catalog.ModalityVideo, Features: features, Async: true, Source: "https://help.aliyun.com/zh/model-studio/" + doc, Evidence: "declared"})
	}
	return out
}

type wanEnvelope struct {
	Usage *struct {
		Duration *float64 `json:"duration"`
		Input    *float64 `json:"input_video_duration"`
		Output   *float64 `json:"output_video_duration"`
		Ratio    string   `json:"ratio"`
	} `json:"usage"`
	RequestID string `json:"request_id"`
	Code      string `json:"code"`
	Output    struct {
		ID     string `json:"task_id"`
		Status string `json:"task_status"`
		Video  string `json:"video_url"`
		Code   string `json:"code"`
	} `json:"output"`
}

func (p *wanProvider) call(ctx context.Context, task string, body []byte) (wanEnvelope, error) {
	var wire wanEnvelope
	if p.key == "" || p.base == "" {
		return wire, errors.New("dashscope: workspace API base URL and key required")
	}
	submit := task == ""
	method, path, action := http.MethodPost, "/services/aigc/video-generation/video-synthesis", "video.submit"
	if !submit {
		method, path, action = http.MethodGet, "/tasks/"+url.PathEscape(task), "video.poll"
	}
	resp, err := transport.Do(ctx, transport.Request{Provider: p.Name(), Action: action, Method: method, URL: p.base + path, Body: body, Transport: p.tx, Timeout: p.timeout, Accept202: submit, Retry: transport.RetryPolicy{MaxAttempts: 1}, SetHeaders: func(r *http.Request) {
		r.Header.Set("Authorization", "Bearer "+p.key)
		if submit {
			r.Header.Set("Content-Type", "application/json")
			r.Header.Set("X-DashScope-Async", "enable")
		}
	}})
	if err != nil {
		return wire, err
	}
	defer func() { _ = resp.Body.Close() }()
	if err = decodeVideoJSON(resp.Body, &wire); err != nil {
		return wire, err
	}
	if wire.RequestID == "" {
		wire.RequestID = llm.RequestIDFromHeader(resp.Header)
	}
	if wire.Code != "" || strings.TrimSpace(wire.Output.ID) == "" || !submit && wire.Output.ID != task {
		return wire, errors.New("dashscope: unverified task receipt")
	}
	return wire, nil
}

func (p *wanProvider) Submit(ctx context.Context, r Request) (string, error) {
	if r.Model == "" {
		family := "wan2.7"
		if p.happy {
			family = "happyhorse-1.1"
		}
		suffix := "-t2v"
		if r.ImageURL != "" {
			suffix = "-i2v"
		} else if len(r.ReferenceImages) > 0 {
			suffix = "-r2v"
		}
		r.Model = family + suffix
	}
	hasRefs := len(r.ReferenceImages) > 0
	if !slices.Contains(p.SupportedModels(), r.Model) || strings.TrimSpace(r.Prompt) == "" || strings.HasSuffix(r.Model, "-i2v") != (r.ImageURL != "") || strings.HasSuffix(r.Model, "-r2v") != hasRefs || r.EndImageURL != "" && (p.happy || r.ImageURL == "") {
		return "", errors.New("dashscope: model does not match input media")
	}
	if p.happy && r.Negative != "" {
		return "", errors.New("happyhorse: negative prompt unavailable")
	}
	if r.FPS != 0 || r.Quality != "" || r.Size != "" || r.CallbackURL != "" || r.UserID != "" || len(r.Extra) != 0 || r.ImageURL != "" && r.Ratio != "" {
		return "", errors.New("dashscope: unsupported generation options")
	}
	in := map[string]any{"prompt": r.Prompt}
	if r.Negative != "" {
		in["negative_prompt"] = r.Negative
	}
	if r.ImageURL != "" {
		items := []map[string]string{{"type": "first_frame", "url": r.ImageURL}}
		if r.EndImageURL != "" {
			items = append(items, map[string]string{"type": "last_frame", "url": r.EndImageURL})
		}
		in["media"] = items
	}
	if hasRefs {
		items := make([]map[string]string, 0, len(r.ReferenceImages))
		for _, link := range r.ReferenceImages {
			if strings.TrimSpace(link) == "" {
				return "", errors.New("happyhorse: empty reference")
			}
			items = append(items, map[string]string{"type": "reference_image", "url": link})
		}
		in["media"] = items
	}
	params := map[string]any{}
	if r.Resolution != "" {
		params["resolution"] = strings.ToUpper(r.Resolution)
	}
	if r.Ratio != "" {
		params["ratio"] = r.Ratio
	}
	if r.Duration != 0 {
		params["duration"] = r.Duration
	}
	if r.Seed != 0 {
		params["seed"] = r.Seed
	}
	if r.GenerateAudio != nil {
		params["audio"] = *r.GenerateAudio
	} else if r.WithAudio {
		params["audio"] = true
	}
	if p.happy && strings.HasPrefix(r.Model, "happyhorse-1.0-") && (r.GenerateAudio != nil || r.WithAudio) {
		return "", errors.New("happyhorse: audio control requires 1.1")
	}
	body, err := json.Marshal(map[string]any{"model": r.Model, "input": in, "parameters": params})
	if err != nil {
		return "", err
	}
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	result, err := p.call(ctx, "", body)
	if err != nil {
		return "", err
	}
	return result.Output.ID, nil
}

func (p *wanProvider) Poll(ctx context.Context, id string) (TaskStatus, error) {
	if strings.TrimSpace(id) == "" {
		return TaskStatus{}, errors.New("dashscope: original task ID required")
	}
	result, err := p.call(ctx, id, nil)
	status := TaskStatus{TaskID: id, Provider: p.Name(), RequestID: result.RequestID, RawStatus: result.Output.Status}
	if err != nil {
		return status, err
	}
	if u := result.Usage; u != nil {
		elapsed := u.Output
		if elapsed == nil {
			elapsed = u.Duration
		}
		status.Usage = &ReportedUsage{InputSeconds: u.Input, OutputSeconds: elapsed, Ratio: u.Ratio}
	}
	switch result.Output.Status {
	case "PENDING", "RUNNING", "SUCCEEDED", "FAILED", "CANCELED", "CANCELLED":
		state := media.NormalizeTaskState(result.Output.Status)
		if result.Output.Code != "" && state == media.TaskSucceeded {
			return status, errors.New("dashscope: conflicting success")
		}
		status.Error = result.Output.Code
		return finishVideo(status, state, result.Output.Video)
	default:
		return status, errors.New("dashscope: unconfirmed task state")
	}
}
