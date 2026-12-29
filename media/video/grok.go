package video

import (
	"context"
	"errors"
	"net/url"
	"slices"
	"strings"

	"github.com/hexagon-codes/ai-core/catalog"
	"github.com/hexagon-codes/ai-core/media"
)

const grokBase = "https://api.grok.com/v1"

type grokProvider struct{ videoEndpoint }

// NewGrok 接入 xAI 原生视频 API。BaseURL 使用含 /v1 的模型服务地址。
func NewGrok(key string, opts NativeOptions) Provider {
	return &grokProvider{newEndpoint(key, grokBase, "xai-grok-video", opts)}
}
func (p *grokProvider) Name() string { return p.name }
func (p *grokProvider) SupportedModels() []string {
	return []string{"grok-imagine-video-1.5", "grok-imagine-video-1.5-lite", "grok-imagine-video"}
}
func (p *grokProvider) Capabilities() []catalog.Capability {
	var out []catalog.Capability
	for _, m := range p.SupportedModels() {
		out = append(out, catalog.Capability{Provider: p.name, Model: m, Name: m, Modality: catalog.ModalityVideo, Features: []string{catalog.FeatureAsyncTask, catalog.FeatureImageInput}, Async: true, OfficialAPI: p.base == grokBase, Source: "https://docs.grok.com/developers/model-capabilities/video/generation", Evidence: "declared"})
	}
	return out
}

type grokVideoReply struct {
	ID       string  `json:"request_id"`
	Model    string  `json:"model"`
	Status   string  `json:"status"`
	Progress float64 `json:"progress"`
	Video    struct {
		URL        string   `json:"url"`
		Duration   *float64 `json:"duration"`
		Resolution string   `json:"resolution"`
		Allowed    *bool    `json:"respect_moderation"`
	} `json:"video"`
	Error *struct {
		Code string `json:"code"`
	} `json:"error"`
}

func (p *grokProvider) Submit(ctx context.Context, r Request) (string, error) {
	if r.Model == "" {
		r.Model = p.SupportedModels()[0]
	}
	if !slices.Contains(p.SupportedModels(), r.Model) || strings.TrimSpace(r.Prompt) == "" && r.ImageURL == "" {
		return "", errors.New("grok: missing model or input")
	}
	if len(r.ReferenceImages) > 0 && (r.ImageURL != "" || r.EndImageURL != "") || r.EndImageURL != "" && r.ImageURL == "" {
		return "", errors.New("grok: conflicting frame and reference inputs")
	}
	if r.Size != "" || r.Seed != 0 || r.Negative != "" || r.Quality != "" || r.FPS != 0 || r.GenerateAudio != nil || r.WithAudio || r.CallbackURL != "" || r.UserID != "" || len(r.Extra) != 0 {
		return "", errors.New("grok: unsupported video options")
	}
	body := map[string]any{"model": r.Model}
	if r.Prompt != "" {
		body["prompt"] = r.Prompt
	}
	if r.ImageURL != "" {
		body["image"] = map[string]string{"url": r.ImageURL}
	}
	if r.EndImageURL != "" {
		body["last_frame"] = map[string]string{"url": r.EndImageURL}
	}
	if len(r.ReferenceImages) > 0 {
		refs := make([]map[string]string, 0, len(r.ReferenceImages))
		for _, v := range r.ReferenceImages {
			if strings.TrimSpace(v) == "" {
				return "", errors.New("grok: empty reference")
			}
			refs = append(refs, map[string]string{"url": v})
		}
		body["reference_images"] = refs
	}
	if r.Duration != 0 {
		body["duration"] = r.Duration
	}
	if r.Ratio != "" {
		body["aspect_ratio"] = r.Ratio
	}
	if r.Resolution != "" {
		body["resolution"] = strings.ToLower(r.Resolution)
	}
	var reply grokVideoReply
	if _, _, e := p.exchange(ctx, "/videos/generations", body, &reply, true); e != nil {
		return "", e
	}
	if strings.TrimSpace(reply.ID) == "" || reply.Error != nil {
		return "", errors.New("grok: missing or invalid request_id")
	}
	return reply.ID, nil
}
func (p *grokProvider) Poll(ctx context.Context, id string) (TaskStatus, error) {
	if strings.TrimSpace(id) == "" {
		return TaskStatus{}, errors.New("grok: original request_id required")
	}
	var reply grokVideoReply
	rid, pending, e := p.exchange(ctx, "/videos/"+url.PathEscape(id), nil, &reply, true)
	st := TaskStatus{TaskID: id, ReportedID: reply.ID, RequestID: rid, Provider: p.name, Model: reply.Model, RawStatus: reply.Status, Progress: reply.Progress}
	if e != nil {
		return st, e
	}
	if reply.ID != "" && reply.ID != id {
		return st, errors.New("grok: conflicting request_id")
	}
	if pending {
		return finishVideo(st, media.TaskRunning, "")
	}
	if reply.Video.Duration != nil || reply.Video.Resolution != "" {
		st.Usage = &ReportedUsage{OutputSeconds: reply.Video.Duration, Resolution: reply.Video.Resolution}
	}
	switch reply.Status {
	case "pending", "running", "processing", "in_progress":
		return finishVideo(st, media.TaskRunning, "")
	case "queued", "submitted":
		return finishVideo(st, media.TaskQueued, "")
	case "done", "succeeded", "completed":
		if reply.Video.Allowed != nil && !*reply.Video.Allowed {
			st.Error = "content_moderation"
			return finishVideo(st, media.TaskFailed, "")
		}
		if reply.Error != nil {
			return st, errors.New("grok: conflicting completion")
		}
		return finishVideo(st, media.TaskSucceeded, reply.Video.URL)
	case "failed":
		if reply.Error != nil {
			st.Error = reply.Error.Code
		}
		return finishVideo(st, media.TaskFailed, "")
	case "cancelled", "canceled":
		return finishVideo(st, media.TaskCancelled, "")
	default:
		return st, errors.New("grok: unconfirmed state")
	}
}
