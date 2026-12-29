package video

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/hexagon-codes/ai-core/catalog"
	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media"
	"github.com/hexagon-codes/ai-core/transport"
)

const runwayAPI = "https://api.dev.runwayml.com/v1"

type runwayProvider struct {
	key, base string
	tx        *transport.Transport
	timeout   time.Duration
}

// NewRunway 按有无首帧选择 Gen-4.5 原生文生视频或图生视频接口。
func NewRunway(key string, opts NativeOptions) Provider {
	if opts.BaseURL == "" {
		opts.BaseURL = runwayAPI
	}
	if opts.Timeout <= 0 {
		opts.Timeout = time.Minute
	}
	return &runwayProvider{key: key, base: strings.TrimRight(opts.BaseURL, "/"), tx: transport.NewTransport(opts.Client, opts.NetworkPolicy), timeout: opts.Timeout}
}
func (p *runwayProvider) Name() string              { return "runway" }
func (p *runwayProvider) SupportedModels() []string { return []string{"gen4.5"} }
func (p *runwayProvider) Capabilities() []catalog.Capability {
	return []catalog.Capability{{Provider: p.Name(), Model: "gen4.5", Name: "Gen-4.5", Modality: catalog.ModalityVideo, Features: []string{catalog.FeatureAsyncTask, catalog.FeatureImageInput}, Async: true, OfficialAPI: p.base == runwayAPI, Source: "https://docs.dev.runwayml.com/api/", Evidence: "declared"}}
}

type runwayTask struct {
	ID          string   `json:"id"`
	Status      string   `json:"status"`
	Output      []string `json:"output"`
	FailureCode string   `json:"failureCode"`
}

func (p *runwayProvider) call(ctx context.Context, method, path string, body []byte) (runwayTask, string, error) {
	var result runwayTask
	if strings.TrimSpace(p.key) == "" {
		return result, "", errors.New("runway: key required")
	}
	action := "video.poll"
	if method == http.MethodPost {
		action = "video.submit"
		ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	}
	resp, e := transport.Do(ctx, transport.Request{Provider: p.Name(), Action: action, Method: method, URL: p.base + path, Body: body, Transport: p.tx, Timeout: p.timeout, Retry: transport.RetryPolicy{MaxAttempts: 1}, SetHeaders: func(req *http.Request) {
		req.Header.Set("Authorization", "Bearer "+p.key)
		req.Header.Set("X-Runway-Version", "2024-11-06")
		if method == http.MethodPost {
			req.Header.Set("Content-Type", "application/json")
		}
	}})
	if e != nil {
		return result, "", e
	}
	defer func() { _ = resp.Body.Close() }()
	id := llm.RequestIDFromHeader(resp.Header)
	e = decodeVideoJSON(resp.Body, &result)
	return result, id, e
}

func (p *runwayProvider) Submit(ctx context.Context, r Request) (string, error) {
	if (r.Model != "" && r.Model != "gen4.5") || strings.TrimSpace(r.Prompt) == "" || r.Size != "" && r.Ratio != "" {
		return "", errors.New("runway: invalid model, prompt or dimensions")
	}
	if len(r.ReferenceImages) > 0 || r.Negative != "" || r.EndImageURL != "" || r.GenerateAudio != nil || r.WithAudio || r.FPS != 0 || r.Quality != "" || r.CallbackURL != "" || r.UserID != "" || r.Resolution != "" || len(r.Extra) > 0 {
		return "", errors.New("runway: unsupported video options")
	}
	ratio := strings.Replace(r.Size, "x", ":", 1)
	if ratio == "" {
		ratio = r.Ratio
	}
	switch ratio {
	case "", "16:9":
		ratio = "1280:720"
	case "9:16":
		ratio = "720:1280"
	}
	duration := r.Duration
	if duration == 0 {
		duration = 5
	}
	path := "/text_to_video"
	input := map[string]any{"model": "gen4.5", "promptText": r.Prompt, "ratio": ratio, "duration": duration}
	if r.ImageURL != "" {
		path = "/image_to_video"
		input["promptImage"] = r.ImageURL
	}
	if r.Seed != 0 {
		input["seed"] = r.Seed
	}
	body, err := json.Marshal(input)
	if err != nil {
		return "", err
	}
	result, _, err := p.call(ctx, http.MethodPost, path, body)
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(result.ID) == "" {
		return "", errors.New("runway: missing task ID")
	}
	return result.ID, nil
}

func (p *runwayProvider) Poll(ctx context.Context, id string) (TaskStatus, error) {
	if strings.TrimSpace(id) == "" {
		return TaskStatus{}, errors.New("runway: original task ID required")
	}
	res, rid, err := p.call(ctx, http.MethodGet, "/tasks/"+url.PathEscape(id), nil)
	status := TaskStatus{Provider: p.Name(), TaskID: id, RequestID: rid, RawStatus: res.Status}
	if err != nil {
		return status, err
	}
	if res.ID != id {
		return status, errors.New("runway: conflicting task ID")
	}
	switch res.Status {
	case "THROTTLED", "PENDING":
		status.State = media.TaskQueued
	case "RUNNING":
		status.State = media.TaskRunning
	case "SUCCEEDED":
		if len(res.Output) != 1 || strings.TrimSpace(res.Output[0]) == "" {
			return status, errors.New("runway: incomplete video")
		}
		status.State, status.Done, status.VideoURL = media.TaskSucceeded, true, res.Output[0]
	case "FAILED":
		status.State, status.Done, status.Error = media.TaskFailed, true, res.FailureCode
	case "CANCELED":
		status.State, status.Done = media.TaskCancelled, true
	default:
		return status, errors.New("runway: unconfirmed task state")
	}
	status.Status = statusString(status.State, status.RawStatus)
	return status, nil
}
