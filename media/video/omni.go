package video

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/hexagon-codes/ai-core/catalog"
	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media"
	"github.com/hexagon-codes/ai-core/transport"
	"google.golang.org/genai/interactions"
	"google.golang.org/genai/interactions/models/components"
	model "google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
	"google.golang.org/genai/interactions/retry"
)

const omniModel = "gemini-omni-1.2-flash"
const geminiAPI = "https://generativelanguage.googleapis.com"

type omniProvider struct {
	key, base string
	timeout   time.Duration
	tx        *transport.Transport
}

// BaseURL 不含版本号。异步查询要求供应商保存本次交互。
// NewGeminiOmni 使用 Google Gen AI 的 Interactions SDK 提交文生视频任务。
func NewGeminiOmni(key string, opts NativeOptions) Provider {
	if opts.BaseURL == "" {
		opts.BaseURL = geminiAPI
	}
	if opts.Timeout <= 0 {
		opts.Timeout = 2 * time.Minute
	}
	return &omniProvider{key: key, base: strings.TrimRight(opts.BaseURL, "/"), timeout: opts.Timeout, tx: transport.NewTransport(opts.Client, opts.NetworkPolicy)}
}
func (p *omniProvider) Name() string              { return "google-gemini-omni" }
func (p *omniProvider) SupportedModels() []string { return []string{omniModel} }
func (p *omniProvider) Capabilities() []catalog.Capability {
	return []catalog.Capability{{Provider: p.Name(), Model: omniModel, Name: omniModel, Modality: catalog.ModalityVideo, Features: []string{catalog.FeatureAsyncTask}, Async: true, OfficialAPI: p.base == geminiAPI, Source: "https://ai.google.dev/gemini-api/docs/omni", Evidence: "declared"}}
}

type omniDispatch struct {
	p      *omniProvider
	action string
	sent   atomic.Bool
}

func (d *omniDispatch) Do(r *http.Request) (*http.Response, error) {
	if r.Body != nil {
		defer func() { _ = r.Body.Close() }()
	}
	if !d.sent.CompareAndSwap(false, true) {
		return nil, errors.New("omni: duplicate SDK dispatch")
	}
	var body []byte
	if r.Body != nil {
		raw, e := io.ReadAll(r.Body)
		if e != nil {
			return nil, e
		}
		body = raw
	}
	resp, err := transport.Do(r.Context(), transport.Request{Provider: d.p.Name(), Action: d.action, Method: r.Method, URL: r.URL.String(), Body: body, Transport: d.p.tx, Timeout: d.p.timeout, Retry: transport.RetryPolicy{MaxAttempts: 1}, SetHeaders: func(req *http.Request) { req.Header = r.Header.Clone() }})
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxVideoJSONResponseBytes+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > maxVideoJSONResponseBytes || !json.Valid(raw) {
		return nil, errors.New("omni: invalid response")
	}
	resp.Body = io.NopCloser(bytes.NewReader(raw))
	return resp, nil
}
func (p *omniProvider) client(action string) *interactions.Interactions {
	return interactions.New(interactions.WithClient(&omniDispatch{p: p, action: action}), interactions.WithServerURL(p.base), interactions.WithAPIVersion("v1beta"), interactions.WithSecurity(components.Security{APIKey: &p.key}), interactions.WithRetryConfig(retry.Config{Strategy: "none"})).Interactions
}
func (p *omniProvider) Submit(ctx context.Context, r Request) (string, error) {
	if strings.TrimSpace(p.key) == "" || r.Model != "" && r.Model != omniModel || strings.TrimSpace(r.Prompt) == "" {
		return "", errors.New("omni: invalid credentials, model or prompt")
	}
	if len(r.ReferenceImages) > 0 || r.ImageURL != "" || r.EndImageURL != "" || r.Resolution != "" || r.Duration != 0 || r.Negative != "" || r.Ratio != "" || r.Size != "" || r.GenerateAudio != nil || r.WithAudio || r.Seed != 0 || r.FPS != 0 || r.Quality != "" || r.UserID != "" || r.CallbackURL != "" || len(r.Extra) > 0 {
		return "", errors.New("omni: unsupported video options")
	}
	input := model.NewInteractionsInput(r.Prompt)
	body := model.CreateModelInteraction{Model: model.Model(omniModel), Input: &input, Background: interactions.Bool(true), Store: interactions.Bool(true)}
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	res, e := p.client("video.submit").Create(ctx, operations.CreateInteractionRequest{Body: operations.NewCreateInteractionRequestBody(body)})
	if e != nil {
		return "", e
	}
	if res == nil || res.Interaction == nil || res.Interaction.ID == nil || strings.TrimSpace(*res.Interaction.ID) == "" {
		return "", errors.New("omni: missing interaction ID")
	}
	return *res.Interaction.ID, nil
}
func (p *omniProvider) Poll(ctx context.Context, id string) (TaskStatus, error) {
	if strings.TrimSpace(p.key) == "" || strings.TrimSpace(id) == "" {
		return TaskStatus{}, errors.New("omni: key and original ID required")
	}
	res, err := p.client("video.poll").Get(ctx, operations.GetInteractionByIDRequest{ID: id})
	if err != nil {
		return TaskStatus{}, err
	}
	if res == nil || res.Interaction == nil || res.Interaction.ID == nil || *res.Interaction.ID != id {
		return TaskStatus{}, errors.New("omni: conflicting interaction ID")
	}
	i := res.Interaction
	st := TaskStatus{Provider: p.Name(), TaskID: id, RawStatus: string(i.Status)}
	if h := res.HTTPMeta.Response; h != nil {
		st.RequestID = llm.RequestIDFromHeader(h.Header)
	}
	if i.Model != nil {
		st.Model = string(*i.Model)
		if st.Model != omniModel {
			return st, errors.New("omni: conflicting model")
		}
	}
	switch i.Status {
	case model.InteractionStatusQueued:
		st.State = media.TaskQueued
	case model.InteractionStatusInProgress:
		st.State = media.TaskRunning
	case model.InteractionStatusCancelled:
		st.State, st.Done = media.TaskCancelled, true
	case model.InteractionStatusFailed:
		st.State, st.Done = media.TaskFailed, true
	case model.InteractionStatusCompleted:
		v := i.GetOutputVideo()
		if v == nil || (v.Data == nil) == (v.URI == nil) || v.MimeType != nil && !strings.HasPrefix(string(*v.MimeType), "video/") {
			return st, errors.New("omni: missing or ambiguous video")
		}
		if v.Data != nil {
			raw, e := base64.StdEncoding.DecodeString(*v.Data)
			if e != nil || len(raw) == 0 {
				return st, errors.New("omni: invalid inline video")
			}
			st.VideoBytes = raw
		} else {
			if strings.TrimSpace(*v.URI) == "" {
				return st, errors.New("omni: missing video URI")
			}
			st.VideoURL = *v.URI
		}
		st.State, st.Done = media.TaskSucceeded, true
	default:
		return st, errors.New("omni: result not confirmed")
	}
	st.Status = statusString(st.State, st.RawStatus)
	return st, nil
}
