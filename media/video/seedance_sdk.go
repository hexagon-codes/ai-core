package video

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync/atomic"

	"github.com/hexagon-codes/ai-core/media/internal/taskref"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media"
	"github.com/hexagon-codes/ai-core/transport"
	"github.com/volcengine/ark-runtime-go/arkruntime"
	cg "github.com/volcengine/ark-runtime-go/arkruntime/model/contentgeneration"
)

// 只以已核对的厂商端点选择 SDK。兼容端点沿用自己的请求形状和宽整数回执。
func (p *seedanceProvider) officialEndpoint() bool {
	return p.region == SeedanceRegionCN && p.baseURL == defaultSeedanceCNBase || p.region == SeedanceRegionGlobal && p.baseURL == defaultSeedanceGlobalBase
}

type arkVideoDispatch struct {
	usage       *ReportedUsage
	p           *seedanceProvider
	action, key string
	sent        atomic.Bool
	requestID   string
}

// 每个创建或查证动作单独使用一个发送器。传输钩子看到 SDK 序列化后的实际字节。
func (d *arkVideoDispatch) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		defer func() { _ = req.Body.Close() }()
	}
	if !d.sent.CompareAndSwap(false, true) {
		return nil, errors.New("seedance: repeated SDK dispatch")
	}
	var body []byte
	if req.Body != nil {
		raw, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		body = raw
	}
	resp, err := transport.Do(req.Context(), transport.Request{
		Provider: d.p.name, Action: d.action, Method: req.Method, URL: req.URL.String(), Body: body, Transport: d.p.transport, Timeout: d.p.timeout,
		Headers: d.p.headers, Retry: transport.RetryPolicy{MaxAttempts: 1},
		SetHeaders: func(r *http.Request) {
			r.Header = req.Header.Clone()
			if d.key != "" {
				r.Header.Set("Idempotency-Key", d.key)
			}
		},
	})
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	d.requestID = llm.RequestIDFromHeader(resp.Header)
	limit := int64(4 << 20)
	if d.action == "video.submit" {
		limit = maxVideoJSONResponseBytes
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return nil, err
	}
	var meta struct {
		RequestID string `json:"request_id"`
	}
	if int64(len(raw)) > limit || json.Unmarshal(raw, &meta) != nil {
		return nil, errors.New("seedance: invalid SDK response")
	}
	var wire taskref.Response
	if json.Unmarshal(raw, &wire) != nil {
		return nil, errors.New("seedance: invalid SDK envelope")
	}
	if _, err := wire.ID(""); err != nil {
		return nil, err
	}
	if d.action == "video.poll" {
		if _, err := seedanceState(wire); err != nil {
			return nil, err
		}
		d.usage = seedanceUsage(wire)
	}
	if d.requestID == "" {
		d.requestID = meta.RequestID
	}
	resp.Body = io.NopCloser(bytes.NewReader(raw))
	return resp, nil
}

func (p *seedanceProvider) arkClient(action, key string) (*arkruntime.Client, *arkVideoDispatch) {
	d := &arkVideoDispatch{p: p, action: action, key: key}
	client := &http.Client{Transport: d, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	newClient := arkruntime.NewVolcClientWithApiKey
	if p.region == SeedanceRegionGlobal {
		newClient = arkruntime.NewByteplusClientWithApiKey
	}
	return newClient(p.apiKey, arkruntime.WithHTTPClient(client), arkruntime.WithBaseUrl(p.baseURL), arkruntime.WithTimeout(p.timeout), arkruntime.WithRetryTimes(0)), d
}

func (p *seedanceProvider) submitArk(ctx context.Context, model string, r Request) (string, error) {
	in := cg.CreateContentGenerationTaskRequest{Model: model}
	if strings.TrimSpace(r.Prompt) != "" {
		in.Content = append(in.Content, cg.ContentItem{Type: cg.ContentTypeText, Text: cg.NewOptString(r.Prompt)})
	}
	addImage := func(link, role string) {
		item := cg.ContentItem{Type: cg.ContentTypeImageURL, ImageURL: cg.NewOptImageURL(cg.ImageURL{URL: link})}
		if role != "" {
			item.Role = cg.NewOptString(role)
		}
		in.Content = append(in.Content, item)
	}
	if strings.TrimSpace(r.ImageURL) != "" {
		role := ""
		if strings.TrimSpace(r.EndImageURL) != "" {
			role = "first_frame"
		}
		addImage(r.ImageURL, role)
	}
	if strings.TrimSpace(r.EndImageURL) != "" {
		addImage(r.EndImageURL, "last_frame")
	}
	for _, ref := range r.ReferenceImages {
		addImage(ref, "reference_image")
	}
	extra := map[string]any{}
	mergeExtra(extra, r.Extra)
	delete(extra, "model")
	delete(extra, "content")
	if r.CallbackURL != "" {
		in.CallbackURL = cg.NewOptString(r.CallbackURL)
		delete(extra, "callback_url")
	}
	if r.GenerateAudio != nil || r.WithAudio {
		value := r.WithAudio
		if r.GenerateAudio != nil {
			value = *r.GenerateAudio
		}
		in.GenerateAudio = cg.NewOptBool(value)
		delete(extra, "generate_audio")
	}
	resolution := r.Resolution
	if resolution == "" {
		resolution = r.Size
	}
	if resolution != "" {
		in.Resolution = cg.NewOptString(resolution)
		delete(extra, "resolution")
	}
	if r.Ratio != "" {
		in.Ratio = cg.NewOptString(r.Ratio)
		delete(extra, "ratio")
	}
	if r.Duration > 0 {
		in.Duration = cg.NewOptInt64(int64(r.Duration))
		delete(extra, "duration")
	}
	if r.Seed != 0 {
		in.Seed = cg.NewOptInt64(r.Seed)
		delete(extra, "seed")
	}
	if r.FPS > 0 {
		extra["fps"] = r.FPS
	}
	client, _ := p.arkClient("video.submit", r.IdempotencyKey)
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	result, err := client.CreateContentGenerationTask(ctx, &in, arkruntime.WithExtraBody(extra))
	if err != nil {
		return "", err
	}
	if result == nil || strings.TrimSpace(result.ID) == "" {
		return "", errors.New("seedance: missing SDK task ID")
	}
	return result.ID, nil
}

func (p *seedanceProvider) pollArk(ctx context.Context, id string) (TaskStatus, error) {
	client, d := p.arkClient("video.poll", "")
	result, err := client.GetContentGenerationTask(ctx, url.PathEscape(id))
	st := TaskStatus{Provider: p.name, TaskID: id, RequestID: d.requestID}
	if err != nil {
		return st, err
	}
	if result == nil || result.ID != id {
		return st, errors.New("seedance: conflicting SDK task ID")
	}
	st.Model, st.RawStatus = result.Model, string(result.Status)
	if fail, ok := result.Error.Get(); ok {
		if result.Status == cg.TaskStatusSucceeded {
			return st, errors.New("seedance: conflicting SDK completion")
		}
		st.Error = fail.Message
	}
	switch result.Status {
	case cg.TaskStatusQueued, cg.TaskStatusRunning, cg.TaskStatusCancelled, cg.TaskStatusFailed, cg.TaskStatusSucceeded:
	case cg.TaskStatusExpired:
		return finishVideo(st, media.TaskFailed, "")
	default:
		return st, errors.New("seedance: unknown SDK task state")
	}
	st.Usage = d.usage
	out, _ := result.Content.Get()
	link, _ := out.VideoURL.Get()
	return finishVideo(st, media.NormalizeTaskState(string(result.Status)), link)
}
