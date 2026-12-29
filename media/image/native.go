package image

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/hexagon-codes/ai-core/catalog"
	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/transport"
	openai "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/volcengine/ark-runtime-go/arkruntime"
	ark "github.com/volcengine/ark-runtime-go/arkruntime/model/images"
	"google.golang.org/genai"
)

// NativeOptions 由调用方注入实际出口和时限。BaseURL 指向供应商 API 根路径。
type NativeOptions struct {
	BaseURL       string
	Client        *http.Client
	Timeout       time.Duration
	NetworkPolicy *llm.NetworkPolicy
}

type nativeImage struct {
	name, key, base, official, source string
	models                            []string
	timeout                           time.Duration
	tx                                *transport.Transport
	generate                          func(context.Context, *nativeImage, *http.Client, Request) (*Result, error)
}

func (p *nativeImage) configure(opts NativeOptions) Provider {
	p.base = strings.TrimRight(opts.BaseURL, "/")
	if p.base == "" {
		p.base = p.official
	}
	p.timeout = opts.Timeout
	if p.timeout <= 0 {
		p.timeout = 120 * time.Second
	}
	p.tx = transport.NewTransport(opts.Client, opts.NetworkPolicy)
	return p
}

func gptImageModels() []string {
	return []string{"gpt-image-2.6-flare", "gpt-image-2.6-sunburst", "gpt-image-2.5-flare", "gpt-image-2.5-sunburst", "gpt-image-2"}
}

// NewOpenAIImages 使用官方 Images SDK。兼容端点仍可独立使用 NewOpenAICompatible。
func NewOpenAIImages(key string, opts NativeOptions) Provider {
	return (&nativeImage{name: "openai-images", key: key, official: DefaultOpenAIBaseURL,
		source: "https://developers.openai.com/api/docs/guides/image-generation",
		models: gptImageModels(), generate: generateGPTImage}).configure(opts)
}

// NewGrok 按 xAI 文档使用兼容的 OpenAI Images SDK，画幅和清晰度通过供应商扩展字段传递。
func NewGrok(key string, opts NativeOptions) Provider {
	return (&nativeImage{name: "xai-grok-image", key: key, official: "https://api.grok.com/v1",
		source: "https://docs.grok.com/developers/model-capabilities/images/generation",
		models: []string{"grok-imagine-image-2.0"}, generate: generateGrokImage}).configure(opts)
}

func generateGrokImage(ctx context.Context, p *nativeImage, c *http.Client, r Request) (*Result, error) {
	if r.ImageURL != "" || r.Quality != "" || r.Seed != 0 || r.UserID != "" {
		return nil, errors.New("image: unsupported Grok generation options")
	}
	var opts []option.RequestOption
	if r.Ratio != "" {
		opts = append(opts, option.WithJSONSet("aspect_ratio", r.Ratio))
	}
	if r.Size != "" {
		opts = append(opts, option.WithJSONSet("resolution", strings.ToLower(r.Size)))
	}
	params := openai.ImageGenerateParams{Model: openai.ImageModel(r.Model), Prompt: r.Prompt, N: openai.Int(int64(r.N)), ResponseFormat: openai.ImageGenerateParamsResponseFormat(r.ResponseFormat)}
	return sendImageSDK(ctx, p, c, params, opts...)
}

// NewGeminiImage 使用 Gemini 原生多模态生成。BaseURL 不含 API 版本。
func NewGeminiImage(key string, opts NativeOptions) Provider {
	return (&nativeImage{name: "google-gemini-image", key: key, official: "https://generativelanguage.googleapis.com",
		source: "https://ai.google.dev/gemini-api/docs/image-generation",
		models: []string{"gemini-nano-banana-3", "gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3-pro-image", "gemini-3.1-flash-lite-image"}, generate: generateGeminiImage}).configure(opts)
}

// NewSeedream 使用火山方舟中国区 SDK，按一次调用生成一张，不用组图上限代替精确数量。
func NewSeedream(key string, opts NativeOptions) Provider {
	return (&nativeImage{name: "doubao-seedream-cn", key: key, official: "https://ark.cn-beijing.volces.com/api/v3",
		source: "https://docs.volcengine.com/docs/ark/image-generation-tutorial",
		models: []string{"doubao-seedream-5-5-261028", "doubao-seedream-5-0-pro-260628", "doubao-seedream-5-0-flash-260915", "doubao-seedream-4-0-260415"}, generate: generateSeedream}).configure(opts)
}

func (p *nativeImage) Name() string              { return p.name }
func (p *nativeImage) SupportedModels() []string { return slices.Clone(p.models) }
func (p *nativeImage) Capabilities() []catalog.Capability {
	out := make([]catalog.Capability, 0, len(p.models))
	for _, m := range p.models {
		row := catalog.Capability{Provider: p.name, Model: m, Name: m, Modality: catalog.ModalityImage, OfficialAPI: p.official != "" && p.base == p.official, Source: p.source, Evidence: "declared"}
		if p.name == "doubao-seedream-cn" || p.name == "dashscope-qwen-image" {
			row.Features = []string{catalog.FeatureReferenceImage}
		}
		out = append(out, row)
	}
	return out
}

// 每次生成创建独立的 SDK 客户端和发送标记。SDK 只负责编码与解码，实际请求经过原有传输和派发钩子。
type imageDispatch struct {
	p                    *nativeImage
	sent                 atomic.Bool
	requestID, model, id string
}

func (d *imageDispatch) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body == nil {
		return nil, errors.New("image: missing request body")
	}
	defer func() { _ = req.Body.Close() }()
	if !d.sent.CompareAndSwap(false, true) {
		return nil, errors.New("image: duplicate SDK dispatch")
	}
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	ctx := transport.WithOperationSafety(req.Context(), transport.OperationSafetyNonIdempotent)
	resp, err := transport.Do(ctx, transport.Request{Provider: d.p.name, Action: "image.generate", Method: req.Method, URL: req.URL.String(), Body: body, Transport: d.p.tx, Timeout: d.p.timeout, Retry: transport.RetryPolicy{MaxAttempts: 1}, SetHeaders: func(out *http.Request) { out.Header = req.Header.Clone() }})
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	d.requestID = llm.RequestIDFromHeader(resp.Header)
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxImageJSONResponseBytes+1))
	if err != nil {
		return nil, err
	}
	var envelope struct {
		ID    string          `json:"id"`
		Model string          `json:"model"`
		Error json.RawMessage `json:"error"`
	}
	if len(raw) > maxImageJSONResponseBytes || json.Unmarshal(raw, &envelope) != nil || len(envelope.Error) > 0 && string(envelope.Error) != "null" {
		return nil, errors.New("image: invalid SDK response")
	}
	d.id, d.model = envelope.ID, envelope.Model
	resp.Body = io.NopCloser(bytes.NewReader(raw))
	return resp, nil
}

func (p *nativeImage) Generate(ctx context.Context, r Request) (*Result, error) {
	if r.Model == "" {
		r.Model = p.models[0]
	}
	if r.N == 0 {
		r.N = 1
	}
	if strings.TrimSpace(p.key) == "" || strings.TrimSpace(r.Prompt) == "" || !slices.Contains(p.models, r.Model) || r.N < 1 {
		return nil, fmt.Errorf("%s: invalid image request", p.name)
	}
	if (r.Negative != "" && p.name != "dashscope-qwen-image") || r.CallbackURL != "" || len(r.Extra) > 0 || r.Style != "" {
		return nil, fmt.Errorf("%s: unsupported image options", p.name)
	}
	dispatch := &imageDispatch{p: p}
	client := &http.Client{Transport: dispatch, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	started := time.Now()
	out, err := p.generate(ctx, p, client, r)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", p.name, err)
	}
	if out == nil || len(out.Images) != r.N {
		return nil, fmt.Errorf("%s: unexpected image count", p.name)
	}
	for _, im := range out.Images {
		if (strings.TrimSpace(im.URL) == "") == (im.B64JSON == "") {
			return nil, fmt.Errorf("%s: invalid image payload", p.name)
		}
		if im.B64JSON != "" {
			if raw, e := base64.StdEncoding.DecodeString(im.B64JSON); e != nil || len(raw) == 0 {
				return nil, errors.New("image: invalid base64 payload")
			}
		}
	}
	out.Provider, out.Model = p.name, r.Model
	if out.ReportedModel == "" {
		out.ReportedModel = dispatch.model
	}
	if out.ResponseID == "" {
		out.ResponseID = dispatch.id
	}
	if out.RequestID == "" {
		out.RequestID = dispatch.requestID
	}
	out.UsageMs = time.Since(started).Milliseconds()
	return out, nil
}

func generateGPTImage(ctx context.Context, p *nativeImage, c *http.Client, r Request) (*Result, error) {
	if r.ImageURL != "" || r.Seed != 0 || r.Ratio != "" || r.ResponseFormat != "" && r.ResponseFormat != "b64_json" {
		return nil, errors.New("image: unsupported GPT Image generation options")
	}

	params := openai.ImageGenerateParams{Model: openai.ImageModel(r.Model), Prompt: r.Prompt, N: openai.Int(int64(r.N)), Quality: openai.ImageGenerateParamsQuality(r.Quality), Size: openai.ImageGenerateParamsSize(r.Size)}
	if r.UserID != "" {
		params.SafetyIdentifier = openai.String(r.UserID)
	}
	return sendImageSDK(ctx, p, c, params)
}

func sendImageSDK(ctx context.Context, p *nativeImage, c *http.Client, params openai.ImageGenerateParams, opts ...option.RequestOption) (*Result, error) {
	service := openai.NewImageService(option.WithAPIKey(p.key), option.WithBaseURL(p.base), option.WithHTTPClient(c), option.WithMaxRetries(0))
	res, err := service.Generate(ctx, params, opts...)
	if err != nil {
		return nil, err
	}
	if res == nil {
		return nil, errors.New("image: missing Images response")
	}
	out := &Result{Created: res.Created}
	for _, item := range res.Data {
		// 逐张型号是兼容端点的扩展回显，不允许用请求或整包型号填充缺失项。
		var reported string
		if field, ok := item.JSON.ExtraFields["model"]; ok {
			if err := json.Unmarshal([]byte(field.Raw()), &reported); err != nil {
				return nil, errors.New("image: invalid item model")
			}
		}
		out.Images = append(out.Images, Image{ReportedModel: reported, URL: item.URL, B64JSON: item.B64JSON, RevisedPrompt: item.RevisedPrompt})
	}
	return out, nil
}

func generateGeminiImage(ctx context.Context, p *nativeImage, c *http.Client, r Request) (*Result, error) {
	if r.N != 1 || r.Seed != 0 || r.ImageURL != "" || r.Quality != "" || r.UserID != "" || r.ResponseFormat != "" && r.ResponseFormat != "b64_json" {
		return nil, errors.New("image: unsupported Gemini generation options")
	}
	attempts := int32(1)
	client, err := genai.NewClient(ctx, &genai.ClientConfig{APIKey: p.key, Backend: genai.BackendGeminiAPI, HTTPClient: c, HTTPOptions: genai.HTTPOptions{BaseURL: p.base, APIVersion: "v1beta", RetryOptions: &genai.HTTPRetryOptions{Attempts: &attempts}}})
	if err != nil {
		return nil, err
	}
	cfg := &genai.GenerateContentConfig{ResponseModalities: []string{"IMAGE"}}
	if r.Size != "" || r.Ratio != "" {
		cfg.ImageConfig = &genai.ImageConfig{AspectRatio: r.Ratio, ImageSize: r.Size}
	}
	res, err := client.Models.GenerateContent(ctx, r.Model, genai.Text(r.Prompt), cfg)
	if err != nil {
		return nil, err
	}
	if res == nil || len(res.Candidates) != 1 || res.Candidates[0] == nil || res.Candidates[0].FinishReason != genai.FinishReasonStop || res.Candidates[0].Content == nil {
		return nil, errors.New("image: incomplete Gemini result")
	}
	out := &Result{ResponseID: res.ResponseID, ReportedModel: res.ModelVersion}
	for _, part := range res.Candidates[0].Content.Parts {
		if part != nil && !part.Thought && part.InlineData != nil && strings.HasPrefix(part.InlineData.MIMEType, "image/") {
			out.Images = append(out.Images, Image{B64JSON: base64.StdEncoding.EncodeToString(part.InlineData.Data)})
		}
	}
	return out, nil
}

func generateSeedream(ctx context.Context, p *nativeImage, c *http.Client, r Request) (*Result, error) {
	if r.N != 1 || r.Quality != "" || r.Ratio != "" || r.UserID != "" || r.Seed != 0 {
		return nil, errors.New("image: unsupported Seedream generation options")
	}
	client := arkruntime.NewVolcClientWithApiKey(p.key, arkruntime.WithBaseUrl(p.base), arkruntime.WithHTTPClient(c), arkruntime.WithRetryTimes(0), arkruntime.WithTimeout(p.timeout))
	in := ark.CreateImageGenerationRequest{Model: r.Model, Prompt: ark.NewOptString(r.Prompt)}
	if r.Size != "" {
		in.Size = ark.NewOptString(r.Size)
	}
	if r.ResponseFormat != "" {
		in.ResponseFormat = ark.NewOptResponseFormat(ark.ResponseFormat(r.ResponseFormat))
	}
	if r.ImageURL != "" {
		in.Image = ark.NewOptCreateImageGenerationRequestImage(ark.NewStringCreateImageGenerationRequestImage(r.ImageURL))
	}
	res, err := client.GenerateImages(ctx, &in)
	if err != nil {
		return nil, err
	}
	if res == nil || res.Error.IsSet() {
		return nil, errors.New("image: unsuccessful Seedream result")
	}
	out := &Result{ReportedModel: res.Model, Created: res.Created}
	for _, item := range res.Data {
		if item.Error.IsSet() {
			return nil, errors.New("image: unsuccessful Seedream item")
		}
		url, _ := item.URL.Get()
		b64, _ := item.B64JSON.Get()
		out.Images = append(out.Images, Image{URL: url, B64JSON: b64})
	}
	return out, nil
}
