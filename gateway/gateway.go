// Package gateway 提供模型能力入口，厂商协议与 SDK 选择由本包内部处理。
package gateway

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/llm/anthropic"
	"github.com/hexagon-codes/ai-core/llm/ark"
	"github.com/hexagon-codes/ai-core/llm/deepseek"
	"github.com/hexagon-codes/ai-core/llm/gemini"
	"github.com/hexagon-codes/ai-core/llm/ollama"
	"github.com/hexagon-codes/ai-core/llm/openai"
	"github.com/hexagon-codes/ai-core/llm/qwen"
	"github.com/hexagon-codes/ai-core/media/image"
	"github.com/hexagon-codes/ai-core/media/video"
	"github.com/hexagon-codes/ai-core/media/voice"
	"github.com/hexagon-codes/ai-core/streamx"
	"github.com/hexagon-codes/ai-core/transport"
)

var ErrUnsupported = errors.New("gateway: unsupported model capability")
var ErrResultUnknown = errors.New("gateway: result unknown")

// Config 固定一次接入的协议、实例、型号和出站配置，不选择其他模型或渠道。
type Config struct {
	Anonymous                                  bool
	Protocol, Instance, Model, BaseURL, APIKey string
	Provider, SecretKey                        string
	Client                                     *http.Client
	Timeout                                    time.Duration
	Headers                                    map[string]string
	MaxCompletionTokens                        bool
}

// TextClient 通过相同能力接口处理云端兼容协议或自部署原生协议。
type TextClient struct {
	provider   llm.Provider
	config     Config
	native     *ollama.Provider
	compatible *openai.Provider
}

// NewText 创建精确接入，不根据失败自动降级或改写模型。
func NewText(c Config) (*TextClient, error) {
	if strings.TrimSpace(c.Model) == "" || strings.TrimSpace(c.BaseURL) == "" {
		return nil, ErrUnsupported
	}
	// 显式网关绑定不借用进程中其他业务的默认云端凭据。
	if c.Anonymous && (c.Protocol != "openai-compatible" || c.APIKey != "") {
		return nil, ErrUnsupported
	}
	if !c.Anonymous && c.Protocol != "ollama" && strings.TrimSpace(c.APIKey) == "" {
		return nil, errors.New("gateway: explicit credential required")
	}
	if c.Client == nil {
		c.Client = &http.Client{}
	}
	owned := *c.Client
	if c.Timeout > 0 && (owned.Timeout == 0 || owned.Timeout > c.Timeout) {
		owned.Timeout = c.Timeout
	}
	c.Client = &owned
	client := &TextClient{config: c}
	switch c.Protocol {
	case "openai", "openai-compatible", "openai-responses":
		opts := []openai.Option{openai.WithModel(c.Model), openai.WithBaseURL(strings.TrimRight(c.BaseURL, "/")), openai.WithHTTPClient(c.Client)}
		if c.Anonymous {
			opts = append(opts, openai.WithAnonymousAccess())
		}
		if c.Timeout > 0 {
			opts = append(opts, openai.WithRequestTimeout(c.Timeout))
		}
		if c.Headers != nil {
			opts = append(opts, openai.WithHeaders(c.Headers))
		}
		if c.MaxCompletionTokens {
			opts = append(opts, openai.WithMaxCompletionTokens())
		}
		client.compatible = openai.New(c.APIKey, opts...)
		client.provider = client.compatible
	case "ollama":
		if c.MaxCompletionTokens {
			return nil, ErrUnsupported
		}
		client.native = ollama.New(ollama.WithBaseURL(c.BaseURL), ollama.WithModel(c.Model), ollama.WithHTTPClient(c.Client), ollama.WithHeaders(c.Headers), ollama.WithAPIKey(c.APIKey))
		client.provider = client.native
	case "gemini":
		if c.MaxCompletionTokens {
			return nil, ErrUnsupported
		}
		client.provider = gemini.New(c.APIKey, gemini.WithModel(c.Model), gemini.WithBaseURL(strings.TrimRight(c.BaseURL, "/")), gemini.WithHTTPClient(c.Client))
	case "anthropic":
		if c.MaxCompletionTokens {
			return nil, ErrUnsupported
		}
		client.provider = anthropic.New(c.APIKey, anthropic.WithModel(c.Model), anthropic.WithBaseURL(messagesRoot(c.BaseURL)), anthropic.WithHTTPClient(c.Client), anthropic.WithHeaders(c.Headers))
	case "ark":
		if c.MaxCompletionTokens {
			return nil, ErrUnsupported
		}
		client.provider = ark.New(c.APIKey, ark.WithModel(c.Model), ark.WithBaseURL(c.BaseURL), ark.WithHTTPClient(c.Client))
	case "qwen":
		if c.MaxCompletionTokens {
			return nil, ErrUnsupported
		}
		client.provider = qwen.New(c.APIKey, qwen.WithModel(c.Model), qwen.WithBaseURL(c.BaseURL), qwen.WithHTTPClient(c.Client))
	case "deepseek":
		if c.MaxCompletionTokens {
			return nil, ErrUnsupported
		}
		client.provider = deepseek.New(c.APIKey, deepseek.WithModel(c.Model), deepseek.WithBaseURL(c.BaseURL), deepseek.WithHTTPClient(c.Client))
	default:
		return nil, ErrUnsupported
	}
	return client, nil
}

// EmbedVerified 核对精确型号与批量位置，不能回退到默认模型。
func (c *TextClient) EmbedVerified(ctx context.Context, texts []string, dimension int) ([][]float32, error) {
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	if len(texts) == 0 || dimension <= 0 {
		return nil, ErrUnsupported
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var out [][]float32
	var err error
	switch {
	case c.native != nil:
		out, err = c.native.EmbedVerified(ctx, c.config.Model, texts, dimension)
	case c.config.Protocol == "gemini":
		out, err = c.embedGeminiBatch(ctx, texts, nil, dimension)
	case c.compatible != nil:
		out, err = c.compatible.EmbedVerified(ctx, c.config.Model, texts, dimension)
	default:
		return nil, ErrUnsupported
	}
	return out, embeddingError(err)
}

// 只有明确拒绝可以判为未受理。丢失响应、解码失败和服务故障需按原操作查证。
func embeddingError(err error) error {
	if err == nil || errors.Is(err, ErrUnsupported) {
		return err
	}
	var problem *transport.ProviderError
	if errors.As(err, &problem) && problem.StatusCode >= 400 && problem.StatusCode < 500 && problem.StatusCode != 408 {
		return err
	}
	return errors.Join(ErrResultUnknown, err)
}

// SupportsEmbedding 只描述协议表达能力，独立型号资格仍由实测凭证决定。
func SupportsEmbedding(protocol string, visual bool) bool {
	switch protocol {
	case "gemini", "ollama":
		return true
	case "openai", "openai-compatible":
		return !visual
	}
	return false
}

// ModelIdentity 保留实际目录信息，不能以配置补造上游身份。
type ModelIdentity struct{ Model, Revision, SourceHost, SourceModel string }

func (c *TextClient) InspectModel(ctx context.Context, model string) (ModelIdentity, error) {
	if c.native == nil {
		return ModelIdentity{}, ErrUnsupported
	}
	m, e := c.native.InspectModel(ctx, model)
	return ModelIdentity{Model: m.Name, Revision: m.Digest, SourceHost: m.RemoteHost, SourceModel: m.RemoteModel}, e
}

// EmbeddingIntent 区分检索查询与写入索引的内容。
type EmbeddingIntent uint8

const (
	EmbedContent EmbeddingIntent = iota
	EmbedSearchQuery
)

// MediaEmbeddingRequest 以输入模态和目标维度表达向量需求。
type MediaEmbeddingRequest struct {
	Intent      EmbeddingIntent
	Model, Text string
	Image       []byte
	Dimension   int
}

func (c *TextClient) EmbedMedia(ctx context.Context, r MediaEmbeddingRequest) ([]float32, error) {
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	if r.Intent != EmbedContent && r.Intent != EmbedSearchQuery {
		return nil, ErrUnsupported
	}
	if r.Intent == EmbedSearchQuery {
		if len(r.Image) != 0 || strings.TrimSpace(r.Text) == "" {
			return nil, ErrUnsupported
		}
		r.Text = strings.TrimSpace(r.Text)
		// 只有已知采用任务前缀的检索模型才转换查询，入库文档和原始图像不加前缀。
		if usesSearchPrefix(c.config.Protocol, r.Model) {
			r.Text = "task: search result | query: " + r.Text
		}
	}

	if r.Model != c.config.Model {
		return nil, ErrUnsupported
	}
	if c.native != nil {
		out, err := c.native.EmbedMedia(ctx, ollama.MediaEmbeddingRequest{Model: r.Model, Text: r.Text, Image: r.Image, Dimension: r.Dimension, ContextTokens: 4096, KeepAlive: "60s"})
		if errors.Is(err, ollama.ErrResultUnknown) {
			return nil, ErrResultUnknown
		}
		return out, err
	}
	if c.config.Protocol == "gemini" {
		if (len(r.Image) == 0) == (strings.TrimSpace(r.Text) == "") {
			return nil, ErrUnsupported
		}
		var texts []string
		if len(r.Image) == 0 {
			texts = []string{r.Text}
		}
		rows, e := c.embedGeminiBatch(ctx, texts, r.Image, r.Dimension)
		if e != nil {
			return nil, embeddingError(e)
		}
		return rows[0], nil
	}
	if len(r.Image) > 0 {
		return nil, ErrUnsupported
	}
	rows, e := c.EmbedVerified(ctx, []string{r.Text}, r.Dimension)
	if e != nil {
		return nil, e
	}
	if len(rows) != 1 {
		return nil, ErrResultUnknown
	}
	return rows[0], nil
}

// StructuredChatRequest 保留结构化输出、多模态内容及明确的推理开关。
type StructuredChatRequest struct {
	Model            string
	Messages         []llm.Message
	Schema           []byte
	MaxTokens        int
	Temperature      *float64
	ReasoningEnabled *bool
}

func (c *TextClient) CompleteStructured(ctx context.Context, r StructuredChatRequest) (*llm.CompletionResponse, error) {
	if r.Model != c.config.Model {
		return nil, ErrUnsupported
	}
	if c.native != nil {
		if r.ReasoningEnabled == nil {
			off := false
			r.ReasoningEnabled = &off
		}
		out, err := c.native.CompleteStructured(ctx, ollama.StructuredChatRequest{Model: r.Model, Messages: r.Messages, Schema: r.Schema, MaxTokens: r.MaxTokens, Temperature: r.Temperature, Think: r.ReasoningEnabled})
		if errors.Is(err, ollama.ErrResultUnknown) {
			return nil, ErrResultUnknown
		}
		return out, err
	}
	// 无法按实际协议表达的显式推理开关不能静默忽略。
	if r.ReasoningEnabled != nil {
		return nil, ErrUnsupported
	}
	return c.completeStructured(ctx, r)
}

// 媒体类型属于网关契约，应用无需导入厂商适配包。
type ImageRequest = image.Request
type ImageResult = image.Result
type VideoRequest = video.Request
type VideoStatus = video.TaskStatus
type VideoUsage = video.ReportedUsage
type SpeechOptions = voice.SynthesizeOptions
type SpeechResult = voice.SynthesizeResult

const FormatWAV = voice.FormatWAV

func GenerateImage(ctx context.Context, c Config, r ImageRequest) (*ImageResult, error) {
	if c.Model == "" || c.Model != r.Model || c.Instance == "" {
		return nil, ErrUnsupported
	}
	if c.Provider == "" && c.Protocol != "openai" && c.Protocol != "openai-compatible" {
		return nil, ErrUnsupported
	}
	var p image.Provider
	opts := image.NativeOptions{BaseURL: c.BaseURL, Client: c.Client, Timeout: c.Timeout}
	switch c.Provider {
	case "openai-images":
		p = image.NewOpenAIImages(c.APIKey, opts)
	case "grok-image":
		p = image.NewGrok(c.APIKey, opts)
	case "gemini-image":
		p = image.NewGeminiImage(c.APIKey, opts)
	case "seedream":
		p = image.NewSeedream(c.APIKey, opts)
	case "qwen-image":
		p = image.NewQwenImage(c.APIKey, opts)
	case "flux":
		p = image.NewFlux(c.APIKey, image.FluxWithBaseURL(c.BaseURL), image.FluxWithHTTPClient(c.Client))
	case "":
		if r.ImageURL != "" {
			return nil, ErrUnsupported
		}
		p = image.NewOpenAICompatibleWithOptions(c.Instance, c.APIKey, c.BaseURL, []string{c.Model}, image.OpenAICompatWithHTTPClient(c.Client), image.OpenAICompatWithTimeout(c.Timeout))
	default:
		return nil, ErrUnsupported
	}
	return image.NewService(map[string]image.Provider{c.Instance: p}, c.Instance).GenerateStrict(ctx, c.Instance, r)
}

// NewVideoProvider 仅供能力核验使用，业务创建与回查优先使用下面的严格操作。
func NewVideoProvider(c Config) (video.Provider, error) {
	opts := video.NativeOptions{BaseURL: c.BaseURL, Client: c.Client, Timeout: c.Timeout}
	switch c.Provider {
	case "grok-video":
		return video.NewGrok(c.APIKey, opts), nil
	case "hailuo":
		return video.NewHailuo(c.APIKey, opts), nil
	case "wan":
		return video.NewWan(c.APIKey, opts), nil
	case "happyhorse":
		return video.NewHappyHorse(c.APIKey, opts), nil
	case "runway":
		return video.NewRunway(c.APIKey, opts), nil
	case "kling":
		return video.NewKling(c.APIKey, c.SecretKey, video.KlingWithBaseURL(c.BaseURL), video.KlingWithHTTPClient(c.Client)), nil
	case "vidu":
		return video.NewVidu(c.APIKey, video.ViduWithBaseURL(c.BaseURL), video.ViduWithHTTPClient(c.Client)), nil
	case "zhipu-video":
		return video.NewZhipuCogVideoX(c.APIKey, c.BaseURL, video.WithHTTPClient(c.Client)), nil
	case "":
		if c.Protocol != "ark" {
			return nil, ErrUnsupported
		}
	default:
		return nil, ErrUnsupported
	}
	create := video.NewSeedanceCN
	if strings.TrimRight(c.BaseURL, "/") == "https://ark.ap-southeast.bytepluses.com/api/v3" {
		create = video.NewSeedanceGlobal
	}
	return create(c.APIKey, video.SeedanceWithBaseURL(c.BaseURL), video.SeedanceWithModels([]string{c.Model}), video.SeedanceWithHTTPClient(c.Client)), nil
}
func SubmitVideo(ctx context.Context, c Config, r VideoRequest) (string, error) {
	if c.Model == "" || c.Model != r.Model || c.Instance == "" {
		return "", ErrUnsupported
	}
	p, e := NewVideoProvider(c)
	if e != nil {
		return "", e
	}
	return video.NewService(map[string]video.Provider{c.Instance: p}, c.Instance).SubmitStrict(ctx, c.Instance, r)
}
func PollVideo(ctx context.Context, c Config, reference string, raw bool) (VideoStatus, error) {
	p, e := NewVideoProvider(c)
	if e != nil {
		return VideoStatus{}, e
	}
	if raw {
		return p.Poll(ctx, reference)
	}
	return video.NewService(map[string]video.Provider{c.Instance: p}, c.Instance).Poll(ctx, reference)
}
func Synthesize(ctx context.Context, c Config, text string, o SpeechOptions) (*SpeechResult, error) {
	if c.Protocol != "openai" && c.Protocol != "openai-compatible" {
		return nil, ErrUnsupported
	}
	p := voice.NewOpenAITTS(c.APIKey, c.Model, voice.TTSWithBaseURL(strings.TrimRight(c.BaseURL, "/")), voice.TTSWithHTTPClient(c.Client))
	return p.Synthesize(ctx, text, o)
}

// Stream 的显式方法确保网关仍完整实现流式调用契约。
func (c *TextClient) Stream(ctx context.Context, r llm.CompletionRequest) (*streamx.Stream, error) {
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	if r.Model != "" && r.Model != c.config.Model {
		return nil, ErrUnsupported
	}
	r.Model = c.config.Model
	if c.config.Protocol == "openai-responses" {
		ctx = openai.WithResponsesProtocol(ctx, c.config.Instance)
	}
	return c.provider.Stream(ctx, r)
}

// SameEndpoint 比较同一接入的原生地址和兼容地址，规则由网关定义。
func SameEndpoint(c Config, other string) bool {
	base := strings.TrimRight(c.BaseURL, "/")
	other = strings.TrimRight(other, "/")
	if c.Protocol == "ollama" {
		return other == base+"/v1"
	}
	return base == other
}

func (c *TextClient) Name() string { return c.provider.Name() }
func (c *TextClient) Models() []llm.ModelInfo {
	for _, m := range c.provider.Models() {
		if m.ID == c.config.Model {
			return []llm.ModelInfo{m}
		}
	}
	return []llm.ModelInfo{{ID: c.config.Model, Name: c.config.Model}}
}
func (c *TextClient) CountTokens(m []llm.Message) (int, error) { return c.provider.CountTokens(m) }
func (c *TextClient) Complete(ctx context.Context, r llm.CompletionRequest) (*llm.CompletionResponse, error) {
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	if r.Model != "" && r.Model != c.config.Model {
		return nil, ErrUnsupported
	}
	r.Model = c.config.Model
	if c.config.Protocol == "openai-responses" {
		ctx = openai.WithResponsesProtocol(ctx, c.config.Instance)
	}
	return c.provider.Complete(ctx, r)
}

// MatchesEmbeddingProtocol 仅将原生服务与它自己的兼容目录成对识别。
func MatchesEmbeddingProtocol(runtime, declared string) bool {
	return runtime == declared || runtime == "ollama" && declared == "openai-compatible"
}

// IdentityEvidence 区分绑定修订与实际目录证明，不用请求值伪造上游回显。
type IdentityEvidence struct {
	ConfiguredRevision string
	Reported           *ModelIdentity
}

func (c *TextClient) VerifyIdentity(ctx context.Context, revision string, source *ModelIdentity) (IdentityEvidence, error) {
	proof := IdentityEvidence{ConfiguredRevision: revision}
	if revision == "" {
		return proof, ErrUnsupported
	}
	actual, e := c.InspectModel(ctx, c.config.Model)
	if errors.Is(e, ErrUnsupported) {
		return proof, nil
	}
	if e != nil {
		return proof, e
	}
	proof.Reported = &actual
	if actual.Revision != revision || source != nil && (actual.SourceHost != source.SourceHost || actual.SourceModel != source.SourceModel) {
		return proof, ErrResultUnknown
	}
	return proof, nil
}

func usesSearchPrefix(protocol, model string) bool {
	switch protocol {
	case "ollama":
		name, _, _ := strings.Cut(model, ":")
		return name == "embeddinggemma" || name == "embeddinggemma-2"
	case "gemini":
		name := strings.TrimPrefix(model, "models/")
		return name == "gemini-embedding-2" || strings.HasPrefix(name, "gemini-embedding-2-")
	}
	return false
}
