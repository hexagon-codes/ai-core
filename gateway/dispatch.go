package gateway

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"strings"
	"sync/atomic"

	"github.com/hexagon-codes/ai-core/transport"
)

// Binding 描述已选技术接入。业务许可、价格和凭据内容由宿主维护。
type Binding struct {
	Protocol, Provider, Instance, Model, Endpoint, Operation, Revision string
	Action, ExpectedModel                                              string
}

func (c Config) Binding(operation string) (Binding, error) {
	b := Binding{Protocol: c.Protocol, Provider: c.Provider, Instance: c.Instance, Model: c.Model, Endpoint: strings.TrimRight(c.BaseURL, "/"), Operation: operation}
	if b.Endpoint == "" || b.Model == "" || b.Instance == "" {
		return b, ErrUnsupported
	}
	rev, ok := AdapterRevision(c.Protocol, c.Provider, operation)
	if !ok {
		return b, ErrUnsupported
	}
	b.Revision = rev
	return b, nil
}

// AdapterRevision 是协议能力描述，不代表某个账号有权调用或已发布。
func AdapterRevision(protocol, provider, operation string) (string, bool) {
	if provider != "" {
		switch operation {
		case "image":
			switch provider {
			case "openai-images", "grok-image", "gemini-image", "seedream", "qwen-image", "flux":
				return provider + ".image.v1", true
			}
		case "video":
			switch provider {
			case "grok-video", "hailuo", "wan", "happyhorse", "runway", "kling", "vidu", "zhipu-video":
				return provider + ".video.v1", true
			}
		}
		return "", false
	}
	switch operation {
	case "text", "image", "tts":
		if operation == "text" && (protocol == "openai-responses" || protocol == "gemini" || protocol == "anthropic") {
			return protocol + ".text.v1", true
		}
		if protocol == "openai" || protocol == "openai-compatible" {
			return "openai." + operation + ".v1", true
		}
	case "video":
		if protocol == "ark" {
			return "ark.video.v1", true
		}
	case "embedding":
		if SupportsEmbedding(protocol, false) {
			if protocol == "openai-compatible" {
				protocol = "openai"
			}
			return protocol + ".embedding.v1", true
		}
	}
	return "", false
}

// PreparedRequest 只保存稳定的技术绑定及最终正文摘要，不保存原稿、签名或凭据。
type PreparedRequest struct {
	Binding       Binding
	RequestDigest []byte
}
type dispatch struct {
	plan       PreparedRequest
	authorized atomic.Bool
}

var preparedOnly = errors.New("gateway: request prepared without dispatch")

func newDispatch(ctx context.Context, c Config, operation, action, expected string, want *PreparedRequest, authorize func(context.Context) error) (context.Context, *dispatch, error) {
	binding, e := c.Binding(operation)
	binding.Action, binding.ExpectedModel = action, expected
	if e != nil || (strings.TrimSpace(c.APIKey) == "" && !c.Anonymous) || (c.Anonymous && (c.Protocol != "openai-compatible" || c.Provider != "" || c.APIKey != "")) || want != nil && (want.Binding != binding || len(want.RequestDigest) != sha256.Size || authorize == nil) {
		return ctx, nil, ErrUnsupported
	}
	d := &dispatch{plan: PreparedRequest{Binding: binding}}
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	ctx = transport.WithClientDecorator(ctx, func(_ context.Context, client *http.Client, req transport.Request) (*http.Client, error) {
		if req.Action != action || req.Method != http.MethodPost || len(req.Body) == 0 || len(req.Body) > 2<<20 || len(d.plan.RequestDigest) != 0 {
			return nil, ErrUnsupported
		}
		sum := sha256.Sum256(req.Body)
		if want != nil && !bytes.Equal(want.RequestDigest, sum[:]) {
			return nil, ErrUnsupported
		}
		d.plan.RequestDigest = sum[:]
		if want == nil {
			return nil, preparedOnly
		}
		return client, nil
	})
	if want != nil {
		ctx = transport.WithBeforeSendHookForAction(ctx, action, func(c context.Context) error {
			if len(d.plan.RequestDigest) == 0 || d.authorized.Load() {
				return ErrUnsupported
			}
			if err := authorize(c); err != nil {
				return err
			}
			d.authorized.Store(true)
			return nil
		})
	}
	return ctx, d, nil
}

func digest(body []byte) string { sum := sha256.Sum256(body); return hex.EncodeToString(sum[:]) }

// Failure 只提供调用事实和稳定错误码，无上游正文、地址或认证信息。
type Failure struct {
	Code   string
	Status int
	Sent   bool
}

func (e *Failure) Error() string { return "gateway: " + e.Code }
func (e *Failure) Unwrap() error {
	if e.Sent || e.Code == "original_media_query_unavailable" {
		return ErrResultUnknown
	}
	return nil
}

// 任何绕开正式传输钩子的 SDK 请求也不能越过准备和授权边界。
type gatedTransport struct {
	d    *dispatch
	base http.RoundTripper
	used atomic.Bool
}

func (g *gatedTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if !g.d.authorized.Load() || !g.used.CompareAndSwap(false, true) {
		if req.Body != nil {
			_ = req.Body.Close()
		}
		return nil, ErrUnsupported
	}
	return g.base.RoundTrip(req)
}
func transportFor(c Config) http.RoundTripper {
	if c.Client != nil && c.Client.Transport != nil {
		return c.Client.Transport
	}
	return http.DefaultTransport
}
func withTransport(c Config, t http.RoundTripper) Config {
	var h http.Client
	if c.Client != nil {
		h = *c.Client
	}
	h.Transport = t
	c.Client = &h
	return c
}
