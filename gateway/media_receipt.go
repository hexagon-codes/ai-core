package gateway

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptrace"
	"strings"
	"sync/atomic"
	"time"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media/video"
	"github.com/hexagon-codes/ai-core/transport"
)

type MediaOutput struct {
	OutputID string `json:"outputId"`
	URL      string `json:"url"`
	Position uint32 `json:"position"`
	// 媒体原件仅在本次调用内传给私有存储，不随回执、消息或日志序列化。
	Inline []byte `json:"-"`
}

// MediaReceipt 区分不透明引用、查询所用标识、真实回显和文件查询回执。
type MediaReceipt struct {
	QueryTaskID    string     `json:"queryTaskId,omitempty"`
	ReportedTaskID string     `json:"reportedTaskId,omitempty"`
	FileID         string     `json:"fileId,omitempty"`
	FileRequestID  string     `json:"fileRequestId,omitempty"`
	Exchanges      []Exchange `json:"-"`

	Usage          *VideoUsage   `json:"usage,omitempty"`
	RequestID      string        `json:"requestId,omitempty"`
	ResponseID     string        `json:"responseId,omitempty"`
	TraceID        string        `json:"traceId,omitempty"`
	State          string        `json:"state"`
	TaskRef        string        `json:"taskRef,omitempty"`
	UpstreamTaskID string        `json:"upstreamTaskId,omitempty"`
	ConfirmedModel string        `json:"confirmedModel,omitempty"`
	Outputs        []MediaOutput `json:"outputs"`
	RequestDigest  string        `json:"requestDigest,omitempty"`
	ResponseDigest string        `json:"responseDigest,omitempty"`
	SentAt         *time.Time    `json:"sentAt,omitempty"`
	// 只记完整同步成功响应的本机接收时刻，不把轮询时刻当成上游完成时刻。
	ReceivedAt *time.Time `json:"receivedAt,omitempty"`
	StopBasis  string     `json:"stopBasis,omitempty"`
}

type Exchange struct {
	RequestID, TraceID, Digest string
	Status                     int
	StartedAt, ReceivedAt      time.Time
}
type MediaInput struct {
	Purpose, ExpectedModel string
	Image                  ImageRequest
	Video                  VideoRequest
	Speech                 SpeechOptions
	Text                   string
}
type mediaWire struct {
	status     int
	base       http.RoundTripper
	requestID  string
	traceID    string
	response   []byte
	exchanges  []Exchange
	receivedAt time.Time
	wrote      atomic.Pointer[time.Time]
}

func (w *mediaWire) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.WithContext(httptrace.WithClientTrace(r.Context(), &httptrace.ClientTrace{WroteRequest: func(info httptrace.WroteRequestInfo) {
		if info.Err == nil {
			v := time.Now().UTC()
			w.wrote.CompareAndSwap(nil, &v)
		}
	}}))
	w.exchanges = append(w.exchanges, Exchange{StartedAt: time.Now().UTC()})
	attempt := &w.exchanges[len(w.exchanges)-1]
	response, e := w.base.RoundTrip(r)
	if e != nil {
		return nil, e
	}
	attempt.Status = response.StatusCode
	attempt.RequestID = llm.RequestIDFromHeader(response.Header)
	attempt.TraceID = response.Header.Get("X-Trace-ID")
	raw, e := io.ReadAll(io.LimitReader(response.Body, 16<<20+1))
	_ = response.Body.Close()
	if e != nil || len(raw) > 16<<20 {
		return nil, ErrResultUnknown
	}
	attempt.ReceivedAt = time.Now().UTC()
	attempt.Digest = digest(raw)
	if len(w.exchanges) == 1 {
		w.status, w.requestID, w.traceID = attempt.Status, attempt.RequestID, attempt.TraceID
		w.receivedAt, w.response = attempt.ReceivedAt, raw
	}
	response.Body = io.NopCloser(bytes.NewReader(raw))
	return response, nil
}

// 流式 PCM 可能写入未知长度。完整接收后只回填标准单声道文件头，
// 不改动波形。未知布局、单边占位或半个采样均不作为完整文件交付。
func NormalizeWAV(raw []byte) ([]byte, error) {
	if len(raw) <= 44 || string(raw[:4]) != "RIFF" || string(raw[8:12]) != "WAVE" {
		return nil, ErrResultUnknown
	}
	order := binary.LittleEndian
	if order.Uint32(raw[4:8]) == 0xffffffff {
		if string(raw[12:16]) != "fmt " || order.Uint32(raw[16:20]) != 16 || order.Uint16(raw[20:22]) != 1 || order.Uint16(raw[22:24]) != 1 || order.Uint16(raw[32:34]) != 2 || order.Uint16(raw[34:36]) != 16 || string(raw[36:40]) != "data" || order.Uint32(raw[40:44]) != 0xffffffff || len(raw)%2 != 0 {
			return nil, ErrResultUnknown
		}
		order.PutUint32(raw[4:8], uint32(len(raw)-8))
		order.PutUint32(raw[40:44], uint32(len(raw)-44))
	} else if int(order.Uint32(raw[4:8])) != len(raw)-8 || string(raw[36:40]) == "data" && int(order.Uint32(raw[40:44])) != len(raw)-44 {
		return nil, ErrResultUnknown
	}
	return raw, nil
}

func mediaAction(purpose string) string {
	switch purpose {
	case "video":
		return "video.submit"
	case "tts":
		return "tts.synthesize"
	default:
		return "image.generate"
	}
}

func invokeMedia(ctx context.Context, cfg Config, in MediaInput) (*ImageResult, string, []byte, error) {
	switch in.Purpose {
	case "image":
		im, e := GenerateImage(ctx, cfg, in.Image)
		return im, "", nil, e
	case "video":
		ref, e := SubmitVideo(ctx, cfg, in.Video)
		return nil, ref, nil, e
	case "tts":
		speech, e := Synthesize(ctx, cfg, in.Text, in.Speech)
		if e != nil {
			return nil, "", nil, e
		}
		if speech == nil || len(speech.Audio) == 0 {
			return nil, "", nil, ErrResultUnknown
		}
		audio := speech.Audio
		if in.Speech.Format == FormatWAV {
			audio, e = NormalizeWAV(audio)
		}
		return nil, "", audio, e
	}
	return nil, "", nil, ErrUnsupported
}

// PrepareMedia 只固定协议、实例、型号及真实请求体，不产生网络调用。
func PrepareMedia(ctx context.Context, cfg Config, in MediaInput) (PreparedRequest, error) {
	ctx, d, e := newDispatch(ctx, cfg, in.Purpose, mediaAction(in.Purpose), in.ExpectedModel, nil, nil)
	if e != nil {
		return PreparedRequest{}, e
	}
	cfg = withTransport(cfg, &gatedTransport{d: d, base: transportFor(cfg)})
	_, _, _, _ = invokeMedia(ctx, cfg, in)
	if len(d.plan.RequestDigest) != sha256.Size {
		return PreparedRequest{}, ErrUnsupported
	}
	return d.plan, nil
}

// ExecuteMedia 使用冻结计划及宿主授权发出单次创建。
func ExecuteMedia(ctx context.Context, cfg Config, in MediaInput, plan PreparedRequest, authorize func(context.Context) error) (MediaReceipt, error) {
	result := MediaReceipt{State: "unknown", Outputs: []MediaOutput{}}
	ctx, d, e := newDispatch(ctx, cfg, in.Purpose, mediaAction(in.Purpose), in.ExpectedModel, &plan, authorize)
	if e != nil {
		return result, e
	}
	wire := &mediaWire{base: &gatedTransport{d: d, base: transportFor(cfg)}}
	cfg = withTransport(cfg, wire)
	images, task, audio, e := invokeMedia(ctx, cfg, in)
	result.SentAt = wire.wrote.Load()
	result.RequestID, result.TraceID = wire.requestID, wire.traceID
	result.Exchanges = wire.exchanges
	if len(d.plan.RequestDigest) == 0 {
		return result, ErrUnsupported
	}
	result.RequestDigest = hex.EncodeToString(d.plan.RequestDigest)
	if !d.authorized.Load() {
		return result, &Failure{Code: "request_not_sent"}
	}
	if len(wire.response) > 0 {
		sum := sha256.Sum256(wire.response)
		result.ResponseDigest = hex.EncodeToString(sum[:])
	}
	if in.Purpose == "video" && cfg.Provider == "" {
		result.readVideoRefs(wire.response)
	}
	if e != nil && in.Purpose == "video" && cfg.Provider == "" {
		// 库层已拒绝的冲突仍须保留明确原因，不能把异常响应当作受理证明。
		if wire.status == http.StatusOK {
			if _, _, code := videoResponseIdentity(wire.response); code == "media_task_identity_conflict" {
				return result, &Failure{Code: code, Sent: result.SentAt != nil}
			}
		}
		return result, &Failure{Code: "media_result_unknown", Sent: result.SentAt != nil}
	}
	if in.Purpose == "video" && cfg.Provider == "" {
		id, model, code := videoResponseIdentity(wire.response)
		result.UpstreamTaskID, result.ReportedTaskID, result.ConfirmedModel = id, id, model
		if code != "" {
			return result, &Failure{Code: code, Sent: result.SentAt != nil}
		}
	} else if in.Purpose == "video" && task != "" && e == nil {
		provider, err := NewVideoProvider(cfg)
		if err != nil {
			return result, ErrResultUnknown
		}
		service := video.NewService(map[string]video.Provider{cfg.Instance: provider}, cfg.Instance)
		original, err := service.OriginalID(task)
		if err != nil {
			return result, ErrResultUnknown
		}
		result.UpstreamTaskID = video.UpstreamID(provider, original)
		result.ReportedTaskID = result.UpstreamTaskID
	} else if in.Purpose == "image" && images != nil {
		result.ConfirmedModel, result.ResponseID = images.ReportedModel, images.ResponseID
		requested := cfg.Model
		expected := in.ExpectedModel
		if expected == "" {
			expected = requested
		}
		mapped := expected != requested
		if (mapped || images.ReportedModel != "") && images.ReportedModel != expected {
			return result, &Failure{Code: "media_confirmed_model_conflict", Sent: result.SentAt != nil}
		}
		for _, item := range images.Images {
			if (mapped || item.ReportedModel != "") && item.ReportedModel != requested {
				return result, &Failure{Code: "media_confirmed_model_conflict", Sent: result.SentAt != nil}
			}
		}
	}
	if in.Purpose != "image" && result.ConfirmedModel != "" && result.ConfirmedModel != cfg.Model {
		return result, &Failure{Code: "media_confirmed_model_conflict", Sent: result.SentAt != nil}
	}
	if e != nil {
		return result, &Failure{Code: "media_result_unknown", Sent: result.SentAt != nil}
	}
	if len(audio) > 0 {
		result.Outputs = append(result.Outputs, MediaOutput{OutputID: "inline/1/" + result.ResponseDigest, Position: 1, Inline: audio})
		result.State = "succeeded"
		result.ReceivedAt = &wire.receivedAt
	} else if images != nil {
		if len(images.Images) != in.Image.N {
			return result, &Failure{Code: "media_count_unverified", Sent: result.SentAt != nil}
		}
		var outputs []MediaOutput
		for i, out := range images.Images {
			if out.B64JSON != "" {
				raw, decodeErr := base64.StdEncoding.DecodeString(out.B64JSON)
				if decodeErr != nil || len(raw) == 0 || out.URL != "" {
					return result, &Failure{Code: "media_output_unavailable", Sent: true}
				}
				// 序号属于本次实际响应。同一张图在另一个位置出现时仍要逐张核验。
				sum := sha256.Sum256(raw)
				outputs = append(outputs, MediaOutput{OutputID: fmt.Sprintf("inline/%d/%x", i+1, sum), Inline: raw, Position: uint32(i + 1)})
				continue
			}
			if out.URL == "" {
				return result, &Failure{Code: "media_output_unavailable", Sent: true}
			}
			id := sha256.Sum256([]byte(out.URL))
			outputs = append(outputs, MediaOutput{OutputID: hex.EncodeToString(id[:]), URL: out.URL, Position: uint32(i + 1)})
		}
		result.Outputs = outputs
		result.State = "succeeded"
		result.ReceivedAt = &wire.receivedAt
	} else if task != "" && result.UpstreamTaskID != "" {
		result.State = "accepted"
		result.TaskRef = task
	} else {
		return result, ErrResultUnknown
	}
	return result, nil
}

// 任务号不能作为请求号或追踪号。优先取 HTTP 回报，缺失时核对同义字段。
func (r *MediaReceipt) readVideoRefs(raw []byte) {
	var body struct {
		RequestID string `json:"request_id"`
		TraceID   string `json:"trace_id"`
		Data      struct {
			RequestID string `json:"request_id"`
			TraceID   string `json:"trace_id"`
		} `json:"data"`
	}
	if json.Unmarshal(raw, &body) != nil {
		return
	}
	if r.RequestID == "" {
		r.RequestID, _ = videoIdentityValue(body.RequestID, body.Data.RequestID)
	}
	if r.TraceID == "" {
		r.TraceID, _ = videoIdentityValue(body.TraceID, body.Data.TraceID)
	}
}

// 供应方四个任务号位置必须一致。不透明实例引用不能充当上游原号。
// 任务号直接保留原数字，先转浮点数会让相邻的大整数指向同一任务。
func videoResponseIdentity(raw []byte) (string, string, string) {
	var body map[string]any
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if !json.Valid(raw) || decoder.Decode(&body) != nil || body == nil {
		return "", "", "media_response_identity_invalid"
	}
	data, _ := body["data"].(map[string]any)
	id, ok := videoIdentityValue(body["id"], body["task_id"], data["id"], data["task_id"])
	if !ok {
		return "", "", "media_task_identity_conflict"
	}
	model, ok := videoIdentityValue(body["model"], data["model"])
	if !ok {
		return id, "", "media_confirmed_model_conflict"
	}
	return id, model, ""
}

func videoIdentityValue(candidates ...any) (string, bool) {
	var value string
	for _, candidate := range candidates {
		var text string
		switch v := candidate.(type) {
		case nil:
			continue
		case string:
			text = v
		case json.Number:
			text = v.String()
		default:
			return "", false
		}
		if text == "" {
			continue
		}
		if value != "" && value != text {
			return "", false
		}
		value = text
	}
	return value, true
}

// QueryVideo 核验原实例与实际任务引用。查询与文件取回各自留证。
func QueryVideo(ctx context.Context, cfg Config, taskRef string, rawID bool) (MediaReceipt, error) {
	result := MediaReceipt{State: "unknown", TaskRef: taskRef, Outputs: []MediaOutput{}}
	if _, e := cfg.Binding("video"); e != nil || taskRef == "" {
		return result, ErrUnsupported
	}
	wire := &mediaWire{base: transportFor(cfg)}
	cfg = withTransport(cfg, wire)
	p, e := NewVideoProvider(cfg)
	if e != nil {
		return result, e
	}
	original := taskRef
	if !rawID {
		service := video.NewService(map[string]video.Provider{cfg.Instance: p}, cfg.Instance)
		original, e = service.OriginalID(taskRef)
		if e != nil {
			return result, &Failure{Code: "original_media_query_unavailable"}
		}
	}
	result.QueryTaskID = video.UpstreamID(p, original)
	ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	status, e := p.Poll(ctx, original)
	result.RequestID, result.TraceID = wire.requestID, wire.traceID
	result.Exchanges = wire.exchanges
	result.FileID, result.FileRequestID = status.FileID, status.FileRequestID
	if cfg.Provider == "" {
		result.readVideoRefs(wire.response)
	}
	if len(wire.response) > 0 {
		sum := sha256.Sum256(wire.response)
		result.ResponseDigest = hex.EncodeToString(sum[:])
	}
	if e != nil {
		if cfg.Provider == "" && wire.status == http.StatusOK {
			id, _, code := videoResponseIdentity(wire.response)
			if code == "media_task_identity_conflict" || id != "" && id != original {
				return result, &Failure{Code: "media_task_identity_conflict"}
			}
		}
		return result, &Failure{Code: "original_media_query_unavailable"}
	}

	id, model, code := status.ReportedID, status.Model, ""
	if cfg.Provider == "" {
		id, model, code = videoResponseIdentity(wire.response)
	}
	result.ReportedTaskID = id
	result.UpstreamTaskID, result.ConfirmedModel = id, model
	if code != "" {
		return result, &Failure{Code: code}
	}
	if model != "" && model != cfg.Model {
		return result, &Failure{Code: "media_confirmed_model_conflict"}
	}
	// 以原实例解析后的查询身份核对真实回显，不依赖 URL 格式。
	if result.QueryTaskID == "" || id != "" && id != result.QueryTaskID {
		return result, &Failure{Code: "media_task_identity_conflict"}
	}
	if id == "" {
		result.UpstreamTaskID = result.QueryTaskID
	}
	result.Usage = status.Usage
	// 核查未命中只记录查询事实，不能补受理或生成可释放预占的停止凭证。
	switch strings.NewReplacer("-", "_", " ", "_").Replace(strings.ToLower(strings.TrimSpace(status.RawStatus))) {
	case "not_found", "task_not_found":
		return result, &Failure{Code: "original_media_query_unavailable"}
	}
	result.State = "accepted"
	if status.Done {
		if string(status.State) == "succeeded" || status.Status == "success" {
			if (status.VideoURL == "") == (len(status.VideoBytes) == 0) {
				return result, ErrResultUnknown
			}
			// 下载地址可续期，产物身份始终来自原任务，不能因签名变化多登记一件。
			id := sha256.Sum256([]byte(taskRef + "\x00video\x001"))
			result.Outputs = []MediaOutput{{OutputID: hex.EncodeToString(id[:]), URL: status.VideoURL, Inline: status.VideoBytes, Position: 1}}
			result.State = "succeeded"
		} else {
			result.State = "failed"
			result.StopBasis = "original_task_terminal"
		}
	}
	return result, nil
}
