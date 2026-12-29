package video

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/hexagon-codes/ai-core/llm"
	"github.com/hexagon-codes/ai-core/media"
	"github.com/hexagon-codes/ai-core/transport"
)

// NativeOptions 使用对应厂商的 API 根路径和调用方的出站配置。
type NativeOptions struct {
	BaseURL       string
	Client        *http.Client
	NetworkPolicy *llm.NetworkPolicy
	Timeout       time.Duration
}

// 原生异步接口共享发送和回包边界，任务状态、动作、原号格式由各厂商解释。
type videoEndpoint struct {
	key, base, name string
	timeout         time.Duration
	tx              *transport.Transport
}

func newEndpoint(key, base, name string, opts NativeOptions) videoEndpoint {
	if opts.Timeout <= 0 {
		opts.Timeout = time.Minute
	}
	if opts.BaseURL != "" {
		base = strings.TrimRight(opts.BaseURL, "/")
	}
	return videoEndpoint{key: key, base: base, name: name, timeout: opts.Timeout, tx: transport.NewTransport(opts.Client, opts.NetworkPolicy)}
}

// exchange 只执行一次物理调用。允许指定的异步方法返回 202，空响应不能当成完成。
func (p videoEndpoint) exchange(ctx context.Context, path string, in, out any, allowPending bool) (string, bool, error) {
	if strings.TrimSpace(p.key) == "" {
		return "", false, fmt.Errorf("%s: key required", p.name)
	}
	method, action := http.MethodGet, "video.poll"
	var body []byte
	if in != nil {
		method, action = http.MethodPost, "video.submit"
		encoded, e := json.Marshal(in)
		if e != nil {
			return "", false, e
		}
		body = encoded
		ctx = transport.WithOperationSafety(ctx, transport.OperationSafetyNonIdempotent)
	}
	resp, err := transport.Do(ctx, transport.Request{Provider: p.name, Action: action, Method: method, URL: p.base + path, Body: body, Transport: p.tx, Timeout: p.timeout, Accept202: allowPending, Retry: transport.RetryPolicy{MaxAttempts: 1}, SetHeaders: func(r *http.Request) {
		r.Header.Set("Authorization", "Bearer "+p.key)
		if in != nil {
			r.Header.Set("Content-Type", "application/json")
		}
	}})
	if err != nil {
		return "", false, err
	}
	defer func() { _ = resp.Body.Close() }()
	rid := llm.RequestIDFromHeader(resp.Header)
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxVideoJSONResponseBytes+1))
	if err != nil {
		return rid, false, err
	}
	if len(data) > maxVideoJSONResponseBytes {
		return rid, false, errors.New("video: oversized response")
	}
	if resp.StatusCode == http.StatusAccepted && len(bytes.TrimSpace(data)) == 0 && in == nil {
		return rid, true, nil
	}
	if err = json.Unmarshal(data, out); err != nil {
		return rid, false, err
	}
	return rid, false, nil
}

// 结果包必须同时给出可信终态和视频，不能用进度或封面代替成片。
func finishVideo(st TaskStatus, state media.TaskState, link string) (TaskStatus, error) {
	if state == media.TaskSucceeded {
		if strings.TrimSpace(link) == "" {
			return st, errors.New("video: successful task has no video")
		}
		st.VideoURL = link
	}
	st.State, st.Status, st.Done = state, statusString(state, st.RawStatus), state.Terminal()
	return st, nil
}
