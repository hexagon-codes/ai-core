package video

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/url"
	"slices"
	"strings"

	"github.com/hexagon-codes/ai-core/catalog"
	"github.com/hexagon-codes/ai-core/media"
)

const minimaxAPI = "https://api.minimax.io"

type hailuoProvider struct{ videoEndpoint }

// NewHailuo 支持 MiniMax 的两代视频协议。BaseURL 是不带版本的地域根地址。
// 创建返回的引用保留协议代次，恢复时不依赖当前默认型号。
func NewHailuo(key string, opts NativeOptions) Provider {
	return &hailuoProvider{newEndpoint(key, minimaxAPI, "minimax-hailuo", opts)}
}
func (p *hailuoProvider) Name() string { return p.name }
func (p *hailuoProvider) SupportedModels() []string {
	return []string{"MiniMax-Hailuo-2.3", "MiniMax-Hailuo-2.3-Fast", "MiniMax-Hailuo-02", "MiniMax-H3", "MiniMax-H3-Max"}
}
func (p *hailuoProvider) Capabilities() []catalog.Capability {
	var out []catalog.Capability
	for _, m := range p.SupportedModels() {
		doc := "video-generation-i2v"
		if strings.HasPrefix(m, "MiniMax-H3") {
			doc = "video-generation-v2-create"
		}
		out = append(out, catalog.Capability{Provider: p.name, Model: m, Name: m, Modality: catalog.ModalityVideo, Features: []string{catalog.FeatureAsyncTask, catalog.FeatureImageInput}, Async: true, OfficialAPI: p.base == minimaxAPI || p.base == "https://api.minimax.cn", Source: "https://platform.minimax.io/docs/api-reference/" + doc, Evidence: "declared"})
	}
	return out
}

// 海螺文件号可以是十进制数或字符串，不能经过 float64。
type hailuoID string

func (id *hailuoID) UnmarshalJSON(raw []byte) error {
	if bytes.Equal(raw, []byte("null")) {
		*id = ""
		return nil
	}
	if len(raw) > 0 && raw[0] == '"' {
		return json.Unmarshal(raw, (*string)(id))
	}
	if len(raw) == 0 || strings.Trim(string(raw), "0123456789") != "" {
		return errors.New("hailuo: invalid ID")
	}
	*id = hailuoID(raw)
	return nil
}

type hailuoReply struct {
	TaskID hailuoID `json:"task_id"`
	FileID hailuoID `json:"file_id"`
	Status string   `json:"status"`
	Base   *struct {
		Code *int `json:"status_code"`
	} `json:"base_resp"`
	Error json.RawMessage `json:"error"`
	File  *struct {
		ID          hailuoID `json:"file_id"`
		DownloadURL string   `json:"download_url"`
	} `json:"file"`
	Task *struct {
		ID         hailuoID       `json:"id"`
		Model      string         `json:"model"`
		Status     string         `json:"status"`
		Modality   string         `json:"modality"`
		Usage      *ReportedUsage `json:"usage"`
		Resolution string         `json:"resolution"`
		Ratio      string         `json:"ratio"`
		Content    struct {
			URL string `json:"url"`
		} `json:"content"`
	} `json:"task"`
}

func (r hailuoReply) valid() bool {
	return (r.Base == nil || r.Base.Code != nil && *r.Base.Code == 0) && (len(r.Error) == 0 || string(r.Error) == "null")
}
func (p *hailuoProvider) Submit(ctx context.Context, r Request) (string, error) {
	if r.Model == "" {
		r.Model = p.SupportedModels()[0]
	}
	if !slices.Contains(p.SupportedModels(), r.Model) || strings.TrimSpace(r.Prompt) == "" {
		return "", errors.New("hailuo: model and prompt required")
	}
	if r.Negative != "" || r.Quality != "" || r.Seed != 0 || r.Size != "" || r.UserID != "" || r.FPS != 0 || r.CallbackURL != "" || r.WithAudio || r.GenerateAudio != nil || len(r.Extra) > 0 {
		return "", errors.New("hailuo: unsupported options")
	}
	version := "v1"
	body := map[string]any{"model": r.Model}
	if strings.HasPrefix(r.Model, "MiniMax-H3") {
		version = "v2"
		if len(r.ReferenceImages) > 0 && (r.ImageURL != "" || r.EndImageURL != "") {
			return "", errors.New("hailuo: frame and reference inputs conflict")
		}
		items := []map[string]any{{"type": "text", "text": r.Prompt}}
		add := func(role, link string) {
			items = append(items, map[string]any{"type": "image_url", "role": role, "image_url": map[string]string{"url": link}})
		}
		if r.ImageURL != "" {
			add("first_frame", r.ImageURL)
		}
		if r.EndImageURL != "" {
			add("last_frame", r.EndImageURL)
		}
		for _, ref := range r.ReferenceImages {
			if strings.TrimSpace(ref) == "" {
				return "", errors.New("hailuo: empty image reference")
			}
			add("reference_image", ref)
		}
		body["content"] = items
		if r.Ratio == "" {
			r.Ratio = "16:9"
			if len(items) > 1 {
				r.Ratio = "adaptive"
			}
		}
		body["ratio"] = r.Ratio
	} else {
		if r.Ratio != "" || len(r.ReferenceImages) > 0 || r.EndImageURL != "" && (r.Model != "MiniMax-Hailuo-02" || r.ImageURL == "") || r.Model == "MiniMax-Hailuo-2.3-Fast" && r.ImageURL == "" {
			return "", errors.New("hailuo: frame options incompatible with model")
		}
		body["prompt"] = r.Prompt
		if r.ImageURL != "" {
			body["first_frame_image"] = r.ImageURL
		}
		if r.EndImageURL != "" {
			body["last_frame_image"] = r.EndImageURL
		}
	}
	if r.Duration != 0 {
		body["duration"] = r.Duration
	}
	if r.Resolution != "" {
		body["resolution"] = strings.ToUpper(r.Resolution)
	}
	var result hailuoReply
	if _, _, err := p.exchange(ctx, "/"+version+"/video_generation", body, &result, true); err != nil {
		return "", err
	}
	if !result.valid() || strings.TrimSpace(string(result.TaskID)) == "" {
		return "", errors.New("hailuo: unconfirmed creation")
	}
	return version + ":" + string(result.TaskID), nil
}

func (p *hailuoProvider) Poll(ctx context.Context, ref string) (TaskStatus, error) {
	version, id, ok := strings.Cut(ref, ":")
	if !ok || strings.TrimSpace(id) == "" || version != "v1" && version != "v2" {
		return TaskStatus{}, errors.New("hailuo: versioned task reference required")
	}
	path := "/v1/query/video_generation?task_id=" + url.QueryEscape(id)
	if version == "v2" {
		path = "/v2/query/video_generation/" + url.PathEscape(id)
	}
	var result hailuoReply
	rid, _, err := p.exchange(ctx, path, nil, &result, false)
	st := TaskStatus{TaskID: ref, Provider: p.name, RequestID: rid, RawStatus: result.Status}
	if err != nil {
		return st, err
	}
	if !result.valid() {
		return st, errors.New("hailuo: query not confirmed")
	}
	if version == "v2" {
		task := result.Task
		if task == nil || string(task.ID) != id || task.Modality != "" && task.Modality != "video" {
			return st, errors.New("hailuo: conflicting video task")
		}
		st.ReportedID = string(task.ID)
		st.Model, st.RawStatus = task.Model, task.Status
		st.Usage = task.Usage
		if task.Resolution != "" || task.Ratio != "" {
			if st.Usage == nil {
				st.Usage = &ReportedUsage{}
			}
			if task.Resolution != "" {
				st.Usage.Resolution = task.Resolution
			}
			if task.Ratio != "" {
				st.Usage.Ratio = task.Ratio
			}
		}
		switch task.Status {
		case "queued", "running", "succeeded", "failed", "cancelled":
			return finishVideo(st, media.NormalizeTaskState(task.Status), task.Content.URL)
		case "expired":
			st.Error = "expired"
			return finishVideo(st, media.TaskFailed, "")
		default:
			return st, errors.New("hailuo: unconfirmed v2 state")
		}
	}
	if string(result.TaskID) != id {
		return st, errors.New("hailuo: conflicting task")
	}
	st.ReportedID = string(result.TaskID)
	switch result.Status {
	case "Preparing", "Queueing":
		return finishVideo(st, media.TaskQueued, "")
	case "Processing":
		return finishVideo(st, media.TaskRunning, "")
	case "Fail":
		return finishVideo(st, media.TaskFailed, "")
	case "Success":
		st.FileID = string(result.FileID)
		if strings.TrimSpace(st.FileID) == "" {
			return st, errors.New("hailuo: missing file ID")
		}
		var file hailuoReply
		st.FileRequestID, _, err = p.exchange(ctx, "/v1/files/retrieve?file_id="+url.QueryEscape(st.FileID), nil, &file, false)
		if err != nil {
			return st, err
		}
		if !file.valid() || file.File == nil || file.File.ID != result.FileID {
			return st, errors.New("hailuo: conflicting file receipt")
		}
		return finishVideo(st, media.TaskSucceeded, file.File.DownloadURL)
	default:
		return st, errors.New("hailuo: unconfirmed state")
	}
}
