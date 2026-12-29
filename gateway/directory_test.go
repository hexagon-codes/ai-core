package gateway

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"
)

// 分页响应与原生目录使用相同字段，只在测试接收器中构造页面边界。
func TestBailianDirectoryPagination(t *testing.T) {
	for _, tc := range []struct {
		name, last string
		ok         bool
	}{
		{"完整", `{"total":2,"page_no":2,"page_size":1,"models":[{"model":"a","provider":"first"}]}`, true},
		{"重复页", `{"total":2,"page_no":1,"page_size":1,"models":[{"model":"b"}]}`, false},
		{"重复型号", `{"total":2,"page_no":2,"page_size":1,"models":[{"model":"b"}]}`, false},
		{"总数漂移", `{"total":3,"page_no":2,"page_size":1,"models":[{"model":"a"}]}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				if r.URL.Path != "/api/v1/models" || r.Header.Get("Authorization") != "Bearer fixture" || r.URL.Query().Get("page_no") != string(rune('0'+calls)) {
					t.Error("目录路径、凭据或页码错误")
				}
				if calls == 1 {
					io.WriteString(w, `{"output":{"total":2,"page_no":1,"page_size":1,"models":[{"model":"b","capabilities":["TG","VU"],"features":["function-calling","structured-outputs"]}]}}`)
					return
				}
				io.WriteString(w, `{"output":`+tc.last+`}`)
			}))
			defer server.Close()
			d, err := bailianDirectory(t.Context(), Config{APIKey: "fixture", Client: server.Client()}, server.URL+"/api/v1/models")
			if calls != 2 || (err == nil) != tc.ok {
				t.Fatalf("调用次数 %d，结果 %v", calls, err)
			}
			if tc.ok && (len(d.Models) != 2 || d.Models[0].ID != "a" || strings.Join(d.Models[1].Capabilities, ",") != "TG,VU,function-calling,structured-outputs" || d.Models[0].OwnedBy != "first" || d.Digest == "") {
				t.Fatal("未按原始型号汇总")
			}
			if !tc.ok && len(d.Models) > 0 {
				t.Fatal("不完整目录不可冒充完整结果")
			}
		})
	}
}

type directoryTransport struct {
	status int
	body   io.ReadCloser
}

func (d directoryTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return &http.Response{StatusCode: d.status, Body: d.body}, nil
}

type directoryBody struct {
	io.Reader
	closes int
}

func (b *directoryBody) Close() error {
	b.closes++
	return io.ErrClosedPipe
}

func TestDiscoverModelsClosesBodyWithoutChangingResult(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		reader io.Reader
		want   *DirectoryError
	}{
		{"success", http.StatusOK, strings.NewReader(`{"data":[{"id":"model-a"}]}`), nil},
		{"rejected", http.StatusForbidden, strings.NewReader("denied"), &DirectoryError{Code: "discovery_rejected", Status: http.StatusForbidden}},
		{"read error", http.StatusOK, iotest.ErrReader(io.ErrUnexpectedEOF), &DirectoryError{Code: "discovery_invalid"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := &directoryBody{Reader: tc.reader}
			client := &http.Client{Transport: directoryTransport{status: tc.status, body: body}}
			got, err := DiscoverModels(t.Context(), Config{BaseURL: "https://example.invalid", Client: client})
			if body.closes != 1 {
				t.Fatalf("响应体关闭了 %d 次，期望 1 次", body.closes)
			}
			if tc.want == nil {
				if err != nil || len(got.Models) != 1 || got.Models[0].ID != "model-a" {
					t.Fatalf("目录结果异常：%+v，错误：%v", got, err)
				}
				return
			}
			var problem *DirectoryError
			if !errors.As(err, &problem) || *problem != *tc.want {
				t.Fatalf("目录错误为 %v，期望 %+v", err, *tc.want)
			}
		})
	}
}

// 目录提示不能改写原始 ID，接口类型也不能当作实测能力。
func TestDirectoryModelHints(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"data":[{"id":"a/original","display_name":"模型甲","tags":"\bText, Audio,Text","supported_endpoint_types":["openai","audio-chat"]},{"id":"b","tags":{},"supported_endpoint_types":false},{"id":"c","tags":["Image"]}]}`)
	}))
	defer s.Close()
	d, e := DiscoverModels(t.Context(), Config{BaseURL: s.URL, Protocol: "openai-compatible", APIKey: "fixture", Client: s.Client()})
	if e != nil || len(d.Models) != 3 {
		t.Fatal("目录未完整读取", e)
	}
	first := d.Models[0]
	if first.ID != "a/original" || first.Name != "模型甲" || strings.Join(first.Capabilities, ",") != "Text,Audio" || strings.Join(first.EndpointTypes, ",") != "openai,audio-chat" {
		t.Fatalf("标签或接口分类错误 %+v", first)
	}
	if len(d.Models[1].Capabilities) != 0 || len(d.Models[1].EndpointTypes) != 0 || strings.Join(d.Models[2].Capabilities, ",") != "Image" {
		t.Fatal("错误的可选字段不得污染其他型号")
	}
}
