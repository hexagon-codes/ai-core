// Package taskref 核对异步媒体协议中顶层与 data 包装内的任务标识。
package taskref

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
)

// Response 原样保留数字标识，避免大整数经浮点数舍入。
type Response map[string]any

func (r *Response) UnmarshalJSON(raw []byte) error {
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	return d.Decode((*map[string]any)(r))
}

// ID 比较所有实际回显的任务号。查询允许不回显，不能把物理请求号当成任务号。
func (r Response) ID(expected string) (string, error) {
	return r.IDAt(expected, "id", "task_id", "data.id", "data.task_id")
}

// IDAt 只核对此协议声明为任务号的位置，允许独立的请求号和资产号。
func (r Response) IDAt(expected string, paths ...string) (string, error) {
	var id string
	for _, path := range paths {
		var field any = map[string]any(r)
		for _, key := range strings.Split(path, ".") {
			m, ok := field.(map[string]any)
			if !ok {
				field = nil
				break
			}
			field = m[key]
		}
		var v string
		switch n := field.(type) {
		case nil:
			continue
		case string:
			v = n
		case json.Number:
			v = n.String()
		default:
			return "", errors.New("media: invalid task identifier")
		}
		if v == "" {
			continue
		}
		if strings.TrimSpace(v) == "" || id != "" && id != v || expected != "" && v != expected {
			return "", errors.New("media: conflicting task identifier")
		}
		id = v
	}
	return id, nil
}
