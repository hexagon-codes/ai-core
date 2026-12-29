package llm

import (
	"encoding/json"
	"errors"
	"io"
)

// DecodeResponseDocument 验证非流式响应只含一份完整文档。尾部空白合法。
func DecodeResponseDocument(r io.Reader, dst any) error {
	d := json.NewDecoder(r)
	if err := d.Decode(dst); err != nil {
		return err
	}
	if d.Decode(new(any)) != io.EOF {
		return errors.New("llm: expected a single response document")
	}
	return nil
}
