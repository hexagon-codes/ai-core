package gateway

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func TestCompleteWAV(t *testing.T) {
	// 构造单声道流头和两个采样，确认回填长度不改变样本。
	data := []byte("RIFF\xff\xff\xff\xffWAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00data\xff\xff\xff\xff\x03\x00\x09\x00")
	if _, err := NormalizeWAV(bytes.Clone(data[:47])); err == nil {
		t.Fatal("残缺采样不能采用")
	}
	fixed, err := NormalizeWAV(bytes.Clone(data))
	if err != nil || binary.LittleEndian.Uint32(fixed[4:]) != 40 || binary.LittleEndian.Uint32(fixed[40:]) != 4 || !bytes.Equal(fixed[44:], data[44:]) {
		t.Fatal("长度或采样不符")
	}
	if _, err := NormalizeWAV(fixed); err != nil {
		t.Fatal(err)
	}
}
