package streamx

import "testing"

func TestOpenAIParserReturnsStreamError(t *testing.T) {
	t.Parallel()

	parser := &OpenAIParser{}
	if _, err := parser.Parse([]byte(`{"error":{"message":"quota exceeded"}}`)); err == nil {
		t.Fatal("Parse() error = nil, want stream error")
	}
}

func TestClaudeParserReturnsStreamError(t *testing.T) {
	t.Parallel()

	parser := &ClaudeParser{}
	if _, err := parser.Parse([]byte(`{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}`)); err == nil {
		t.Fatal("Parse() error = nil, want stream error")
	}
}

func TestClaudeParserEmitsUsage(t *testing.T) {
	t.Parallel()

	parser := &ClaudeParser{}
	start, err := parser.Parse([]byte(`{"type":"message_start","message":{"id":"m1","role":"assistant","model":"claude","usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":3}}}`))
	if err != nil {
		t.Fatalf("Parse(message_start) error = %v", err)
	}
	if start.Usage == nil || start.Usage.PromptTokens != 10 || start.Usage.CacheReadTokens != 3 {
		t.Fatalf("message_start usage = %+v", start.Usage)
	}
	delta, err := parser.Parse([]byte(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}`))
	if err != nil {
		t.Fatalf("Parse(message_delta) error = %v", err)
	}
	if delta.Usage == nil || delta.Usage.PromptTokens != 10 || delta.Usage.CompletionTokens != 7 || delta.Usage.TotalTokens != 17 {
		t.Fatalf("message_delta usage = %+v", delta.Usage)
	}
}

func TestOpenAIParserTerminalIsFinal(t *testing.T) {
	first := []byte(`{"id":"a","choices":[{"index":0,"delta":{"content":"甲"},"finish_reason":"length"}]}`)
	for _, tail := range []string{
		`{"id":"a","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`{"id":"a","choices":[{"index":0,"delta":{"content":"乙"},"finish_reason":"length"}]}`,
		`{"id":"a","choices":[{"index":0,"delta":{"tool_calls":[{"index":0}]}}]}`,
		`{"id":"a","choices":[{"index":0},{"index":1}]}`,
	} {
		p := &OpenAIParser{}
		if _, e := p.Parse(first); e != nil {
			t.Fatal(e)
		}
		if chunk, e := p.Parse([]byte(tail)); e == nil || chunk != nil {
			t.Fatal("冲突终态或补写内容被采纳", tail)
		}
	}
	p := &OpenAIParser{}
	for _, frame := range [][]byte{first, []byte(`{"id":"a","choices":[{"index":0,"finish_reason":"length"}]}`), []byte(`{"id":"a","choices":[],"usage":{"total_tokens":3}}`)} {
		if _, e := p.Parse(frame); e != nil {
			t.Fatal("合法重复确认或用量尾帧被拒", e)
		}
	}
}
