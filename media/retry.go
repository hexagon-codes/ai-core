package media

import "github.com/hexagon-codes/ai-core/transport"

// SubmitRetryPolicy 对计费型媒体创建只允许一次发送。请求键用于关联原单，
// 只有厂商对具体操作有明确的去重契约时才可另行选择重放策略。
func SubmitRetryPolicy(_ string) transport.RetryPolicy {
	return transport.RetryPolicy{MaxAttempts: 1}
}
