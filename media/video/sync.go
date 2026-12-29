package video

import (
	"context"
	"time"

	"github.com/hexagon-codes/ai-core/media"
)

// SubmitAndWait 是视频异步生成的同步包装。
//
// 它先 Submit 提交任务，再用 media.WaitFor 按 pollInterval 轮询 Poll
// 直到任务到达终态（成功或失败）、出错或 ctx 取消，返回最终任务状态。
// 适合需要阻塞式结果、不想自己写轮询循环的调用方；前端流式轮询场景仍可
// 直接用 Submit + Poll。
//
// pollInterval <= 0 时使用 media.DefaultPollInterval。
// 提交成功后，即使首次查询失败，返回状态仍保留可恢复的 TaskID。
func (s *Service) SubmitAndWait(ctx context.Context, providerName string, req Request, pollInterval time.Duration) (TaskStatus, error) {
	taskID, err := s.Submit(ctx, providerName, req)
	if err != nil {
		return TaskStatus{}, err
	}

	last := TaskStatus{TaskID: taskID}
	waitErr := media.WaitFor(ctx, pollInterval, func(ctx context.Context) (bool, error) {
		st, perr := s.Poll(ctx, taskID)
		if perr != nil {
			// 保留上次成功取得的状态，仅补充本轮真实观察到的文件和请求标识。
			if st.RequestID != "" {
				last.RequestID = st.RequestID
			}
			if st.FileID != "" {
				last.FileID = st.FileID
				last.FileRequestID = st.FileRequestID
			}
			return false, perr
		}
		last = st
		return st.Done, nil
	})
	return last, waitErr
}
