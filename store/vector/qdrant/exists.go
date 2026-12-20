package qdrant

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
)

// Exists 按当前点号策略批量核实物理记录是否存在，不读取正文、载荷或向量。
// 结果包含每个请求 ID；缺失点为 false，空输入不发送请求。
func (s *Store) Exists(ctx context.Context, ids []string) (map[string]bool, error) {
	result := make(map[string]bool, len(ids))
	if len(ids) == 0 {
		return result, nil
	}
	points := []any{}
	requested := map[string][]string{}
	for _, id := range ids {
		if err := s.validatePointIdentity(id); err != nil {
			return nil, err
		}
		if _, seen := result[id]; seen {
			continue
		}
		result[id] = false
		point := s.toPointID(id)
		key, err := json.Marshal(point)
		if err != nil {
			return nil, err
		}
		if len(requested[string(key)]) == 0 {
			points = append(points, point)
		}
		requested[string(key)] = append(requested[string(key)], id)
	}
	raw, err := s.doRequest(ctx, "POST", "/collections/"+s.config.Collection+"/points", map[string]any{"ids": points, "with_payload": false, "with_vector": false})
	if err != nil {
		return nil, fmt.Errorf("check point existence failed: %w", err)
	}
	var response getResponse
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if err = decoder.Decode(&response); err != nil {
		return nil, fmt.Errorf("failed to parse point existence response: %w", err)
	}
	for _, point := range response.Result {
		key, err := json.Marshal(point.ID)
		if err != nil {
			return nil, err
		}
		logical, ok := requested[string(key)]
		if !ok {
			return nil, fmt.Errorf("point existence response contains an unrequested identity")
		}
		for _, id := range logical {
			result[id] = true
		}
	}
	return result, nil
}
