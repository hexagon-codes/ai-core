package qdrant

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
)

var ErrCollectionMismatch = errors.New("qdrant: collection configuration mismatch")

func (s *Store) collectionVectors() any {
	parameters := map[string]any{"size": s.config.Dimension, "distance": string(s.config.Distance), "on_disk": s.config.OnDisk}
	if s.config.VectorName != "" {
		return map[string]any{s.config.VectorName: parameters}
	}
	return parameters
}

func (s *Store) pointVector(values []float32) any {
	if s.config.VectorName != "" {
		return map[string]any{s.config.VectorName: values}
	}
	return values
}

func (s *Store) searchVector(values []float32) any {
	if s.config.VectorName != "" {
		return map[string]any{"name": s.config.VectorName, "vector": values}
	}
	return values
}

func (s *Store) readVector(raw json.RawMessage) ([]float32, error) {
	if len(raw) == 0 || string(raw) == "null" {
		if s.config.VectorName != "" {
			return nil, fmt.Errorf("%w: configured vector missing from response", ErrCollectionMismatch)
		}
		return nil, nil
	}
	if s.config.VectorName != "" {
		var named map[string]json.RawMessage
		if json.Unmarshal(raw, &named) != nil {
			return nil, fmt.Errorf("%w: named response vector expected", ErrCollectionMismatch)
		}
		var ok bool
		raw, ok = named[s.config.VectorName]
		if !ok {
			return nil, fmt.Errorf("%w: configured vector missing from response", ErrCollectionMismatch)
		}
	}
	var values []float32
	if json.Unmarshal(raw, &values) != nil || len(values) != s.config.Dimension || !isFiniteVector(values) {
		return nil, fmt.Errorf("%w: response vector", ErrCollectionMismatch)
	}
	return values, nil
}

// ValidateCollection 核对已存在集合，不修改它。模型和分段修订由业务清单核验。
func (s *Store) ValidateCollection(ctx context.Context) error {
	body, err := s.doRequest(ctx, "GET", "/collections/"+s.config.Collection, nil)
	if err != nil {
		return err
	}
	var response struct {
		Result struct {
			Config struct {
				Params struct {
					Vectors json.RawMessage `json:"vectors"`
				} `json:"params"`
			} `json:"config"`
			PayloadSchema map[string]struct {
				DataType string `json:"data_type"`
			} `json:"payload_schema"`
		} `json:"result"`
	}
	if err = json.Unmarshal(body, &response); err != nil {
		return fmt.Errorf("%w: malformed collection", ErrCollectionMismatch)
	}
	raw := response.Result.Config.Params.Vectors
	if s.config.VectorName != "" {
		var named map[string]json.RawMessage
		if json.Unmarshal(raw, &named) != nil {
			return fmt.Errorf("%w: named vector map", ErrCollectionMismatch)
		}
		raw = named[s.config.VectorName]
	}
	var spec struct {
		Size     int    `json:"size"`
		Distance string `json:"distance"`
	}
	if json.Unmarshal(raw, &spec) != nil || spec.Size != s.config.Dimension || spec.Distance != string(s.config.Distance) {
		return fmt.Errorf("%w: vector name, dimension or distance", ErrCollectionMismatch)
	}
	for field, kind := range s.config.PayloadIndexes {
		actual, ok := response.Result.PayloadSchema[field]
		if !ok || actual.DataType != kind {
			return fmt.Errorf("%w: payload index type", ErrCollectionMismatch)
		}
	}
	return nil
}
