package router

import (
	"context"
	"testing"

	"github.com/hexagon-codes/ai-core/llm"
)

func TestLeastCostSelectChoosesProviderSupportingModel(t *testing.T) {
	t.Parallel()

	r := &Router{providers: map[string]llm.Provider{
		"first": &mockRouterProvider{
			name:   "first",
			models: []llm.ModelInfo{{ID: "other", InputCost: 1, OutputCost: 1}},
		},
		"second": &mockRouterProvider{
			name:   "second",
			models: []llm.ModelInfo{{ID: "target", InputCost: 10, OutputCost: 10}},
		},
	}}

	selected, err := r.leastCostSelect([]string{"first", "second"}, "target")
	if err != nil {
		t.Fatalf("leastCostSelect() error = %v", err)
	}
	if selected == nil || selected.Name() != "second" {
		t.Fatalf("leastCostSelect() = %v, want second", selected)
	}
}

func TestSmartRouterHardCostConstraintFiltersCandidate(t *testing.T) {
	t.Parallel()

	r := &SmartRouter{Router: New()}
	candidate := candidate{
		providerName: "expensive",
		modelInfo: llm.ModelInfo{
			ID:         "expensive-model",
			InputCost:  100,
			OutputCost: 100,
		},
	}
	routingContext := NewRoutingContext(TaskTypeChat, ComplexitySimple).WithMaxCost(0.000001)

	if r.meetsHardConstraints(candidate, routingContext, llm.CompletionRequest{
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "hello"}},
	}) {
		t.Fatal("meetsHardConstraints() allowed a candidate above MaxCostPerRequest")
	}
}

type fixedClassifierProvider struct {
	content string
}

func (p *fixedClassifierProvider) Name() string { return "fixed-classifier" }
func (p *fixedClassifierProvider) Models() []llm.ModelInfo {
	return []llm.ModelInfo{{ID: "classifier-model"}}
}
func (p *fixedClassifierProvider) CountTokens([]llm.Message) (int, error) { return 0, nil }
func (p *fixedClassifierProvider) Complete(context.Context, llm.CompletionRequest) (*llm.CompletionResponse, error) {
	return &llm.CompletionResponse{Content: p.content}, nil
}
func (p *fixedClassifierProvider) Stream(context.Context, llm.CompletionRequest) (*llm.Stream, error) {
	return nil, nil
}

func TestCompositeClassifierThresholdControlsLLMFallback(t *testing.T) {
	t.Parallel()

	llmClassifier := NewLLMClassifier(&fixedClassifierProvider{
		content: `{"task_type":"reasoning","complexity":"complex"}`,
	})
	request := llm.CompletionRequest{
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "请修复这段 Go 代码"}},
	}

	lowThreshold := NewCompositeClassifier(&fixedClassifierProvider{content: "unused"})
	lowThreshold.llmClassifier = llmClassifier
	lowThreshold.confidenceThreshold = 0.7
	if taskType, _ := lowThreshold.Classify(context.Background(), request); taskType != TaskTypeCoding {
		t.Fatalf("low-threshold Classify() = %s, want coding", taskType)
	}

	highThreshold := NewCompositeClassifier(&fixedClassifierProvider{content: "unused"})
	highThreshold.llmClassifier = llmClassifier
	highThreshold.confidenceThreshold = 0.95
	if taskType, _ := highThreshold.Classify(context.Background(), request); taskType != TaskTypeReasoning {
		t.Fatalf("high-threshold Classify() = %s, want reasoning", taskType)
	}
}

func TestRouterUnregisterOnEmptyListDoesNotPanic(t *testing.T) {
	t.Parallel()

	r := New()
	r.Unregister("missing")
	r.Unregister("missing")
}

func TestLLMClassifierParsesSimpleComplexity(t *testing.T) {
	t.Parallel()

	classifier := NewLLMClassifier(&fixedClassifierProvider{})
	taskType, complexity := classifier.parseResponse(`{"task_type":"coding","complexity":"simple"}`)
	if taskType != TaskTypeCoding || complexity != ComplexitySimple {
		t.Fatalf("parseResponse() = %s/%s, want coding/simple", taskType, complexity)
	}
}

func TestFrozenPricingAndUnknownBudget(t *testing.T) {
	ctx := t.Context()
	const id = "unpriced-model"
	model := llm.ModelInfo{ID: id}
	p := &mockProvider{name: "local", models: []llm.ModelInfo{model}}
	s := NewSmartRouter(New().Register("local", p))
	req := llm.CompletionRequest{Messages: []llm.Message{{Role: llm.RoleUser, Content: "test"}}, MaxTokens: 4000}
	budget := (&RoutingContext{}).WithMaxCost(0.000000001)
	if _, e := s.Route(ctx, req, budget); e == nil {
		t.Fatal("未知价格不能通过显式预算")
	}
	unknown, err := s.Route(ctx, req, &RoutingContext{})
	if err != nil || unknown.ModelInfo.PricingKnown || unknown.Scores.CostScore != 0 {
		t.Fatal("未知价格误判免费", unknown, err)
	}
	s.RegisterProfile(id, &ModelProfile{InputCostPerMillion: 2, OutputCostPerMillion: 5})
	if _, e := s.Route(ctx, req, budget); e == nil {
		t.Fatal("档案价格被零值覆盖")
	}
	priced, e := s.Route(ctx, req, (&RoutingContext{}).WithMaxCost(1))
	if e != nil || priced.EstimatedCost < 0.02 || !priced.ModelInfo.PricingKnown {
		t.Fatal("未正确估算模型费用", priced, e)
	}
	// 调用后变更价格，历史仍使用本次决策的档案。
	s.RegisterProfile(id, NewProfileBuilder(id, "local").WithCost(0, 0).Build())
	resp := &llm.CompletionResponse{Usage: llm.Usage{PromptTokens: 100, CompletionTokens: 50}}
	s.recordRouting(unknown, nil, true, 0, resp)
	s.recordRouting(priced, nil, true, 0, resp)
	s.recordRouting(priced, nil, true, 0, &llm.CompletionResponse{})
	h := s.GetRoutingHistory()
	if len(h) != 3 || h[2].ActualCostKnown || h[0].ActualCostKnown || !h[1].ActualCostKnown || h[1].ActualCost != 0.00045 || s.GetRoutingStats().AverageCost[id] != 0.00045 {
		t.Fatal("费用档案发生漂移或未知价格稀释了均值", h)
	}
	if free, e := s.Route(ctx, req, budget); e != nil || !free.ModelInfo.PricingKnown || free.EstimatedCost != 0 {
		t.Fatal("显式免费未被采信", e)
	}
}

func TestLeastCostSkipsUnpricedModels(t *testing.T) {
	r := New(WithStrategy(StrategyLeastCost))
	add := func(name string, m llm.ModelInfo) {
		m.ID = "same"
		r.Register(name, &mockProvider{name: name, models: []llm.ModelInfo{m}})
	}
	add("unknown", llm.ModelInfo{})
	add("priced", llm.ModelInfo{InputCost: 1, OutputCost: 2})
	for _, model := range []string{"", "same"} {
		p, e := r.selectProvider(llm.CompletionRequest{Model: model})
		if e != nil || p.Name() != "priced" {
			t.Fatal("未核定价格的模型被选为最低价", e)
		}
	}
	add("free", llm.ModelInfo{PricingKnown: true})
	if p, e := r.selectProvider(llm.CompletionRequest{Model: "same"}); e != nil || p.Name() != "free" {
		t.Fatal("应选择已经确认的零价模型", e)
	}
}

func TestLeastCostBuilderOrderAndExplicitMap(t *testing.T) {
	unknown := &mockProvider{name: "unknown", models: []llm.ModelInfo{{ID: "same"}}}
	priced := &mockProvider{name: "priced", models: []llm.ModelInfo{{ID: "same", InputCost: 1, OutputCost: 2}}}
	request := llm.CompletionRequest{Model: "same"}
	for _, builder := range []*Builder{
		NewBuilder().Strategy(StrategyLeastCost).Add("unknown", unknown).Add("priced", priced),
		NewBuilder().Add("unknown", unknown).Add("priced", priced).Strategy(StrategyLeastCost),
	} {
		if got, err := builder.Build().selectProvider(request); err != nil || got != priced {
			t.Fatalf("注册顺序不应使未定价模型跳过比价，实际 %v，错误 %v", got, err)
		}
		if got, err := builder.MapModel("same", "unknown").Build().selectProvider(request); err != nil || got != unknown {
			t.Fatalf("显式模型映射未保留，实际 %v，错误 %v", got, err)
		}
	}
}
