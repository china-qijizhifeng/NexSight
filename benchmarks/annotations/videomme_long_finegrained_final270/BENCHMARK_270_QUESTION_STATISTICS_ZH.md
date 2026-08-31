# 长视频细粒度 Benchmark V2-Core-270 统计

- 总题数：270
- 覆盖视频：111
- 证据图：1106
- 已归档盲审记录：331
- 发布审计：通过

## 内容域

- Artistic Performance: 54
- Film & Television: 54
- Knowledge: 54
- Life Record: 54
- Sports Competition: 54

## 核心能力

- cross_window_count: 45
- event_order: 45
- identity_tracking: 45
- state_attribute_change: 45
- temporal_boundary: 45
- unlocalized_fact_retrieval: 45

## 难度层级

- challenging: 90
- core: 90
- stress: 90

## 30 个内容域 × 能力单元

| 内容域 | 能力 | 题数 |
|---|---|---:|
| Artistic Performance | unlocalized_fact_retrieval | 9 |
| Artistic Performance | event_order | 9 |
| Artistic Performance | cross_window_count | 9 |
| Artistic Performance | identity_tracking | 9 |
| Artistic Performance | state_attribute_change | 9 |
| Artistic Performance | temporal_boundary | 9 |
| Film & Television | unlocalized_fact_retrieval | 9 |
| Film & Television | event_order | 9 |
| Film & Television | cross_window_count | 9 |
| Film & Television | identity_tracking | 9 |
| Film & Television | state_attribute_change | 9 |
| Film & Television | temporal_boundary | 9 |
| Knowledge | unlocalized_fact_retrieval | 9 |
| Knowledge | event_order | 9 |
| Knowledge | cross_window_count | 9 |
| Knowledge | identity_tracking | 9 |
| Knowledge | state_attribute_change | 9 |
| Knowledge | temporal_boundary | 9 |
| Life Record | unlocalized_fact_retrieval | 9 |
| Life Record | event_order | 9 |
| Life Record | cross_window_count | 9 |
| Life Record | identity_tracking | 9 |
| Life Record | state_attribute_change | 9 |
| Life Record | temporal_boundary | 9 |
| Sports Competition | unlocalized_fact_retrieval | 9 |
| Sports Competition | event_order | 9 |
| Sports Competition | cross_window_count | 9 |
| Sports Competition | identity_tracking | 9 |
| Sports Competition | state_attribute_change | 9 |
| Sports Competition | temporal_boundary | 9 |

## 验收与兼容审计

- Query-only PASS：270
- 含人工/Codex visual 终审：2
- 仅模型盲视觉审核：268
- canonical_timestamp_text: 2
- count_unit_role_mismatch: 22
- dense_composite_boundary: 30
- model_only_blind_review: 268
- order_evidence_cardinality_mismatch: 16
- short_evidence_span: 35

> 说明：发布审计保留了密集复合证据窗口，并逐项校验盲审答案、证据文件、原始盲审 JSON 与 SHA-256。通用 Skill 的严格 schema 结果单独保存在 strict_skill_validation.json，没有被覆盖或伪装为通过。
