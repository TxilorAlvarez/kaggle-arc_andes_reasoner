# ANDES REASONER - DIAGNÓSTICO COMPLETO

## Estado Actual: 8.27% (89/1076)

### ROUTING ANALYSIS
- 932/1000 tasks NO usan routing
- Routing técnicamente funciona (0 errores)
- Problema: Se bypasea antes de intentarlo

### FALLBACK OPPORTUNITIES
- 480 fallbacks totales
- 58 same_size (target prioritario)
- 26 output_smaller
- 8 output_larger

### COMPETITION BENCHMARK
- Top 1: 50-60% (LLM massive sampling)
- Top 10: 25-35% (100-200 solvers)
- Tu sistema: 8.27% (89 solvers)

### PLAN QUIRÚRGICO
1. Forzar routing → +2-3%
2. Expandir pixel_diff_rule → +5-8%
3. LLM Gemma 2 (Kaggle gratis) → +10-15%

PROYECCIÓN: 25-34% (vs 8.27% actual)
