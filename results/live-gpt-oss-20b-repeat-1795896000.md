# Live comparison: gpt-oss-20b

Endpoint `http://127.0.0.1:18080/v1`, member model `gpt-oss-20b`, president model `gpt-oss-20b`, extra body `{"chat_template_kwargs": {"reasoning_effort": "low"}}`, temperature 0.0, seed 0.
5 items done, 5 planned.

Decisions (coefficients, final targets, orders) identical on **4 of 5** items; same brake levels, targets and orders on 4 (the remaining difference is the president's free-text reason and validity).
Audit questions answered (of 12): hand-written 7, graph 12; graph hash chain valid on 5 of 5 rounds.

| | hand-written | graph |
|---|---|---|
| model calls | 20 | 20 |
| input tokens | 75882 | 76168 |
| output tokens | 1446 | 2066 |
| wall time (s) | 983.0 | 850.2 |
| replies without a usable answer | 0 | 0 |
| members or president rejected by the parser | 0 | 0 |

| item | called | hand-written | graph | same |
|---|---|---|---|---|
| corpus:1795896000#1 | True | `{}` | `{}` | yes |
| corpus:1795896000#2 | True | `{}` | `{}` | yes |
| corpus:1795896000#3 | True | `{}` | `{"PF_ETHUSD": "0", "PF_LINKUSD": "0", "PF_LTCUSD": "0", "PF_SOLUSD": "0", "PF_XBTUSD": "0", "PF_XRPUSD": "0"}` | no: coefficients, final_bp, actions |
| corpus:1795896000#4 | True | `{}` | `{}` | yes |
| corpus:1795896000#5 | True | `{}` | `{}` | yes |
