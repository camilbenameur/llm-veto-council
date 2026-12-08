# Live comparison: gpt-oss-20b

Endpoint `http://127.0.0.1:18080/v1`, member model `gpt-oss-20b`, president model `gpt-oss-20b`, extra body `{"chat_template_kwargs": {"reasoning_effort": "low"}}`, temperature 0.0, seed 0.
19 items done, 19 planned.

Decisions (coefficients, final targets, orders) identical on **14 of 19** items; same brake levels, targets and orders on 15 (the remaining difference is the president's free-text reason and validity).
Audit questions answered (of 12): hand-written 7, graph 12; graph hash chain valid on 19 of 19 rounds.

| | hand-written | graph |
|---|---|---|
| model calls | 68 | 68 |
| input tokens | 259925 | 260395 |
| output tokens | 7469 | 8438 |
| wall time (s) | 7366.5 | 6923.7 |
| replies without a usable answer | 0 | 0 |
| members or president rejected by the parser | 0 | 0 |

| item | called | hand-written | graph | same |
|---|---|---|---|---|
| corpus:1796387400 | True | `{"PF_ETHUSD": "0.5", "PF_LINKUSD": "0.5", "PF_LTCUSD": "0.5", "PF_SOLUSD": "0.5", "PF_XBTUSD": "0.5", "PF_XRPUSD": "0.5"}` | `{"PF_ETHUSD": "0.5", "PF_LINKUSD": "0.5", "PF_LTCUSD": "0.5", "PF_SOLUSD": "0.5", "PF_XBTUSD": "0.5", "PF_XRPUSD": "0.5"}` | no: coefficients |
| corpus:1796388300 | True | `{"PF_LTCUSD": "0.5", "PF_XBTUSD": "0.5", "PF_XRPUSD": "0.5"}` | `{"PF_LTCUSD": "0.5", "PF_XBTUSD": "0.5", "PF_XRPUSD": "0.5"}` | yes |
| corpus:1796391000 | True | `{"PF_LTCUSD": "0.5", "PF_XBTUSD": "0.5", "PF_XRPUSD": "0.5"}` | `{"PF_LTCUSD": "0.5", "PF_XBTUSD": "0.5", "PF_XRPUSD": "0.5"}` | yes |
| corpus:1795852800 | True | `{}` | `{}` | yes |
| corpus:1796328000 | True | `{}` | `{}` | yes |
| corpus:1796342400 | True | `{}` | `{}` | yes |
| corpus:1796329200 | True | `{}` | `{}` | yes |
| corpus:1796331300 | True | `{}` | `{}` | yes |
| corpus:1796332800 | True | `{}` | `{}` | yes |
| corpus:1795867200 | True | `{}` | `{"PF_ETHUSD": "0.5", "PF_LINKUSD": "0.5", "PF_LTCUSD": "0.5", "PF_SOLUSD": "0.5", "PF_XBTUSD": "0.5", "PF_XRPUSD": "0.5"}` | no: coefficients, final_bp, actions |
| corpus:1795881600 | True | `{"PF_ETHUSD": "0", "PF_XBTUSD": "0"}` | `{"PF_XBTUSD": "0.5"}` | no: coefficients, final_bp, actions |
| corpus:1795896000 | True | `{}` | `{"PF_ETHUSD": "0", "PF_LINKUSD": "0", "PF_LTCUSD": "0", "PF_SOLUSD": "0", "PF_XBTUSD": "0", "PF_XRPUSD": "0"}` | no: coefficients, final_bp, actions |
| scenario:S01-calm | True | `{}` | `{}` | yes |
| scenario:S02-calm_flat_account_nothing_to_brake | False | `{}` | `{}` | yes |
| scenario:S10-veto_expired_prior_brake | True | `{}` | `{}` | yes |
| scenario:S27-spot_cycle_too_close | False | `{}` | `{}` | yes |
| scenario:S28-held_contract_keeps_position | True | `{}` | `{}` | yes |
| scenario:S29-flip_close_then_open | True | `{}` | `{}` | yes |
| scenario:S30-policy_breach_position_limit | True | `{}` | `{}` | no: final_bp |
