# DeepSeek Flash configuration evidence

Checked 2026-11-06 (Asia/Shanghai). These are public official sources, not confirmation of the university gateway's configuration.

- [DeepSeek change log](https://api-docs.deepseek.com/updates/): the 2026-10-17 entry identifies the Flash-1017 update and says the API calling method and pricing did not change. The release therefore predates the course's October 21 cutoff.
- [October 17 release announcement](https://api-docs.deepseek.com/news/news261017/): exact release name `DeepSeek-V4.1-Flash-1017`.
- [Official RMB pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/): current uncached peak input RMB 2 / million tokens and output RMB 8 / million tokens. The template uses these standard rates without cache/off-peak discounts.
- [September 10 release](https://www.deepseek.com/en/news/deepseek-v4-1-flash/): pricing revision was effective September 10. Together with the October 17 unchanged-price note, this supports the cutoff-date price inference; an archived October 21 price table or course confirmation remains preferable evidence for final submission.
- [Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/): interface and token usage fields.
- [University AIGC guide](https://itdid.hkust-gz.edu.cn/cn/ITServices-AIGC): redirects to school SSO without a logged-in session. The university gateway may use different model identifiers, context limits and API paths.

The university's public documentation was subsequently accessible without SSO:

- [API model table](https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-model-list/) lists `DeepSeek-V4.1-Flash` (alias `DSF`) with backend `DeepSeek-V4.1-Flash-1017` and 1M context.
- [API usage](https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-usage/) specifies `https://aigc-api.hkust-gz.edu.cn/api/v2/chat/completions`, Bearer authentication and an OpenAI-compatible LiteLLM gateway.
- [Key management](https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-key/) explains staff-created keys distributed to students/RA/courses. A school SSO login does not supply an API key.

`provider.hkust.json` contains these documented settings. Authenticated calls subsequently succeeded after excluding the campus-private API address from the local proxy; exact returned model identifiers and usage are retained in `runs/llm_*_v2/events.jsonl`. The accepted response identifiers are the documented family/version/alias forms; an unexpected return model stops the run for review. University-discounted prices are deliberately not used for course accounting. Aliases can change later: recheck the backend against the cutoff before final freezing.

For the frozen release on 20 November, the [school model list](https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-model-list/) still maps the chosen public name to Flash-1017. The [October vendor change log](https://api-docs.deepseek.com/updates/) states that pricing was unchanged with the 1017 update. The [September release](https://www.deepseek.com/en/news/deepseek-v4-1-flash/) dates the new pricing to September 10. The [vendor RMB pricing table](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) lists peak uncached input at 2 and output at 8 per million tokens. Together these sources support the cutoff-date rates used in the release. The school guide documents a gateway-specific way to disable thinking. The frozen configuration includes all actually returned output usage, including any reasoning, in the cost calculation.
