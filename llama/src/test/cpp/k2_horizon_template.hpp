// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// A chat template of this project's own in the shape of upstream's models/templates/IFM-K2-Horizon.jinja
// (51 KB): turns, calls in a `<ifm|tool_calls>` section and the generation prompt of each reasoning effort,
// which opens `<ifm|think>` (high), `<ifm|think_fast>` (medium) or `<ifm|think_faster>` (low). llama.cpp
// chooses its K2 Horizon parser by the two markers `<|ifm|im_start|>` and `<ifm|tool_calls>`. Shared by the
// parser tests (test_utils.cpp) and the reasoning-budget test over a model (test_c_api.cpp).

#pragma once

namespace jllama_test {

inline constexpr const char *K2_HORIZON_TEMPLATE =
    R"K2({%- for message in messages -%}
    {{- '<|ifm|im_start|>' + message.role + '\n' + (message.content or '') -}}
    {%- if message.tool_calls -%}
        {{- '<ifm|tool_calls>\n' -}}
        {%- for call in message.tool_calls -%}
            {{- '<ifm|tool_call>' + call.function.name + '\n' -}}
            {%- for key, value in call.function.arguments | items -%}
                {{- '<ifm|arg_key>' + key + '</ifm|arg_key>\n<ifm|arg_value>' + (value | string) + '</ifm|arg_value>\n' -}}
            {%- endfor -%}
            {{- '</ifm|tool_call>\n' -}}
        {%- endfor -%}
        {{- '</ifm|tool_calls>' -}}
    {%- endif -%}
    {{- '<|ifm|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- set effort = reasoning_effort | default('high') -%}
    {%- if effort == 'high' -%}
        {{- '<|ifm|im_start|>assistant\n<ifm|think>\n' -}}
    {%- elif effort == 'medium' -%}
        {{- '<|ifm|im_start|>assistant\n<ifm|think_fast>\n' -}}
    {%- else -%}
        {{- '<|ifm|im_start|>assistant\n<ifm|think_faster>\n' -}}
    {%- endif -%}
{%- endif -%})K2";

} // namespace jllama_test
