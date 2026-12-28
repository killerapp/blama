# The API

> **Alpha software, without any warranty.** Routes and answers may change. See the [disclaimer](../DISCLAIMER.md).

Start a server with `--serve PORT`. It listens on `127.0.0.1` only, so [keep it to yourself](../DISCLAIMER.md). It asks for no key unless you start it with `--api-key KEY`.

```sh
./blama model.gguf --mmproj mmproj.gguf --cuda --serve 8000
```

## Routes

| | Route | What it does |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI's chat |
| POST | `/chat/completions` | the same |
| POST | `/v1/responses` | OpenAI's Responses |
| POST | `/responses` | the same |
| POST | `/v1/messages` | Anthropic's messages |
| POST | `/v1/completions` | goes on from a prompt, as OpenAI has it |
| POST | `/completion` | goes on from a prompt, as llama-server has it |
| POST | `/completions` | the same |
| POST | `/v1/messages/count_tokens` | counts the tokens of an Anthropic request |
| POST | `/v1/chat/completions/input_tokens` | counts the tokens of an OpenAI chat |
| POST | `/chat/completions/input_tokens` | the same |
| POST | `/v1/responses/input_tokens` | counts the tokens of a request to Responses |
| POST | `/responses/input_tokens` | the same |
| POST | `/apply-template` | shows the prompt a chat becomes |
| POST | `/tokenize` | text to tokens |
| POST | `/detokenize` | tokens to text |
| GET | `/health` | says when the model is ready |
| GET | `/v1/health` | the same |
| GET | `/v1/models` | the model's name |
| GET | `/models` | the same |
| GET | `/props` | what the model is and can do |
| GET | `/slots` | what each conversation is doing, without its text |
| GET | `/metrics` | totals since the start, for Prometheus |

The reference says [which fields count](reference.md#the-api) and what is refused.

## A chat

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Name three rivers."}],
  "reasoning_effort": "low",
  "max_tokens": 1000
}'
```

`choices[0].message.content` has the reply and `reasoning_content` the thoughts. Add `"stream": true` to get it word by word. Glimmer always thinks a little first, so leave room for that in `max_tokens`.

## From Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
reply = client.chat.completions.create(
    model="blama",  # any name will do, there is only one model
    messages=[{"role": "user", "content": "Name three rivers."}],
)
print(reply.choices[0].message.content)
```

The same through OpenAI's Responses, which newer agents use. blama keeps no replies, so send the whole conversation each time, not `previous_response_id`:

```python
reply = client.responses.create(model="blama", input="Name three rivers.", reasoning={"effort": "low"})
print(reply.output_text)
```

## How it chooses words

`temperature`, `top_k`, `top_p`, `min_p`, `seed` and the penalties work as in llama.cpp, in every kind of request. What a request leaves out is as the server was started, then as the model's file says, then as in llama-server: a temperature of 0.8 and another seed each time, so the same request gets different replies. With `"temperature": 0` it takes the likeliest token each time, and mostly answers the same. What Meta recommends for Glimmer 1.5 is `"temperature": 1.0, "top_p": 0.95, "top_k": 64`. To make that the default for every app, start the server with `--temp 1 --top-k 64`. `/props` shows what counts.

With `"logprobs": true, "top_logprobs": 3`, a chat also says how likely each token was, and which three were the likeliest.

## A picture

Put the picture itself in the request. blama doesn't fetch it from an address.

```python
import base64

with open("photo.jpg", "rb") as f:
    data = base64.b64encode(f.read()).decode()

reply = client.chat.completions.create(model="blama", messages=[{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
    {"type": "text", "text": "What is this?"},
]}])
```

A video goes the same way, as `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`.

## A tool call

```python
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather in a city now",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}}]
messages = [{"role": "user", "content": "What is the weather in Oslo?"}]
asked = client.chat.completions.create(model="blama", messages=messages, tools=tools).choices[0].message
for call in asked.tool_calls or []:
    print(call.function.name, call.function.arguments)
```

Do what the call asks, if you agree with it, and send the result back as a `tool` message. The arguments aren't forced to fit the schema, so check them first.

## A reply in a fixed shape

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "A large city in Japan, as JSON with name and millions."}],
  "response_format": {"type": "json_schema", "json_schema": {"schema": {
    "type": "object",
    "properties": {"name": {"type": "string"}, "millions": {"type": "number"}},
    "required": ["name", "millions"]
  }}}
}'
```

The model isn't told about the schema, so say in the message what you want. This doesn't go together with `tools`.
